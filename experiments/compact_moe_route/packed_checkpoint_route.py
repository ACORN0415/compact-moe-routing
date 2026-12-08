"""Checkpoint route whose lookups read bit-packed router IDs directly.

The route keeps the IDs in slot order at ceil(log2 experts) bits each, with
32 // bits whole IDs per int32 word, plus the plain token-window checkpoints.
It is strictly lossless. Unlike the control in packed_ids, lookups do not
unpack into a UInt8 workspace first: every kernel extracts the IDs it needs
from the words with one shift and mask.

Every checkpoint window starts at a new word. That costs at most one word per
window, lets one kernel pack a window and count its experts in the same
launch, and makes a window's prefix start at a word boundary.
"""

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.checkpoint_route import (
    CheckpointRoute, _scan_checkpoints, _scan_counts, _scan_ends,
)
from experiments.compact_moe_route.packed_ids import id_bits
from experiments.compact_moe_route.windowed_inverse import _max_pair


@triton.jit
def _pack_window(ids, words, checkpoints, ends, size, experts: tl.constexpr, window_routes: tl.constexpr,
                 windows: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
                 bits: tl.constexpr, per_word: tl.constexpr, window_words: tl.constexpr, word_block: tl.constexpr,
                 field_block: tl.constexpr):
    """Pack one window's IDs into its own words and count its experts."""
    window = tl.program_id(0)
    local = tl.arange(0, window_block)
    index = window * window_routes + local
    valid = (local < window_routes) & (index < size)
    count = tl.histogram(tl.load(ids + index, valid, 0).to(tl.int32), expert_block, mask=valid)
    expert = tl.arange(0, expert_block)
    if window == windows - 1:
        tl.store(ends + expert, count, expert < experts)
    else:
        tl.store(checkpoints + window * experts + expert, count, expert < experts)
    word = tl.arange(0, word_block)
    field = tl.arange(0, field_block)
    position = word[:, None] * per_word + field[None, :]
    inside = (field[None, :] < per_word) & (position < window_routes) & (window * window_routes + position < size)
    value = tl.load(ids + window * window_routes + position, inside, 0).to(tl.int32)
    packed = tl.sum(tl.where(inside, value << (field[None, :] * bits), 0), axis=1)
    tl.store(words + window * window_words + word,
             packed, (word < window_words) & (window * window_routes + word * per_word < size))


@triton.jit
def _ids_at(words, index, valid, fill, bits: tl.constexpr, per_word: tl.constexpr, window_routes: tl.constexpr,
            window_words: tl.constexpr):
    if bits == 0:  # unpacked IDs (UInt8 or int32), one per element
        return tl.where(valid, tl.load(words + index, valid, 0).to(tl.int32), fill)
    window = index // window_routes
    local = index - window * window_routes
    word = tl.load(words + window * window_words + local // per_word, valid, 0)
    return tl.where(valid, (word >> ((local % per_word) * bits)) & ((1 << bits) - 1), fill)


@triton.jit
def _rows(words, checkpoints, ends, start, size, experts: tl.constexpr, window_routes: tl.constexpr,
          window_block: tl.constexpr, tile_routes: tl.constexpr, tile_block: tl.constexpr,
          expert_block: tl.constexpr, bits: tl.constexpr, per_word: tl.constexpr, word_block: tl.constexpr,
          word_prefix: tl.constexpr, window_words: tl.constexpr):
    """Stable rows of one tile of slot-order assignments: sorted position, slot, row and validity."""
    window = start // window_routes
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (0 < expert) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert, (window > 0) & (expert < experts), 0).to(tl.int32)
    if tile_routes < window_routes:
        prior_routes = start % window_routes
        if prior_routes != 0:
            if word_prefix:
                # Count the window prefix word by word: one load per word, and each field's shift is a constant.
                lane = tl.arange(0, word_block)
                word = tl.load(words + window * window_words + lane, lane * per_word < prior_routes, 0)
                for field in tl.static_range(per_word):
                    inside = lane * per_word + field < prior_routes
                    base += tl.histogram((word >> (field * bits)) & ((1 << bits) - 1), expert_block, mask=inside)
            else:
                local = tl.arange(0, window_block)
                earlier = local < prior_routes
                prior = _ids_at(words, start - prior_routes + local, earlier, 0, bits, per_word, window_routes,
                            window_words)
                base += tl.histogram(prior, expert_block, mask=earlier)
    local = tl.arange(0, tile_block)
    index = start + local
    selected = _ids_at(words, index, (local < tile_routes) & (index < size), experts, bits, per_word, window_routes,
                       window_words)
    order = tl.sort(selected * tile_block + local, descending=False)
    chosen = order // tile_block
    slot = order % tile_block
    previous = tl.gather(chosen, tl.maximum(local - 1, 0), 0)
    run_start = tl.where((local == 0) | (previous != chosen), local, 0)
    occurrence = local - tl.associative_scan(run_start, 0, _max_pair)
    row = tl.gather(base, tl.minimum(chosen, experts - 1), 0) + occurrence
    return slot, row, chosen < experts


@triton.jit
def _expand(words, checkpoints, ends, destination, size, top_k: tl.constexpr, experts: tl.constexpr,
            window_routes: tl.constexpr, window_block: tl.constexpr, tile_routes: tl.constexpr,
            tile_block: tl.constexpr, expert_block: tl.constexpr, bits: tl.constexpr, per_word: tl.constexpr,
            expert_order: tl.constexpr, word_block: tl.constexpr, word_prefix: tl.constexpr,
            window_words: tl.constexpr):
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _rows(words, checkpoints, ends, start, size, experts, window_routes, window_block,
                             tile_routes, tile_block, expert_block, bits, per_word, word_block, word_prefix,
                             window_words)
    if expert_order:
        tl.store(destination + row, (start + slot) // top_k, valid)
    else:
        tl.store(destination + start + slot, row, valid)


@triton.jit
def _combine(source, words, checkpoints, ends, probs, output, source_stride, tokens, top_k: tl.constexpr,
             experts: tl.constexpr, expert_block: tl.constexpr, window_routes: tl.constexpr,
             window_block: tl.constexpr, tile_tokens: tl.constexpr, tile_block: tl.constexpr,
             row_bits: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr, column_tiles: tl.constexpr,
             bits: tl.constexpr, per_word: tl.constexpr, word_block: tl.constexpr, word_prefix: tl.constexpr,
             window_words: tl.constexpr):
    tile_routes: tl.constexpr = tile_tokens * top_k
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _rows(words, checkpoints, ends, start, tokens * top_k, experts, window_routes, window_block,
                             tile_routes, tile_block, expert_block, bits, per_word, word_block, word_prefix,
                             window_words)
    ordered = tl.sort(tl.where(valid, (slot << row_bits) | row, 0x7fffffff), descending=False)
    token_in_tile = tl.arange(0, tile_tokens)
    token = tl.program_id(0) * tile_tokens + token_in_tile
    active = token < tokens
    for tile_offset in range(column_tiles):
        col = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(0, block)
        valid_out = active[:, None] & (col[None, :] < hidden)
        accum = tl.full((tile_tokens, block), 0, tl.float32)
        for i in tl.static_range(top_k):
            expert_row = tl.gather(ordered, token_in_tile * top_k + i, 0) & ((1 << row_bits) - 1)
            value = tl.load(source + expert_row[:, None].to(tl.int64) * source_stride + col[None, :], valid_out, 0)
            weight = tl.load(probs + token * top_k + i, active, 0)
            accum = tl.fma(value.to(tl.float32), weight[:, None].to(tl.float32), accum)
        tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], accum, valid_out)


def prepare_packed_checkpoints(ids, experts, *, window_tokens=512):
    """Returns (words, CheckpointRoute); the router IDs are not needed afterwards.

    Two launches: one kernel packs each window and counts its experts, one scans the counts.
    Above 65,536 tokens the running counts are stored as int32 instead of uint16; the lookup
    kernels read either width through the pointer type.
    """
    tokens, top_k = ids.shape
    if not (ids.is_contiguous() and 1 <= experts <= 256 and 1 <= tokens and ids.numel() < 2 ** 28
            and window_tokens in (32, 64, 128, 256, 512)):
        raise ValueError("unsupported packed checkpoint shape")
    bits = id_bits(experts)
    per_word = 32 // bits
    window_routes = window_tokens * top_k
    windows = triton.cdiv(tokens, window_tokens)
    window_words = triton.cdiv(window_routes, per_word)
    last_routes = tokens * top_k - (windows - 1) * window_routes
    words = torch.empty((windows - 1) * window_words + triton.cdiv(last_routes, per_word), dtype=torch.int32,
                        device=ids.device)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16 if tokens <= 65536 else torch.int32,
                              device=ids.device)
    ends = torch.empty(experts, dtype=torch.int32, device=ids.device)
    expert_block = triton.next_power_of_2(experts)
    _pack_window[(windows,)](ids, words, checkpoints, ends, ids.numel(), experts, window_routes, windows, expert_block,
                             triton.next_power_of_2(window_routes), bits, per_word, window_words,
                             triton.next_power_of_2(window_words), triton.next_power_of_2(per_word))
    scan_block = triton.next_power_of_2(max(1, windows - 1))
    if scan_block * expert_block <= 4096:
        _scan_counts[(1,)](checkpoints, ends, experts, windows, scan_block, expert_block)
    else:
        if windows > 1:
            _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, scan_block)
        _scan_ends[(1,)](ends, experts, expert_block)
    return words, CheckpointRoute(ends, checkpoints, window_tokens)


def resident_bytes(words, route):
    return words.nbytes + route.checkpoints.nbytes + route.offsets.nbytes


def _word_block(window_routes, per_word):
    return triton.next_power_of_2(triton.cdiv(window_routes, per_word))


def _use_word_prefix(word_prefix, window_routes):
    """Counting the window prefix word by word pays once the prefix is long (measured: 4,096 IDs yes, 1,024 no)."""
    return window_routes >= 2048 if word_prefix is None else word_prefix


def expand_packed(words, route, destination, tokens, top_k, *, expert_order, tile_tokens="auto", word_prefix=None):
    """FC1 map (expert_order=True) or slot-order rank map, read from the packed words."""
    experts = route.offsets.numel()
    bits = id_bits(experts)
    if tile_tokens == "auto":  # same rule as expand_checkpoints
        sms = torch.cuda.get_device_properties(words.device).multi_processor_count
        target = max(1, tokens // (4 * sms))
        tile_tokens = 1 << (target.bit_length() - 1)
        tile_tokens = max(1, min(max(tile_tokens, route.window_tokens // 16), route.window_tokens, 128))
    window_routes, tile_routes = route.window_tokens * top_k, tile_tokens * top_k
    _expand[(triton.cdiv(tokens * top_k, tile_routes),)](
        words, route.checkpoints, route.offsets, destination, tokens * top_k, top_k, experts, window_routes,
        triton.next_power_of_2(window_routes), tile_routes, triton.next_power_of_2(tile_routes),
        triton.next_power_of_2(experts), bits, 32 // bits, expert_order, _word_block(window_routes, 32 // bits),
        _use_word_prefix(word_prefix, window_routes), triton.cdiv(window_routes, 32 // bits))
    return destination


def combine_packed(source, words, probabilities, route, *, tile_tokens=8, block=128, column_tiles=4, word_prefix=None):
    tokens, top_k = probabilities.shape
    experts = route.offsets.numel()
    bits = id_bits(experts)
    hidden = source.shape[1]
    output = source.new_empty((tokens, hidden))
    window_routes = route.window_tokens * top_k
    _combine[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block * column_tiles))](
        source, words, route.checkpoints, route.offsets, probabilities, output, source.stride(0), tokens, top_k,
        experts, triton.next_power_of_2(experts), window_routes, triton.next_power_of_2(window_routes), tile_tokens,
        triton.next_power_of_2(tile_tokens * top_k), (tokens * top_k - 1).bit_length(), hidden, block,
        min(column_tiles, triton.cdiv(hidden, block)), bits, 32 // bits, _word_block(window_routes, 32 // bits),
        _use_word_prefix(word_prefix, window_routes), triton.cdiv(window_routes, 32 // bits))
    return output
