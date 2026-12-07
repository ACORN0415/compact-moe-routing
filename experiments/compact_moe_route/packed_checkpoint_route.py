"""Checkpoint route whose lookups read bit-packed router IDs directly.

The route keeps the IDs in slot order at ceil(log2 experts) bits each, with
32 // bits whole IDs per int32 word (packed_ids.pack_ids), plus the plain
token-window checkpoints. It is strictly lossless. Unlike the control in
packed_ids, lookups do not unpack into a UInt8 workspace first: every kernel
extracts the IDs it needs from the words with one shift and mask.
"""

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints
from experiments.compact_moe_route.packed_ids import id_bits, pack_ids
from experiments.compact_moe_route.windowed_inverse import _max_pair


@triton.jit
def _ids_at(words, index, valid, fill, bits: tl.constexpr, per_word: tl.constexpr):
    if bits == 0:  # unpacked IDs (UInt8 or int32), one per element
        return tl.where(valid, tl.load(words + index, valid, 0).to(tl.int32), fill)
    word = tl.load(words + index // per_word, valid, 0)
    return tl.where(valid, (word >> ((index % per_word) * bits)) & ((1 << bits) - 1), fill)


@triton.jit
def _rows(words, checkpoints, ends, start, size, experts: tl.constexpr, window_routes: tl.constexpr,
          window_block: tl.constexpr, tile_routes: tl.constexpr, tile_block: tl.constexpr,
          expert_block: tl.constexpr, bits: tl.constexpr, per_word: tl.constexpr, word_block: tl.constexpr,
          word_prefix: tl.constexpr):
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
                first = start - prior_routes
                lane = first // per_word + tl.arange(0, word_block)
                word = tl.load(words + lane, lane * per_word < start, 0)
                for field in tl.static_range(per_word):
                    index = lane * per_word + field
                    inside = (index >= first) & (index < start)
                    base += tl.histogram((word >> (field * bits)) & ((1 << bits) - 1), expert_block, mask=inside)
            else:
                local = tl.arange(0, window_block)
                earlier = local < prior_routes
                prior = _ids_at(words, start - prior_routes + local, earlier, 0, bits, per_word)
                base += tl.histogram(prior, expert_block, mask=earlier)
    local = tl.arange(0, tile_block)
    index = start + local
    selected = _ids_at(words, index, (local < tile_routes) & (index < size), experts, bits, per_word)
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
            expert_order: tl.constexpr, word_block: tl.constexpr, word_prefix: tl.constexpr):
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _rows(words, checkpoints, ends, start, size, experts, window_routes, window_block,
                             tile_routes, tile_block, expert_block, bits, per_word, word_block, word_prefix)
    if expert_order:
        tl.store(destination + row, (start + slot) // top_k, valid)
    else:
        tl.store(destination + start + slot, row, valid)


@triton.jit
def _combine(source, words, checkpoints, ends, probs, output, source_stride, tokens, top_k: tl.constexpr,
             experts: tl.constexpr, expert_block: tl.constexpr, window_routes: tl.constexpr,
             window_block: tl.constexpr, tile_tokens: tl.constexpr, tile_block: tl.constexpr,
             row_bits: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr, column_tiles: tl.constexpr,
             bits: tl.constexpr, per_word: tl.constexpr, word_block: tl.constexpr, word_prefix: tl.constexpr):
    tile_routes: tl.constexpr = tile_tokens * top_k
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _rows(words, checkpoints, ends, start, tokens * top_k, experts, window_routes, window_block,
                             tile_routes, tile_block, expert_block, bits, per_word, word_block, word_prefix)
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
    """Returns (words, CheckpointRoute); the router IDs are not needed afterwards."""
    return pack_ids(ids, experts), prepare_checkpoints(ids, experts, window_tokens=window_tokens)


def resident_bytes(words, route):
    return words.nbytes + route.checkpoints.nbytes + route.offsets.nbytes


def _word_block(window_routes, per_word):
    return triton.next_power_of_2(window_routes // per_word + 2)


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
        _use_word_prefix(word_prefix, window_routes))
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
        _use_word_prefix(word_prefix, window_routes))
    return output
