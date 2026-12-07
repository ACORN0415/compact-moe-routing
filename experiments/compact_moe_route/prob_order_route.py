"""Strictly lossless routes that recover slot order from the probabilities.

The order-free routes (window alphabet, section 16) store each token's expert
set and its probabilities in ascending expert order. They drop the router's
slot order, so the combine adds a token's rows in a different order.

Routers emit slots in descending score order. This route therefore restores
the slot order at lookup time by sorting each token's stored probabilities in
descending order, with ties broken by ascending expert ID. Tokens whose real
slot order differs from that rule (ties in the stored dtype, or any router
that does not sort) are kept as exceptions: one int32 per token holding the
token index (16 bits) and the Lehmer code of its slot permutation (16 bits,
enough for top_k <= 8). Lookups rebuild the exact (tokens, top_k) ID
and probability tensors in slot order, then run the unchanged checkpoint
lookups. Correctness never depends on the descending-order assumption; only
the exception count does.

With tie_bits=True the route also keeps one bit per token that selects the
tie-break direction (ascending or descending expert ID). Almost every tie is a
single pair of equal stored probabilities, so one of the two directions
reproduces the slot order and the token needs no exception entry.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route import alphabet_route, mask_route
from experiments.compact_moe_route.mask_route import _tile_rows
from experiments.compact_moe_route.checkpoint_route import (
    CheckpointRoute, combine_checkpoints, expand_checkpoints, prepare_checkpoints,
)


INLINE_ARENA = 512  # arenas up to this many entries are scanned inside every lookup tile


class ProbOrderRoute(NamedTuple):
    base: NamedTuple  # AlphabetRoute or MaskRoute: sets, with probabilities in ascending expert order
    exceptions: torch.Tensor  # int32 (capacity,): token << 16 | Lehmer code of the slot permutation, any order
    count: torch.Tensor  # int32 (1,): exceptions found; lookups are valid only if count <= capacity
    flips: torch.Tensor | None = None  # int32 (ceil(tokens / 32),): bit t set = token t breaks ties by descending ID


@triton.jit
def _exceptions(ids, probs, exceptions, count, flips, tokens, capacity, top_k: tl.constexpr, k_block: tl.constexpr,
                tile: tl.constexpr, tie_bits: tl.constexpr):
    """Find the tokens whose slot order breaks the rule and append their codes to the arena."""
    token = tl.program_id(0) * tile + tl.arange(0, tile)
    slot = tl.arange(0, k_block)
    valid = (token[:, None] < tokens) & (slot[None, :] < top_k)
    address = token[:, None] * top_k + slot[None, :]
    e = tl.load(ids + address, valid, 0).to(tl.int32)
    p = tl.load(probs + address, valid, 0).to(tl.float32)
    position = tl.zeros((tile, k_block), tl.int32)
    rank = tl.zeros((tile, k_block), tl.int32)
    reverse = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other_p = tl.load(probs + token * top_k + i, token < tokens, 0).to(tl.float32)
        other = tl.load(ids + token * top_k + i, token < tokens, 0).to(tl.int32)
        position += (other[:, None] < e).to(tl.int32)
        before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] < e))
        rank += before.to(tl.int32)
        if tie_bits:
            before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] > e))
            reverse += before.to(tl.int32)
    differs = (tl.sum((valid & (rank != slot[None, :])).to(tl.int32), axis=1) != 0).to(tl.int32)
    if tie_bits:
        # Tokens that only the descending-ID tie-break reproduces set their bit and need no exception entry.
        flip = differs * (tl.sum((valid & (reverse != slot[None, :])).to(tl.int32), axis=1) == 0).to(tl.int32)
        differs = differs - flip
        lane = tl.arange(0, tile)
        for w in tl.static_range(tile // 32):
            word = tl.sum(tl.where(lane // 32 == w, flip << (lane % 32), 0))
            tl.store(flips + tl.program_id(0) * (tile // 32) + w, word, tl.program_id(0) * tile + w * 32 < tokens)
    found = tl.sum(differs)
    if found != 0:
        # Lehmer digit of slot s: later slots whose expert sorts before it; weight (top_k - 1 - s)!
        digit = tl.zeros((tile, k_block), tl.int32)
        for t in tl.static_range(top_k):
            later = tl.sum(tl.where(slot[None, :] == t, position, 0), axis=1)
            digit += ((later[:, None] < position) & (slot[None, :] < t)).to(tl.int32)
        weight = tl.zeros((k_block,), tl.int32)
        factorial = 1
        for s in tl.static_range(top_k - 1, -1, -1):
            weight = tl.where(slot == s, factorial, weight)
            factorial = factorial * (top_k - s)
        lehmer = tl.sum(tl.where(valid, digit * weight[None, :], 0), axis=1)
        first = tl.atomic_add(count, found)  # arena order is arbitrary; every token appears once
        index = first + tl.cumsum(differs) - differs
        tl.store(exceptions + index, (token << 16) | lehmer, (differs != 0) & (index < capacity))


@triton.jit
def _mask_prepare(ids, probs, masks, sorted_probs, exceptions, count, flips, tokens, capacity, top_k: tl.constexpr,
                  k_block: tl.constexpr, tile: tl.constexpr, tie_bits: tl.constexpr):
    """Bit masks, probabilities in ascending expert order and the exception list, in one pass over the router output."""
    token = tl.program_id(0) * tile + tl.arange(0, tile)
    slot = tl.arange(0, k_block)
    valid = (token[:, None] < tokens) & (slot[None, :] < top_k)
    address = token[:, None] * top_k + slot[None, :]
    e = tl.load(ids + address, valid, 0).to(tl.int32)
    raw = tl.load(probs + address, valid, 0)
    p = raw.to(tl.float32)
    tl.store(masks + token, tl.sum(tl.where(valid, 1 << e, 0), axis=1).to(masks.dtype.element_ty), token < tokens)
    position = tl.zeros((tile, k_block), tl.int32)
    rank = tl.zeros((tile, k_block), tl.int32)
    reverse = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other_p = tl.load(probs + token * top_k + i, token < tokens, 0).to(tl.float32)
        other = tl.load(ids + token * top_k + i, token < tokens, 0).to(tl.int32)
        position += (other[:, None] < e).to(tl.int32)
        before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] < e))
        rank += before.to(tl.int32)
        if tie_bits:
            before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] > e))
            reverse += before.to(tl.int32)
    tl.store(sorted_probs + token[:, None] * top_k + position, raw, valid)
    differs = (tl.sum((valid & (rank != slot[None, :])).to(tl.int32), axis=1) != 0).to(tl.int32)
    if tie_bits:
        # Tokens that only the descending-ID tie-break reproduces set their bit and need no exception entry.
        flip = differs * (tl.sum((valid & (reverse != slot[None, :])).to(tl.int32), axis=1) == 0).to(tl.int32)
        differs = differs - flip
        lane = tl.arange(0, tile)
        for w in tl.static_range(tile // 32):
            word = tl.sum(tl.where(lane // 32 == w, flip << (lane % 32), 0))
            tl.store(flips + tl.program_id(0) * (tile // 32) + w, word, tl.program_id(0) * tile + w * 32 < tokens)
    found = tl.sum(differs)
    if found != 0:
        digit = tl.zeros((tile, k_block), tl.int32)
        for t in tl.static_range(top_k):
            later = tl.sum(tl.where(slot[None, :] == t, position, 0), axis=1)
            digit += ((later[:, None] < position) & (slot[None, :] < t)).to(tl.int32)
        weight = tl.zeros((k_block,), tl.int32)
        factorial = 1
        for s in tl.static_range(top_k - 1, -1, -1):
            weight = tl.where(slot == s, factorial, weight)
            factorial = factorial * (top_k - s)
        lehmer = tl.sum(tl.where(valid, digit * weight[None, :], 0), axis=1)
        first = tl.atomic_add(count, found)
        index = first + tl.cumsum(differs) - differs
        tl.store(exceptions + index, (token << 16) | lehmer, (differs != 0) & (index < capacity))


@triton.jit
def _alphabet_scan(checkpoints, ends, bits, count, experts: tl.constexpr, windows: tl.constexpr,
                   window_block: tl.constexpr, expert_block: tl.constexpr, bit_block: tl.constexpr,
                   with_checkpoints: tl.constexpr):
    """Running window counts (optional), inclusive expert ends, window bit offsets and a cleared exception count."""
    expert = tl.arange(0, expert_block)
    total = tl.load(ends + expert, expert < experts, 0)
    if with_checkpoints:
        window = tl.arange(0, window_block)
        valid = (window[:, None] < windows - 1) & (expert[None, :] < experts)
        address = checkpoints + window[:, None] * experts + expert[None, :]
        counts = tl.load(address, valid, 0).to(tl.int32)
        tl.store(address, tl.cumsum(counts, axis=0), valid)
        total += tl.sum(counts, axis=0)
    tl.store(ends + expert, tl.cumsum(total), expert < experts)
    w = tl.arange(0, bit_block)
    tl.store(bits + w, tl.cumsum(tl.load(bits + w, w <= windows, 0)), w <= windows)
    tl.store(count, 0)


@triton.jit
def _alphabet_prepare(ids, probs, words, sorted_probs, local, bit_offsets, table, exceptions, count, flips, tokens,
                      capacity, top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr,
                      window_tokens: tl.constexpr, tile: tl.constexpr, word_block: tl.constexpr,
                      tie_bits: tl.constexpr):
    """Window-alphabet ranks, expert-order probabilities and the exception list in one pass.

    A tile of 32 tokens fills a whole number of words (32 ranks of equal width), and full windows hold a
    multiple of 32 tokens. So each program owns its words: it clears them and ORs its ranks in.
    """
    first = tl.program_id(0) * tile
    token = first + tl.arange(0, tile)
    slot = tl.arange(0, k_block)
    valid = (token[:, None] < tokens) & (slot[None, :] < top_k)
    address = token[:, None] * top_k + slot[None, :]
    e = tl.load(ids + address, valid, 0).to(tl.int32)
    raw = tl.load(probs + address, valid, 0)
    p = raw.to(tl.float32)
    position = tl.zeros((tile, k_block), tl.int32)
    rank = tl.zeros((tile, k_block), tl.int32)
    reverse = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other_p = tl.load(probs + token * top_k + i, token < tokens, 0).to(tl.float32)
        other = tl.load(ids + token * top_k + i, token < tokens, 0).to(tl.int32)
        position += (other[:, None] < e).to(tl.int32)
        before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] < e))
        rank += before.to(tl.int32)
        if tie_bits:
            before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] > e))
            reverse += before.to(tl.int32)
    tl.store(sorted_probs + token[:, None] * top_k + position, raw, valid)
    window = first // window_tokens
    index_in_alphabet = tl.load(local + window * experts + e, valid, 0)
    code = tl.sum(tl.load(table + index_in_alphabet.to(tl.int64) * (top_k + 1) + position + 1, valid, 0), 1)
    start = tl.load(bit_offsets + window)
    in_window = tl.minimum(tokens - window * window_tokens, window_tokens)
    width = (tl.load(bit_offsets + window + 1) - start) // in_window
    bit = start.to(tl.int64) + (token - window * window_tokens).to(tl.int64) * width
    own = tl.arange(0, word_block)
    own_words = (tl.minimum(tile, tokens - first) * width + 31) // 32
    tl.store(words + (start + (first - window * window_tokens) * width) // 32 + own, 0, own < own_words)
    index = bit >> 5
    shift = bit & 31
    write = (token < tokens) & (width > 0)
    tl.atomic_or(words + index, (code << shift).to(tl.int32), write)
    tl.atomic_or(words + index + 1, (code >> (32 - shift)).to(tl.int32), write & (width + shift > 32))
    tl.atomic_or(words + index + 2, (code >> (64 - shift)).to(tl.int32), write & (width + shift > 64))
    differs = (tl.sum((valid & (rank != slot[None, :])).to(tl.int32), axis=1) != 0).to(tl.int32)
    if tie_bits:
        flip = differs * (tl.sum((valid & (reverse != slot[None, :])).to(tl.int32), axis=1) == 0).to(tl.int32)
        differs = differs - flip
        lane = tl.arange(0, tile)
        for w in tl.static_range(tile // 32):
            word = tl.sum(tl.where(lane // 32 == w, flip << (lane % 32), 0))
            tl.store(flips + tl.program_id(0) * (tile // 32) + w, word, first + w * 32 < tokens)
    found = tl.sum(differs)
    if found != 0:
        digit = tl.zeros((tile, k_block), tl.int32)
        for s in tl.static_range(top_k):
            later = tl.sum(tl.where(slot[None, :] == s, position, 0), axis=1)
            digit += ((later[:, None] < position) & (slot[None, :] < s)).to(tl.int32)
        weight = tl.zeros((k_block,), tl.int32)
        factorial = 1
        for s in tl.static_range(top_k - 1, -1, -1):
            weight = tl.where(slot == s, factorial, weight)
            factorial = factorial * (top_k - s)
        lehmer = tl.sum(tl.where(valid, digit * weight[None, :], 0), axis=1)
        entry = tl.atomic_add(count, found) + tl.cumsum(differs) - differs
        tl.store(exceptions + entry, (token << 16) | lehmer, (differs != 0) & (entry < capacity))


@triton.jit
def _radix_search(table, remaining, lo, hi, valid, column: tl.constexpr, row_stride: tl.constexpr,
                  stride: tl.constexpr, fan: tl.constexpr):
    """Advance lo towards the largest m in [lo, hi] with table[m, column] <= remaining, in steps of `stride`."""
    probe = tl.arange(0, fan)
    mid = lo[:, None] + probe[None, :] * stride
    inside = valid[:, None] & (probe[None, :] > 0) & (mid <= hi[:, None])
    value = tl.load(table + mid.to(tl.int64) * row_stride + column, inside, 0)
    taken = tl.sum((inside & (value <= remaining[:, None])).to(tl.int32), axis=1)
    lo = lo + taken * stride
    return lo, tl.minimum(hi, lo + stride - 1)


@triton.jit
def _decode_restore(words, bit_offsets, table, alphabet, sizes, sorted_probs, slot_ids, slot_probs, flips, tokens,
                    experts: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr, fan: tl.constexpr,
                    window_tokens: tl.constexpr, block: tl.constexpr, tie_bits: tl.constexpr):
    """Unrank each token's expert set and write IDs and probabilities in descending-probability order."""
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    window = token // window_tokens
    start = tl.load(bit_offsets + window, valid, 0)
    n = tl.minimum(tokens - window * window_tokens, window_tokens)
    width = (tl.load(bit_offsets + window + 1, valid, 0) - start) // n
    bit = start.to(tl.int64) + (token - window * window_tokens).to(tl.int64) * width
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    w0 = tl.load(words + index, valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(words + index + 1, valid & (width + shift > 32), 0).to(tl.uint32).to(tl.int64)
    w2 = tl.load(words + index + 2, valid & (width + shift > 64), 0).to(tl.uint32).to(tl.int64)
    low = (w0 | (w1 << 32)).to(tl.uint64) >> shift.to(tl.uint64)
    high = tl.where(shift > 0, (w2.to(tl.uint64) << (64 - shift).to(tl.uint64)), 0)
    remaining = (low | high).to(tl.int64) & ((tl.full((), 1, tl.int64) << width.to(tl.int64)) - 1)
    column = tl.arange(0, k_block)
    local = tl.zeros((block, k_block), tl.int32)
    upper = tl.load(sizes + window + 1, valid, top_k)
    for i in tl.static_range(top_k, 0, -1):
        lo = tl.full(token.shape, i - 1, tl.int32)
        hi = upper - 1
        if fan == 16:
            if experts > 16:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 16, 16)
            lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 1, 16)
        else:  # fan 4: strides 64, 16, 4, 1 cover 256 experts
            if experts > 64:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 64, 4)
            if experts > 16:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 16, 4)
            if experts > 4:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 4, 4)
            lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 1, 4)
        remaining -= tl.load(table + lo.to(tl.int64) * (top_k + 1) + i, valid, 0)
        local = tl.where(column[None, :] == i - 1, lo[:, None], local)
        upper = lo
    present = valid[:, None] & (column[None, :] < top_k)
    e = tl.load(alphabet + window[:, None] * experts + local, present, 0)
    address = token[:, None] * top_k + column[None, :]
    raw = tl.load(sorted_probs + address, present, 0)
    p = raw.to(tl.float32)
    rank = tl.zeros((block, k_block), tl.int32)
    if tie_bits:
        flip = ((tl.load(flips + token // 32, valid, 0) >> (token % 32)) & 1) != 0
    for i in tl.static_range(top_k):
        other = tl.load(sorted_probs + token * top_k + i, valid, 0).to(tl.float32)
        if tie_bits:
            tie = tl.where(flip[:, None], i > column[None, :], i < column[None, :])
        else:
            tie = i < column[None, :]
        before = (other[:, None] > p) | ((other[:, None] == p) & tie)
        rank += before.to(tl.int32)
    target = token[:, None] * top_k + rank
    tl.store(slot_ids + target, e, present)
    tl.store(slot_probs + target, raw, present)


@triton.jit
def _decode_inline(words, bit_offsets, table, checkpoints, ends, sorted_probs, slot_ids, slot_probs, flips, exceptions,
                   count, tokens, windows, experts: tl.constexpr, expert_block: tl.constexpr,
                   expert_log: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr, fan: tl.constexpr,
                   window_tokens: tl.constexpr, block: tl.constexpr, tie_bits: tl.constexpr, capacity: tl.constexpr,
                   arena_block: tl.constexpr, inline_exceptions: tl.constexpr, ordered: tl.constexpr):
    """_decode_restore without helper launches.

    A block lies inside one window, so the program rebuilds that window's active experts from the checkpoints
    and maps local indices to experts by binary search over the running active count. With inline_exceptions
    it also scans the arena for its tokens. With ordered=False it writes the IDs in ascending expert order and
    skips the probabilities, which is all the FC1 map needs.
    """
    first = tl.program_id(0) * block
    token = first + tl.arange(0, block)
    valid = token < tokens
    window = first // window_tokens
    expert = tl.arange(0, expert_block)
    inside = expert < experts
    upto = tl.load(ends + expert, inside, 0) - tl.load(ends + expert - 1, inside & (expert > 0), 0)
    if window < windows - 1:
        upto = tl.load(checkpoints + window * experts + expert, inside, 0).to(tl.int32)
    before = tl.load(checkpoints + (window - 1) * experts + expert, inside & (window > 0), 0).to(tl.int32)
    active = (inside & (upto > before)).to(tl.int32)
    reach = tl.cumsum(active)
    start = tl.load(bit_offsets + window)
    in_window = tl.minimum(tokens - window * window_tokens, window_tokens)
    width = (tl.load(bit_offsets + window + 1) - start) // in_window
    bit = start.to(tl.int64) + (token - window * window_tokens).to(tl.int64) * width
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    w0 = tl.load(words + index, valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(words + index + 1, valid & (width + shift > 32), 0).to(tl.uint32).to(tl.int64)
    w2 = tl.load(words + index + 2, valid & (width + shift > 64), 0).to(tl.uint32).to(tl.int64)
    low = (w0 | (w1 << 32)).to(tl.uint64) >> shift.to(tl.uint64)
    high = tl.where(shift > 0, (w2.to(tl.uint64) << (64 - shift).to(tl.uint64)), 0)
    remaining = (low | high).to(tl.int64) & ((tl.full((), 1, tl.int64) << width.to(tl.int64)) - 1)
    column = tl.arange(0, k_block)
    local = tl.zeros((block, k_block), tl.int32)
    upper = tl.where(valid, tl.sum(active), top_k)
    for i in tl.static_range(top_k, 0, -1):
        lo = tl.full(token.shape, i - 1, tl.int32)
        hi = upper - 1
        if fan == 16:
            if experts > 16:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 16, 16)
            lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 1, 16)
        else:
            if experts > 64:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 64, 4)
            if experts > 16:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 16, 4)
            if experts > 4:
                lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 4, 4)
            lo, hi = _radix_search(table, remaining, lo, hi, valid, i, top_k + 1, 1, 4)
        remaining -= tl.load(table + lo.to(tl.int64) * (top_k + 1) + i, valid, 0)
        local = tl.where(column[None, :] == i - 1, lo[:, None], local)
        upper = lo
    # Expert of local index l: the number of experts whose running active count is at most l.
    wanted = tl.reshape(local, (block * k_block,))
    found = tl.zeros((block * k_block,), tl.int32)
    for s in tl.static_range(expert_log):
        probe = tl.gather(reach, found + (expert_block >> (s + 1)) - 1, 0)
        found = tl.where(probe <= wanted, found + (expert_block >> (s + 1)), found)
    e = tl.reshape(found, (block, k_block)).to(slot_ids.dtype.element_ty)
    present = valid[:, None] & (column[None, :] < top_k)
    address = token[:, None] * top_k + column[None, :]
    if ordered:
        rank, p, _ = _tile_slots(sorted_probs, flips, exceptions, count, token, valid, top_k, k_block, block,
                                 capacity, arena_block, tie_bits, inline_exceptions)
        target = token[:, None] * top_k + rank
        tl.store(slot_ids + target, e, present)
        tl.store(slot_probs + target, tl.load(sorted_probs + address, present, 0), present)
    else:
        tl.store(slot_ids + address, e, present)


@triton.jit
def _mask_restore(masks, sorted_probs, slot_ids, slot_probs, flips, tokens, experts: tl.constexpr,
                  expert_block: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr, block: tl.constexpr,
                  tie_bits: tl.constexpr):
    """Expand each token's expert bit mask and write IDs and probabilities in descending-probability order."""
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    word = tl.load(masks + token, valid, 0).to(tl.int32)
    expert = tl.arange(0, expert_block)
    bits = ((word[:, None] >> expert[None, :]) & 1) * ((expert[None, :] < experts) & valid[:, None])
    place = tl.cumsum(bits, axis=1) - bits
    column = tl.arange(0, k_block)
    e = tl.zeros((block, k_block), tl.int32)
    for j in tl.static_range(top_k):
        chosen = tl.sum(tl.where((bits != 0) & (place == j), expert[None, :], 0), axis=1)
        e = tl.where(column[None, :] == j, chosen[:, None], e)
    present = valid[:, None] & (column[None, :] < top_k)
    raw = tl.load(sorted_probs + token[:, None] * top_k + column[None, :], present, 0)
    p = raw.to(tl.float32)
    rank = tl.zeros((block, k_block), tl.int32)
    if tie_bits:
        flip = ((tl.load(flips + token // 32, valid, 0) >> (token % 32)) & 1) != 0
    for i in tl.static_range(top_k):
        other = tl.load(sorted_probs + token * top_k + i, valid, 0).to(tl.float32)
        if tie_bits:
            tie = tl.where(flip[:, None], i > column[None, :], i < column[None, :])
        else:
            tie = i < column[None, :]
        before = (other[:, None] > p) | ((other[:, None] == p) & tie)
        rank += before.to(tl.int32)
    target = token[:, None] * top_k + rank
    tl.store(slot_ids + target, e.to(slot_ids.dtype.element_ty), present)
    tl.store(slot_probs + target, raw, present)


@triton.jit
def _lehmer_order(lehmer, top_k: tl.constexpr, k_block: tl.constexpr):
    """Decode a Lehmer code: entry s is the ascending-expert position of the element in slot s."""
    slot = tl.arange(0, k_block)
    wanted = tl.zeros((k_block,), tl.int32)
    used = slot >= top_k
    weight = 1
    for s in tl.static_range(top_k - 1, -1, -1):  # weights (top_k - 1 - s)!, smallest first
        weight = weight * (top_k - 1 - s) if s < top_k - 1 else 1
    for s in tl.static_range(top_k):
        digit = (lehmer // weight) % (top_k - s)
        free = (~used).to(tl.int32)
        order = tl.cumsum(free) - free
        chosen = tl.sum(tl.where((free != 0) & (order == digit), slot, 0))
        wanted = tl.where(slot == s, chosen, wanted)
        used = used | (slot == chosen)
        weight = weight // (top_k - 1 - s) if s < top_k - 1 else 1
    return wanted


@triton.jit
def _mask_slot_rows(masks, checkpoints, ends, first, tokens, experts: tl.constexpr, window_tokens: tl.constexpr,
                    tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
                    top_k: tl.constexpr, k_block: tl.constexpr):
    """Stable rows of a tile's assignments, indexed by ascending-expert position within the token."""
    token, bits, rows, place = _tile_rows(masks, checkpoints, ends, first, tokens, experts, window_tokens,
                                          tile_tokens, expert_block, window_block)
    column = tl.arange(0, k_block)
    canon = tl.zeros((tile_tokens, k_block), tl.int32)
    for j in tl.static_range(top_k):
        row = tl.sum(tl.where((bits != 0) & (place == j), rows, 0), axis=1)
        canon = tl.where(column[None, :] == j, row[:, None], canon)
    return token, canon


@triton.jit
def _tile_slots(probs, flips, exceptions, count, token, active, top_k: tl.constexpr, k_block: tl.constexpr,
                tile_tokens: tl.constexpr, capacity: tl.constexpr, arena_block: tl.constexpr,
                tie_bits: tl.constexpr, inline_exceptions: tl.constexpr):
    """Router slot of every ascending-expert position of a tile's tokens, and the float32 probabilities.

    With inline_exceptions the tile scans the used part of the arena for its own tokens and decodes their
    Lehmer codes, so no separate patch launch is needed.
    """
    column = tl.arange(0, k_block)
    present = active[:, None] & (column[None, :] < top_k)
    p = tl.load(probs + token[:, None] * top_k + column[None, :], present, 0).to(tl.float32)
    rank = tl.zeros((tile_tokens, k_block), tl.int32)
    if tie_bits:
        flip = ((tl.load(flips + token // 32, active, 0) >> (token % 32)) & 1) != 0
    for i in tl.static_range(top_k):
        other = tl.load(probs + token * top_k + i, active, 0).to(tl.float32)
        if tie_bits:
            tie = tl.where(flip[:, None], i > column[None, :], i < column[None, :])
        else:
            tie = i < column[None, :]
        rank += ((other[:, None] > p) | ((other[:, None] == p) & tie)).to(tl.int32)
    if inline_exceptions:
        used_entries = tl.minimum(tl.load(count), capacity)
        if used_entries != 0:
            first = tl.min(token)
            # Only the entries in use are scanned, 64 at a time, and the 2-D match runs only for chunks that
            # hold one of this tile's tokens. So the cost follows the exception count, not the arena size.
            for chunk in range((used_entries + arena_block - 1) // arena_block):
                entry = chunk * arena_block + tl.arange(0, arena_block)
                code = tl.load(exceptions + entry, entry < used_entries, 0)
                owner = (code >> 16) & 0xffff
                mine = (entry < used_entries) & (owner >= first) & (owner < first + tile_tokens)
                if tl.sum(mine.to(tl.int32)) != 0:
                    match = mine[None, :] & (owner[None, :] == token[:, None])
                    hit = tl.sum(match.to(tl.int32), axis=1) != 0
                    lehmer = tl.sum(tl.where(match, code[None, :] & 0xffff, 0), axis=1)
                    used = tl.broadcast_to((column >= top_k)[None, :], (tile_tokens, k_block))
                    exact = tl.zeros((tile_tokens, k_block), tl.int32)
                    weight = 1
                    for s in tl.static_range(top_k - 1, -1, -1):
                        weight = weight * (top_k - 1 - s) if s < top_k - 1 else 1
                    for s in tl.static_range(top_k):
                        digit = (lehmer // weight) % (top_k - s)
                        free = (~used).to(tl.int32)
                        order = tl.cumsum(free, axis=1) - free
                        chosen = (free != 0) & (order == digit[:, None])
                        exact = tl.where(chosen, s, exact)
                        used = used | chosen
                        weight = weight // (top_k - 1 - s) if s < top_k - 1 else 1
                    rank = tl.where(hit[:, None], exact, rank)
    return rank, p, present


@triton.jit
def _mask_combine(source, masks, checkpoints, ends, probs, flips, exceptions, count, output, source_stride, tokens,
                  top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr,
                  tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
                  hidden: tl.constexpr, block: tl.constexpr, column_tiles: tl.constexpr, tie_bits: tl.constexpr,
                  capacity: tl.constexpr, arena_block: tl.constexpr, inline_exceptions: tl.constexpr):
    """Combine straight from the masks: rows by population counts, added in router slot order."""
    token, canon = _mask_slot_rows(masks, checkpoints, ends, tl.program_id(0) * tile_tokens, tokens, experts,
                                   window_tokens, tile_tokens, expert_block, window_block, top_k, k_block)
    active = token < tokens
    rank, p, present = _tile_slots(probs, flips, exceptions, count, token, active, top_k, k_block, tile_tokens,
                                   capacity, arena_block, tie_bits, inline_exceptions)
    for tile_offset in range(column_tiles):
        col = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(0, block)
        valid_out = active[:, None] & (col[None, :] < hidden)
        accum = tl.full((tile_tokens, block), 0, tl.float32)
        for s in tl.static_range(top_k):
            pick = present & (rank == s)
            row = tl.sum(tl.where(pick, canon, 0), axis=1)
            weight = tl.sum(tl.where(pick, p, 0), axis=1)
            value = tl.load(source + row[:, None].to(tl.int64) * source_stride + col[None, :], valid_out, 0)
            accum = tl.fma(value.to(tl.float32), weight[:, None], accum)
        tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], accum, valid_out)


@triton.jit
def _mask_rank_map(masks, checkpoints, ends, probs, flips, exceptions, count, destination, tokens,
                   top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr,
                   tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
                   tie_bits: tl.constexpr, capacity: tl.constexpr, arena_block: tl.constexpr):
    """Slot-order rank map straight from the masks, with the exception arena scanned in the tile."""
    token, canon = _mask_slot_rows(masks, checkpoints, ends, tl.program_id(0) * tile_tokens, tokens, experts,
                                   window_tokens, tile_tokens, expert_block, window_block, top_k, k_block)
    rank, p, present = _tile_slots(probs, flips, exceptions, count, token, token < tokens, top_k, k_block,
                                   tile_tokens, capacity, arena_block, tie_bits, True)
    tl.store(destination + token[:, None] * top_k + rank, canon, present)


@triton.jit
def _mask_combine_patch(source, masks, checkpoints, ends, probs, exceptions, count, capacity, output, source_stride,
                        tokens, top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr,
                        window_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
                        hidden: tl.constexpr, block: tl.constexpr):
    """Recompute the output row of one exception token in its stored slot order."""
    index = tl.program_id(0)
    if index < tl.minimum(tl.load(count), capacity):
        code = tl.load(exceptions + index)
        first = (code >> 16) & 0xffff
        wanted = _lehmer_order(code & 0xffff, top_k, k_block)
        token, canon = _mask_slot_rows(masks, checkpoints, ends, first, tokens, experts, window_tokens, 1,
                                       expert_block, window_block, top_k, k_block)
        column = tl.arange(0, k_block)
        p = tl.load(probs + first * top_k + column, column < top_k, 0).to(tl.float32)
        col = tl.program_id(1) * block + tl.arange(0, block)
        accum = tl.full((block,), 0, tl.float32)
        for s in tl.static_range(top_k):
            pick = (column < top_k) & (column == tl.sum(tl.where(column == s, wanted, 0)))
            row = tl.sum(tl.where(pick[None, :], canon, 0))
            weight = tl.sum(tl.where(pick, p, 0))
            value = tl.load(source + row.to(tl.int64) * source_stride + col, col < hidden, 0)
            accum = tl.fma(value.to(tl.float32), weight, accum)
        tl.store(output + first.to(tl.int64) * hidden + col, accum, col < hidden)


@triton.jit
def _patch(slot_ids, slot_probs, exceptions, count, capacity, top_k: tl.constexpr, k_block: tl.constexpr):
    """Rewrite one exception token from the default order to its stored slot order."""
    index = tl.program_id(0)
    if index < tl.minimum(tl.load(count), capacity):
        code = tl.load(exceptions + index)
        token = (code >> 16) & 0xffff
        lehmer = code & 0xffff
        slot = tl.arange(0, k_block)
        valid = slot < top_k
        e = tl.load(slot_ids + token * top_k + slot, valid, 0)
        p = tl.load(slot_probs + token * top_k + slot, valid, 0)
        wide = e.to(tl.int32)
        position = tl.sum((valid[None, :] & (wide[None, :] < wide[:, None])).to(tl.int32), axis=1)
        wanted = _lehmer_order(lehmer, top_k, k_block)
        source = tl.sum(tl.where(valid[None, :] & (position[None, :] == wanted[:, None]), slot[None, :], 0), axis=1)
        tl.store(slot_ids + token * top_k + slot, tl.gather(e, source, 0), valid)
        tl.store(slot_probs + token * top_k + slot, tl.gather(p, source, 0), valid)


def in_place_launch(in_place_probs):
    """Launch options for a preparation kernel that reorders the probabilities in place.

    A program reads each token's probabilities and later overwrites them. In program order every load precedes
    every store, but that order only holds within one warp: with several warps, one warp can store a token's
    reordered values before another warp has loaded them (or before a replica of the same lanes has). This
    showed up as spurious exceptions with top-2 alphabet sets. One warp per program removes the hazard.
    """
    return dict(num_warps=1) if in_place_probs else {}


def prepare_prob_order_route(ids, probs, experts, *, window_tokens=512, capacity=None, set_code="alphabet",
                             tie_bits=False, narrow_masks=True, in_place_probs=False, fused_alphabet=True):
    """set_code: "alphabet" (window-alphabet rank, section 16), "mask" (one bit mask per token, <= 32 experts) or
    "ranked" (the mask's fixed-width subset rank, decoded by table in the lookup kernels, <= 32 experts).

    tie_bits adds one tie-direction bit per token and shrinks the default arena from tokens / 16 to tokens / 32.
    narrow_masks stores the bit masks as uint8 for up to 8 experts and uint16 for up to 16.
    in_place_probs reorders the caller's probability tensor into expert order instead of allocating a copy
    (not available with fused_alphabet=False). The route then owns that tensor; the slot-order values come back through restore().
    fused_alphabet builds the alphabet sets, expert-order probabilities and exceptions in one pass over the
    router output (same stored format as the separate passes it replaces).
    """
    tokens, top_k = ids.shape
    if top_k > 8 or tokens > 65536:
        raise ValueError("exception codes hold at most 8 slots and 65,536 tokens")
    if capacity is None:
        capacity = max(16, tokens // (32 if tie_bits else 16))
    ids, probs = ids.contiguous(), probs.contiguous()
    exceptions = torch.empty(capacity, dtype=torch.int32, device=ids.device)
    # The fused alphabet scan and the checkpoint count launch clear the counter; only the old passes need a fill.
    count = (torch.zeros if set_code == "alphabet" and not fused_alphabet else torch.empty)(
        1, dtype=torch.int32, device=ids.device)
    flips = torch.empty(triton.cdiv(tokens, 32), dtype=torch.int32, device=ids.device) if tie_bits else None
    bits = flips if tie_bits else count  # unused pointer when tie_bits is off
    if set_code == "ranked":
        from experiments.compact_moe_route import ranked_mask_route
        base = ranked_mask_route.prepare(ids, probs, experts, exceptions, count, flips, capacity,
                                         window_tokens=window_tokens, tie_bits=tie_bits,
                                         in_place_probs=in_place_probs)
        return ProbOrderRoute(base, exceptions, count, flips)
    if set_code == "mask":
        if experts > 32:
            raise ValueError("bit-mask sets hold at most 32 experts")
        # One pass builds masks, expert-order probabilities and exceptions; the counts come from the checkpoint kernels.
        mask_dtype = torch.uint8 if experts <= 8 else torch.uint16 if experts <= 16 else torch.int32
        masks = torch.empty(tokens, dtype=mask_dtype if narrow_masks else torch.int32, device=ids.device)
        sorted_probs = probs if in_place_probs else torch.empty_like(probs)
        counts = prepare_checkpoints(ids, experts, window_tokens=window_tokens, clear=count)  # also zeroes count
        _mask_prepare[(triton.cdiv(tokens, 32),)](ids, probs, masks, sorted_probs, exceptions, count, bits, tokens,
                                                  capacity, top_k, triton.next_power_of_2(top_k), 32, tie_bits,
                                                  **in_place_launch(in_place_probs))
        base = mask_route.MaskRoute(masks, sorted_probs, counts.offsets, counts.checkpoints, window_tokens, top_k)
        return ProbOrderRoute(base, exceptions, count, flips)
    if not fused_alphabet:
        base = alphabet_route.prepare_alphabet_route(ids, probs, experts, window_tokens=window_tokens)
        _exceptions[(triton.cdiv(tokens, 32),)](ids, probs, exceptions, count, bits, tokens, capacity, top_k,
                                                triton.next_power_of_2(top_k), 32, tie_bits)
        return ProbOrderRoute(base, exceptions, count, flips)
    # Same stored format in three launches (four for large count matrices): count, scan, pack with exceptions.
    if not (experts <= 256 and math.comb(experts, top_k) < 2**63 and window_tokens in (32, 64, 128, 256, 512)):
        raise ValueError("unsupported alphabet route shape")
    device = ids.device
    windows = triton.cdiv(tokens, window_tokens)
    max_bits = max(1, math.ceil(math.log2(math.comb(experts, top_k))))
    words = torch.empty(triton.cdiv(tokens * max_bits, 32) + 2, dtype=torch.int32, device=device)
    sorted_probs = probs if in_place_probs else torch.empty_like(probs)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16, device=device)
    ends = torch.empty(experts, dtype=torch.int32, device=device)
    local = torch.empty((windows, experts), dtype=torch.int32, device=device)
    bit_offsets = torch.empty(windows + 1, dtype=torch.int32, device=device)
    table = alphabet_route.binomial_table(experts, top_k, device)
    widths = alphabet_route.width_table(experts, top_k, device)
    expert_block, k_block = triton.next_power_of_2(experts), triton.next_power_of_2(top_k)
    alphabet_route._count[(windows,)](ids, checkpoints, ends, local, bit_offsets, widths, tokens, top_k, experts,
                                      expert_block, window_tokens, windows,
                                      triton.next_power_of_2(window_tokens * top_k))
    window_block = triton.next_power_of_2(max(1, windows - 1))
    one_program = window_block * expert_block <= 4096
    if windows > 1 and not one_program:
        alphabet_route._scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, window_block)
    _alphabet_scan[(1,)](checkpoints, ends, bit_offsets, count, experts, windows, window_block, expert_block,
                         triton.next_power_of_2(windows + 1), windows > 1 and one_program)
    _alphabet_prepare[(triton.cdiv(tokens, 32),)](
        ids, probs, words, sorted_probs, local, bit_offsets, table, exceptions, count, bits, tokens, capacity, top_k,
        k_block, experts, window_tokens, 32, triton.next_power_of_2(max_bits), tie_bits,
        **in_place_launch(in_place_probs))
    base = alphabet_route.AlphabetRoute(words, bit_offsets, sorted_probs, ends, checkpoints, table, widths,
                                        window_tokens, top_k)
    return ProbOrderRoute(base, exceptions, count, flips)


def _is_mask(route):
    return isinstance(route.base, mask_route.MaskRoute)


def _is_ranked(route):
    return type(route.base).__name__ == "RankedMaskRoute"


def _ranked_direct():
    from experiments.compact_moe_route import ranked_mask_route
    return ranked_mask_route.DIRECT_EXPERTS


def _checkpoints(route):
    base = route.base
    return CheckpointRoute(base.offsets, base.checkpoints, base.window_tokens)


def resident_bytes(route, *, allocated=False):
    """Base route plus the exceptions in use (or the whole arena with allocated=True)."""
    capacity = route.exceptions.numel()
    used = capacity if allocated else min(int(route.count), capacity)
    base = route.base
    if _is_mask(route):
        set_bytes = base.masks.nbytes + base.offsets.nbytes + base.checkpoints.nbytes
    elif _is_ranked(route):
        from experiments.compact_moe_route import ranked_mask_route
        set_bytes = ranked_mask_route.set_bytes(base, base.probs.shape[0])
    else:
        set_bytes = alphabet_route.resident_bytes(base)
    return set_bytes + 4 * used + route.count.nbytes + (0 if route.flips is None else route.flips.nbytes)


def workspaces(route, tokens):
    """Transient lookup buffers; allocate once outside a captured graph."""
    base = route.base
    experts = base.offsets.numel()
    device = base.offsets.device
    space = dict(slot_ids=torch.empty(tokens, base.top_k, dtype=alphabet_route.workspace_dtype(experts), device=device),
                 slot_probs=torch.empty_like(base.probs))
    if not _is_mask(route) and not _is_ranked(route):
        windows = base.bit_offsets.numel() - 1
        space.update(alphabet=torch.empty((windows, experts), dtype=torch.int32, device=device),
                     sizes=torch.empty(windows + 1, dtype=torch.int32, device=device))
    return space


def restore(route, tokens, space, *, patch=True, block=None, fan=None, inline=True, ordered=True):
    """Rebuild the router's ID and probability tensors in slot order.

    With patch=False the exception tokens stay in the default order, which is
    enough for the FC1 map because it does not depend on slot order. With
    ordered=False (alphabet sets, inline only) the IDs come back in ascending
    expert order and the probabilities are not written. inline=True decodes
    alphabet sets without the active-list launch, and without the patch launch
    when the arena holds at most INLINE_ARENA entries.
    """
    base = route.base
    top_k = base.top_k
    experts = base.offsets.numel()
    k_block = triton.next_power_of_2(top_k)
    # Few tokens: latency-bound, so two 16-way probes per slot. Many tokens: throughput-bound, so four 4-way probes.
    if fan is None:
        fan = 16 if tokens <= 4096 else 4
    if block is None:
        block = 16 if fan == 16 else 32
    tie_bits = route.flips is not None
    bits = route.flips if tie_bits else route.count
    if _is_ranked(route):
        from experiments.compact_moe_route import ranked_mask_route
        return ranked_mask_route.restore(route, tokens, space, inline=patch)
    if _is_mask(route):
        _mask_restore[(triton.cdiv(tokens, block),)](base.masks, base.probs, space["slot_ids"], space["slot_probs"],
                                                     bits, tokens, experts, triton.next_power_of_2(experts), top_k,
                                                     k_block, block, tie_bits)
    elif inline:
        if experts > 256:
            raise ValueError("the two-level search covers at most 256 experts")
        capacity = route.exceptions.numel()
        scan = patch and ordered and capacity <= INLINE_ARENA
        expert_block = triton.next_power_of_2(experts)
        _decode_inline[(triton.cdiv(tokens, block),)](
            base.words, base.bit_offsets, base.table, base.checkpoints, base.offsets, base.probs, space["slot_ids"],
            space["slot_probs"], bits, route.exceptions, route.count, tokens, base.bit_offsets.numel() - 1, experts,
            expert_block, expert_block.bit_length() - 1, top_k, k_block, fan, base.window_tokens, block, tie_bits,
            capacity, min(64, triton.next_power_of_2(capacity)), scan, ordered)
        if scan or not patch:
            return space["slot_ids"], space["slot_probs"]
    else:
        if experts > 256:
            raise ValueError("the two-level search covers at most 256 experts")
        windows = base.bit_offsets.numel() - 1
        alphabet_route._active_lists[(windows,)](base.checkpoints, base.offsets, space["alphabet"], space["sizes"],
                                                 experts, triton.next_power_of_2(experts), windows)
        _decode_restore[(triton.cdiv(tokens, block),)](
            base.words, base.bit_offsets, base.table, space["alphabet"], space["sizes"], base.probs,
            space["slot_ids"], space["slot_probs"], bits, tokens, experts, top_k, k_block, fan,
            base.window_tokens, block, tie_bits)
    if patch:
        capacity = route.exceptions.numel()
        _patch[(capacity,)](space["slot_ids"], space["slot_probs"], route.exceptions, route.count, capacity, top_k, k_block)
    return space["slot_ids"], space["slot_probs"]


def expand_prob_order(route, tokens, space, destination, *, expert_order):
    """FC1 map (expert_order=True) or the slot-order rank map."""
    base = route.base
    if _is_ranked(route):
        from experiments.compact_moe_route import ranked_mask_route
        if base.offsets.numel() <= ranked_mask_route.DIRECT_EXPERTS:
            if expert_order:
                return ranked_mask_route.expand_fc1(base, tokens, destination)
            return ranked_mask_route.rank_map(route, tokens, destination)
        # Two-half ranks: decoding a tile's whole window prefix costs more than one decode pass over all tokens.
        ids, _ = restore(route, tokens, space, patch=not expert_order)
        return expand_checkpoints(ids, _checkpoints(route), destination, expert_order=expert_order,
                                  tile_tokens="auto")
    if expert_order and _is_mask(route):
        # The FC1 map does not depend on slot order, so it is read straight from the bit masks.
        experts = base.offsets.numel()
        tile = min(base.window_tokens, 64)
        mask_route._expand[(triton.cdiv(tokens, tile),)](
            base.masks, base.checkpoints, base.offsets, destination, tokens, experts, base.window_tokens, tile,
            triton.next_power_of_2(experts), base.window_tokens, base.top_k, True)
        return destination
    capacity = route.exceptions.numel()
    if _is_mask(route) and capacity <= INLINE_ARENA and route.flips is not None:
        # One launch. Worth it only when exceptions are rare, which the tie-direction bits ensure.
        experts, top_k, tie_bits = base.offsets.numel(), base.top_k, True
        tile = min(base.window_tokens, 64)
        _mask_rank_map[(triton.cdiv(tokens, tile),)](
            base.masks, base.checkpoints, base.offsets, base.probs, route.flips if tie_bits else route.count,
            route.exceptions, route.count, destination, tokens, top_k, triton.next_power_of_2(top_k), experts,
            base.window_tokens, tile, triton.next_power_of_2(experts), base.window_tokens, tie_bits, capacity,
            min(64, triton.next_power_of_2(capacity)))
        return destination
    ids, _ = restore(route, tokens, space, patch=not expert_order, ordered=not expert_order or _is_mask(route))
    return expand_checkpoints(ids, _checkpoints(route), destination, expert_order=expert_order, tile_tokens="auto")


def combine_prob_order(source, route, tokens, space, *, fused=True, tile_tokens=8, block=128, column_tiles=8):
    """Slot-order combine. Bit-mask routes combine straight from the masks unless fused=False.

    Arenas of at most INLINE_ARENA entries are scanned inside each tile; larger ones use a patch launch.
    """
    if fused and _is_ranked(route) and route.base.offsets.numel() <= _ranked_direct():
        from experiments.compact_moe_route import ranked_mask_route
        return ranked_mask_route.combine(source, route, tokens, tile_tokens=tile_tokens, block=block,
                                         column_tiles=column_tiles)
    if fused and _is_mask(route):
        base = route.base
        top_k, experts, hidden = base.top_k, base.offsets.numel(), source.shape[1]
        k_block, expert_block = triton.next_power_of_2(top_k), triton.next_power_of_2(experts)
        tie_bits = route.flips is not None
        output = source.new_empty((tokens, hidden))
        column_tiles = min(column_tiles, triton.cdiv(hidden, block))
        capacity = route.exceptions.numel()
        inline = capacity <= INLINE_ARENA
        _mask_combine[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block * column_tiles))](
            source, base.masks, base.checkpoints, base.offsets, base.probs, route.flips if tie_bits else route.count,
            route.exceptions, route.count, output, source.stride(0), tokens, top_k, k_block, experts,
            base.window_tokens, tile_tokens, expert_block, base.window_tokens, hidden, block, column_tiles, tie_bits,
            capacity, min(64, triton.next_power_of_2(capacity)), inline)
        if inline:
            return output
        _mask_combine_patch[(capacity, triton.cdiv(hidden, block))](
            source, base.masks, base.checkpoints, base.offsets, base.probs, route.exceptions, route.count, capacity,
            output, source.stride(0), tokens, top_k, k_block, experts, base.window_tokens, expert_block,
            base.window_tokens, hidden, block)
        return output
    ids, probs = restore(route, tokens, space)
    return combine_checkpoints(source, ids, probs, _checkpoints(route))
