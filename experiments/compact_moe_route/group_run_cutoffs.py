"""Predecessor counts for packed cutoff groups with optional holes or runs."""

import triton
import triton.language as tl

from experiments.compact_moe_route.ef_cutoffs import _popcount


@triton.jit
def group_predecessor(payload, directory, key, valid, width: tl.constexpr, field_bits: tl.constexpr):
    active = valid & (key >= 0)
    group = tl.maximum(key, 0) // width
    target = tl.maximum(key, 0) % width
    entry = tl.load(directory + group, active, 0)
    next_entry = tl.load(directory + group + 1, active, 0)
    mode = (entry & 3).to(tl.int32)
    start = ((entry >> 2) & ((1 << field_bits) - 1)).to(tl.int32)
    stop = ((next_entry >> 2) & ((1 << field_bits) - 1)).to(tl.int32)
    length = stop - start
    prefix = (entry >> (field_bits + 2)).to(tl.int32)

    bitmap = active & (mode == 1)
    word = target // 32
    bits = tl.full(target.shape, 0, tl.uint32)
    for byte in tl.static_range(4):
        bits |= tl.load(payload + start + 4 * word + byte, bitmap, 0).to(tl.uint32) << (8 * byte)
    prior_word = tl.load(payload + start + 4 * ((length + 1) // 5) + word - 1, bitmap & (word > 0), 0)
    word_mask = tl.full(target.shape, 0xffffffff, tl.uint32) >> (31 - target % 32)
    bitmap_rank = prior_word.to(tl.int32) + _popcount(bits & word_mask)

    runs = mode == 3
    stride = tl.where(runs, 3, 1)
    left = tl.full(target.shape, 0, tl.int32)
    right = tl.where(active & ~bitmap, tl.where(runs, length // 3, length), 0)
    searching = left < right
    while tl.max(searching.to(tl.int32), 0) > 0:
        mid = (left + right) // 2
        value = tl.load(payload + start + stride * mid, searching, 0).to(tl.int32)
        next_left = searching & (value <= target)
        left = tl.where(next_left, mid + 1, left)
        right = tl.where(searching & ~next_left, mid, right)
        searching = left < right
    run_start = start + 3 * (left - 1)
    run_valid = active & runs & (left > 0)
    first = tl.load(payload + run_start, run_valid, 0).to(tl.int32)
    last = tl.load(payload + run_start + 1, run_valid, 0).to(tl.int32)
    run_prefix = tl.load(payload + run_start + 2, run_valid, 0).to(tl.int32)
    run_rank = tl.where(run_valid, run_prefix + tl.minimum(target, last) - first + 1, 0)
    list_rank = tl.where(mode == 2, target + 1 - left, left)
    rank = tl.where(bitmap, bitmap_rank, tl.where(runs, run_rank, list_rank))
    return tl.where(active, prefix + rank, 0)
