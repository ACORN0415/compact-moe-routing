"""Inclusive rank over a bitmap of composite routing cutoff keys."""

import triton
import triton.language as tl

from experiments.compact_moe_route.ef_cutoffs import _popcount


@triton.jit
def write_bitmap_point(bitmap, key, valid):
    tl.atomic_or(bitmap + key // 32, 1 << (key % 32), valid, sem="relaxed")


@triton.jit
def bitmap_group_counts(bitmap, counts, words: tl.constexpr, groups: tl.constexpr,
                        interval: tl.constexpr, block: tl.constexpr, scan: tl.constexpr):
    group = tl.program_id(0) * block + tl.arange(0, block)
    word = group[:, None] * interval + tl.arange(0, interval)[None, :]
    values = tl.load(bitmap + word, word < words, 0)
    count = tl.sum(_popcount(values), 1)
    if scan:
        prefix = tl.cumsum(count) - count
        tl.store(counts + group, prefix, group < groups)
    else:
        tl.store(counts + group + 1, count, group + 1 < groups)
        if tl.program_id(0) == 0:
            tl.store(counts, 0)


@triton.jit
def bitmap_predecessor(bitmap, prefixes, key, valid, interval: tl.constexpr):
    active = valid & (key >= 0)
    safe_key = tl.maximum(key, 0)
    word = safe_key // 32
    group = word // interval
    positions = group[:, None] * interval + tl.arange(0, interval)[None, :]
    values = tl.load(bitmap + positions, active[:, None] & (positions <= word[:, None]), 0)
    last_mask = tl.full(key.shape, 0xffffffff, tl.uint32) >> (31 - safe_key % 32)
    values = tl.where(positions == word[:, None], values & last_mask[:, None], values)
    prefix = tl.load(prefixes + group, active, 0).to(tl.int32)
    return prefix + tl.sum(_popcount(values), 1)
