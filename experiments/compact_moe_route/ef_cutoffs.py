"""GPU predecessor search for Elias–Fano-coded composite routing cutoffs."""

import triton
import triton.language as tl

from experiments.compact_moe_route.packed_inverse import _unpack_row


@triton.jit
def _popcount(bits):
    return tl.inline_asm_elementwise("popc.b32 $0, $1;", "=r,r", (bits,),
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _find_bit(bits, ordinal):
    return tl.inline_asm_elementwise("fns.b32 $0, $1, 0, $2;", "=r,r,r", (bits, ordinal),
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def write_point(lows, highs, index, key, valid, low_bits: tl.constexpr):
    upper = key >> low_bits
    high_bit = upper + index
    tl.atomic_or(highs + high_bit // 32, 1 << (high_bit % 32), valid, sem="relaxed")
    if low_bits:
        low = (key & ((1 << low_bits) - 1)).to(tl.uint32)
        position = index * low_bits
        offset = position % 32
        address = lows + position // 32
        tl.atomic_or(address, low << (offset & 31), valid, sem="relaxed")
        tl.atomic_or(address + 1, low >> ((32 - offset) & 31),
                     valid & (offset + low_bits > 32), sem="relaxed")


@triton.jit
def write_zero_samples(highs, samples, words: tl.constexpr, sample_count: tl.constexpr,
                       block: tl.constexpr, interval: tl.constexpr, count_samples: tl.constexpr = False):
    index = tl.arange(0, block)
    zeros = ~tl.load(highs + index, index < words, 0)
    count = _popcount(zeros)
    before = tl.cumsum(count) - count
    first = tl.cdiv(before + 1, interval)
    for step in tl.static_range(32 // interval):
        sample = first + step
        ordinal = sample * interval - before
        position = 32 * index + _find_bit(zeros, ordinal)
        active = (index < words) & (ordinal <= count) & (sample < sample_count)
        offset = position + 1
        if count_samples:
            offset -= sample * interval
        tl.store(samples + sample, offset, active)
    tl.store(samples, 0)


@triton.jit
def pack_sample_groups(counts, samples, sample_count: tl.constexpr, block: tl.constexpr):
    groups: tl.constexpr = tl.cdiv(sample_count, 8)
    patches_start: tl.constexpr = groups + tl.cdiv(6 * groups, 4)
    group = tl.arange(0, block)
    lane = tl.arange(0, 8)
    index = group[:, None] * 8 + lane[None, :]
    base = tl.load(counts + 8 * group, group < groups, 0).to(tl.int32)
    value = tl.load(counts + index, index < sample_count, 0).to(tl.int32)
    delta = tl.where(index < sample_count, value - base[:, None], 0).to(tl.uint32)
    wide = tl.max(delta, 1) > 255
    patch_index = tl.cumsum(wide.to(tl.int32))
    # The header holds the base, one-based patch index and second sample's low byte.
    second = tl.sum(tl.where(lane[None, :] == 1, delta & 255, 0), 1)
    header = base.to(tl.uint32) | (tl.where(wide, patch_index, 0).to(tl.uint32) << 16) | (second << 24)
    tl.store(samples + group, header, group < groups)
    bytes_ptr = samples.to(tl.pointer_type(tl.uint8))
    byte = 4 * groups + 6 * group[:, None] + lane[None, :] - 2
    tl.store(bytes_ptr + byte, delta, (index < sample_count) & (lane[None, :] >= 2))
    packed = tl.sum((delta >> 8) << (4 * lane[None, :]), 1)
    tl.store(samples + patches_start + patch_index - 1, packed, wide)


@triton.jit
def _sample_offset(samples, index, active, interval: tl.constexpr, count_samples: tl.constexpr,
                   grouped_count: tl.constexpr):
    if grouped_count:
        groups: tl.constexpr = tl.cdiv(grouped_count, 8)
        patches_start: tl.constexpr = groups + tl.cdiv(6 * groups, 4)
        frame = index // 8
        lane = index % 8
        header = tl.load(samples + frame, active, 0)
        patch = ((header >> 16) & 255).to(tl.int32)
        bytes_ptr = samples.to(tl.pointer_type(tl.uint8))
        byte = tl.load(bytes_ptr + 4 * groups + 6 * frame + lane - 2, active & (lane >= 2), 0)
        low = tl.where(lane == 1, header >> 24, byte.to(tl.uint32))
        high = tl.load(samples + patches_start + patch - 1, active & (lane != 0) & (patch > 0), 0)
        delta = low + (((high >> (4 * lane)) & 15) << 8)
        offset = ((header & 65535) + delta).to(tl.int32)
    else:
        offset = tl.load(samples + index, active, 0).to(tl.int32)
    if count_samples:
        offset += tl.where(active, index * interval, 0)
    return offset


@triton.jit
def _bucket_bounds(highs, samples, bucket, active, high_words: tl.constexpr, interval: tl.constexpr,
                   count_samples: tl.constexpr, grouped_count: tl.constexpr):
    cursor = _sample_offset(samples, bucket // interval, active, interval, count_samples, grouped_count)
    previous = cursor - 1
    word = cursor // 32
    leading_mask = tl.full(word.shape, 0xffffffff, tl.uint32) << (cursor % 32)
    zeros = (~tl.load(highs + word, active, 0)) & leading_mask
    available = _popcount(zeros)
    needed = (bucket % interval) + 1

    advance = active & (needed > available)
    while tl.max(advance.to(tl.int32), 0) > 0:
        last_bit = 31 - tl.inline_asm_elementwise("clz.b32 $0, $1;", "=r,r", (zeros,),
                                                   dtype=tl.int32, is_pure=True, pack=1)
        previous = tl.where(advance & (available > 0), 32 * word + last_bit, previous)
        needed -= tl.where(advance, available, 0)
        word += advance.to(tl.int32)
        next_zeros = ~tl.load(highs + word, advance & (word < high_words), 0)
        zeros = tl.where(advance, next_zeros, zeros)
        available = _popcount(zeros)
        advance = active & (needed > available)

    delimiter = 32 * word + _find_bit(zeros, needed)
    preceding = tl.where(needed > 1, 32 * word + _find_bit(zeros, needed - 1), previous)
    start = tl.where(active, preceding - bucket + 1, 0)
    end = tl.where(active, delimiter - bucket, 0)
    return start, end


@triton.jit
def _scan_order(bits, reverse):
    reversed_bits = tl.inline_asm_elementwise(
        "brev.b32 $0, $1;", "=r,r", (bits,), dtype=tl.uint32, is_pure=True, pack=1,
    )
    return tl.where(reverse, reversed_bits, bits)


@triton.jit
def _bidirectional_bounds(highs, samples, bucket, active, high_words: tl.constexpr,
                          interval: tl.constexpr, sample_count: tl.constexpr, count_samples: tl.constexpr,
                          grouped_count: tl.constexpr):
    group = bucket // interval
    within = bucket % interval
    reverse = (group + 1 < sample_count) & (within >= interval // 2)
    anchor = _sample_offset(samples, group + reverse.to(tl.int32), active, interval, count_samples, grouped_count)
    # A forward sample is stored one past its zero. A reverse scan
    # includes that zero and finds the preceding delimiter last.
    cursor = tl.maximum(anchor - reverse.to(tl.int32), 0)
    word = cursor // 32
    previous = anchor - 1
    offset = tl.where(reverse, 31 - cursor % 32, cursor % 32)
    mask = tl.full(word.shape, 0xffffffff, tl.uint32) << offset
    zeros = _scan_order(~tl.load(highs + word, active, 0), reverse) & mask
    needed = tl.where(reverse, interval - within + 1, within + 1)
    available = _popcount(zeros)
    advance = active & (needed > available)
    while tl.max(advance.to(tl.int32), 0) > 0:
        last_bit = 31 - tl.inline_asm_elementwise(
            "clz.b32 $0, $1;", "=r,r", (zeros,), dtype=tl.int32, is_pure=True, pack=1,
        )
        last_bit = tl.where(reverse, 31 - last_bit, last_bit)
        previous = tl.where(advance & (available > 0), 32 * word + last_bit, previous)
        needed -= tl.where(advance, available, 0)
        word += tl.where(advance, tl.where(reverse, -1, 1), 0)
        following = ~tl.load(highs + word, advance & (word >= 0) & (word < high_words), 0)
        zeros = tl.where(advance, _scan_order(following, reverse), zeros)
        available = _popcount(zeros)
        advance = active & (needed > available)

    last = _find_bit(zeros, needed)
    prior = _find_bit(zeros, needed - 1)
    last = 32 * word + tl.where(reverse, 31 - last, last)
    prior = 32 * word + tl.where(reverse, 31 - prior, prior)
    prior = tl.where(needed > 1, prior, previous)
    preceding = tl.where(reverse, last, prior)
    delimiter = tl.where(reverse, prior, last)
    return tl.where(active, preceding - bucket + 1, 0), tl.where(active, delimiter - bucket, 0)


@triton.jit
def _packed_head_rank(lows, start, count, target, low_bits: tl.constexpr):
    head_count = tl.minimum(count, 4)
    position = start * low_bits
    word = position // 32
    shift = position % 32
    lo = tl.load(lows + word, head_count > 0, 0)
    hi = tl.load(lows + word + 1, shift + head_count * low_bits > 32, 0)
    packed = tl.inline_asm_elementwise(
        "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (lo, hi, shift),
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    repeats: tl.constexpr = 1 + (1 << low_bits) + (1 << (2 * low_bits)) + (1 << (3 * low_bits))
    high: tl.constexpr = repeats << (low_bits - 1)
    lower: tl.constexpr = repeats * ((1 << (low_bits - 1)) - 1)
    candidates = target.to(tl.uint32) * repeats
    # The high bit prevents subtraction in one field from borrowing into another.
    low_ge = ((candidates | high) - (packed & lower)) & high
    different = (candidates ^ packed) & high
    matches = (candidates & different) | (low_ge & ~different)
    mask = tl.full(count.shape, 0xffffffff, tl.uint32) >> (32 - tl.maximum(head_count, 1) * low_bits)
    return tl.where(head_count > 0, _popcount(matches & mask), 0)


@triton.jit
def cutoff_predecessor(lows, highs, samples, key, valid, low_bits: tl.constexpr, high_words: tl.constexpr, interval: tl.constexpr,
                       sample_count: tl.constexpr = 0, packed_heads: tl.constexpr = 0, count_samples: tl.constexpr = False,
                       grouped_count: tl.constexpr = 0):
    active = valid & (key >= 0)
    safe_key = tl.maximum(key, 0)
    bucket = safe_key >> low_bits
    if sample_count:
        start, end = _bidirectional_bounds(highs, samples, bucket, active, high_words, interval, sample_count,
                                           count_samples, grouped_count)
    else:
        start, end = _bucket_bounds(highs, samples, bucket, active, high_words, interval, count_samples, grouped_count)
    if low_bits and low_bits <= 2:
        # Each low value can appear at most once in a bucket. Read its
        # entire packed span (at most eight bits) before comparing the lows.
        position = start * low_bits
        word = position // 32
        shift = position % 32
        count = end - start
        lower = tl.load(lows + word, count > 0, 0)
        upper = tl.load(lows + word + 1, shift + count * low_bits > 32, 0)
        packed = tl.inline_asm_elementwise(
            "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (lower, upper, shift),
            dtype=tl.uint32, is_pure=True, pack=1,
        )
        lane = tl.arange(0, 1 << low_bits)
        values = (packed[:, None] >> (lane[None, :] * low_bits)) & ((1 << low_bits) - 1)
        target = safe_key & ((1 << low_bits) - 1)
        result = start + tl.sum((lane[None, :] < count[:, None]) & (values <= target[:, None]), 1)
    elif low_bits:
        target = safe_key & ((1 << low_bits) - 1)
        if packed_heads and low_bits <= 8:
            count = end - start
            rank = _packed_head_rank(lows, start, count, target, low_bits)
            if packed_heads == 2:
                rank += _packed_head_rank(lows, start + 4, tl.maximum(count - 4, 0), target, low_bits)
            start += rank
            end = tl.where(rank == 4 * packed_heads, end, start)
        open_range = start < end
        while tl.max(open_range.to(tl.int32), 0) > 0:
            mid = (start + end) // 2
            value = _unpack_row(lows, mid, open_range, low_bits)
            right = open_range & (value <= target)
            end = tl.where(open_range & ~right, mid, end)
            start = tl.where(right, mid + 1, start)
            open_range = start < end
        result = start
    else:
        result = end
    return result
