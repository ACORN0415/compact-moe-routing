"""Inclusive rank over a bitmap of composite routing cutoff keys."""

import triton
import triton.language as tl

from experiments.compact_moe_route.ef_cutoffs import _find_bit, _popcount


@triton.jit
def write_bitmap_point(bitmap, key, valid):
    tl.atomic_or(bitmap + key // 32, 1 << (key % 32), valid, sem="relaxed")


@triton.jit
def bitmap_group_counts(bitmap, counts, words: tl.constexpr, groups: tl.constexpr,
                        interval: tl.constexpr, block: tl.constexpr, scan: tl.constexpr,
                        lanes: tl.constexpr = 0):
    group = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, lanes if lanes else interval)
    word = group[:, None] * interval + lane[None, :]
    values = tl.load(bitmap + word, (word < words) & (lane[None, :] < interval), 0)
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


@triton.jit
def pack_bitmap_prefixes(bitmap, absolute, directory, words: tl.constexpr,
                         groups: tl.constexpr, interval: tl.constexpr,
                         block: tl.constexpr, lanes: tl.constexpr):
    group = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, lanes)
    word = group[:, None] * interval + lane[None, :]
    values = tl.load(bitmap + word, (word < words) & (lane[None, :] < interval), 0)
    count = _popcount(values)
    base_bits: tl.constexpr = 16 if interval == 7 or interval == 9 else 32
    if interval == 6 or interval == 9:
        shift = base_bits + 6 * lane
        packed = tl.where(lane < interval - 1, count.to(tl.uint64) << (shift[None, :] & 63), 0)
    else:
        relative = tl.cumsum(count, 1) - count
        shift = base_bits + 8 * tl.maximum(lane - 1, 0)
        packed = tl.where((lane > 0) & (lane < interval),
                          relative.to(tl.uint64) << (shift[None, :] & 63), 0)
    if absolute is None:
        total = tl.sum(count, 1)
        if interval == 9:
            last = group * interval + 8
            total += _popcount(tl.load(bitmap + last, last < words, 0))
        base = tl.cumsum(total) - total
    else:
        base = tl.load(absolute + group, group < groups, 0)
    entry = tl.sum(packed, 1) | base.to(tl.uint64)
    tl.store(directory + group, entry, group < groups)


@triton.jit
def packed_bitmap_predecessor(bitmap, prefixes, key, valid, interval: tl.constexpr):
    active = valid & (key >= 0)
    safe_key = tl.maximum(key, 0)
    word = safe_key // 32
    lane = word % interval
    entry = tl.load(prefixes + word // interval, active, 0)
    base_bits: tl.constexpr = 16 if interval == 7 or interval == 9 else 32
    base = (entry & ((1 << base_bits) - 1)).to(tl.int32)
    if interval == 6 or interval == 9:
        # Keep only words before the query. Split alternating six-bit
        # counts into twelve-bit lanes so their sum cannot carry.
        one = tl.full(key.shape, 1, tl.uint64)
        before = (entry >> base_bits) & ((one << (6 * lane)) - 1)
        even_lanes: tl.constexpr = 0x03F03F03F03F
        pairs = (before & even_lanes) + ((before >> 6) & even_lanes)
        relative = (((pairs * 0x001001001001) >> 36) & 4095).to(tl.int32)
    else:
        shift = base_bits + 8 * tl.maximum(lane - 1, 0)
        relative = tl.where(lane > 0, (entry >> shift) & 255, 0).to(tl.int32)
    value = tl.load(bitmap + word, active, 0)
    last_mask = tl.full(key.shape, 0xffffffff, tl.uint32) >> (31 - safe_key % 32)
    return base + relative + _popcount(value & last_mask)


@triton.jit
def sparse_group_counts(bitmap, counts, words: tl.constexpr, groups: tl.constexpr,
                        block: tl.constexpr, scan: tl.constexpr, local_bitmap_bytes: tl.constexpr = 0,
                        group_words: tl.constexpr = 4):
    group = tl.program_id(0) * block + tl.arange(0, block)
    word = group[:, None] * group_words + tl.arange(0, group_words)[None, :]
    values = tl.load(bitmap + word, word < words, 0)
    population = tl.sum(_popcount(values), 1)
    if local_bitmap_bytes:
        occupied = tl.minimum(population, local_bitmap_bytes)
    else:
        occupied = tl.sum((values != 0).to(tl.int32), 1)
    # Neither cumulative field can overflow its 16 bits when the route
    # has at most 65,535 cutoffs.
    count = population.to(tl.uint32) | (occupied.to(tl.uint32) << 16)
    if scan:
        count = tl.cumsum(count, 0)
    tl.store(counts + group, count, group < groups)


@triton.jit
def compact_bitmap_words(bitmap, prefixes, payload, directory, words: tl.constexpr,
                         groups: tl.constexpr, block: tl.constexpr,
                         capacity: tl.constexpr = 0, bins: tl.constexpr = 0):
    group = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, 4)
    word = group[:, None] * 4 + lane[None, :]
    values = tl.load(bitmap + word, word < words, 0)
    counts = _popcount(values)
    base = tl.load(prefixes + group - 1, (group > 0) & (group < groups), 0)
    use_sparse = True
    if bins:
        use_sparse = (tl.load(prefixes + groups - 1) >> 16) <= capacity
    if use_sparse:
        occupied = (values != 0).to(tl.int32)
        index = (base[:, None] >> 16).to(tl.int32) + tl.cumsum(occupied, 1) - occupied
        tl.store(payload + index, values, occupied != 0)
        relative = tl.cumsum(counts, 1) - counts
        occupancy = occupied.to(tl.uint64) << (32 + lane[None, :])
        rank_fields = relative.to(tl.uint64) << (36 + 8 * tl.maximum(lane[None, :] - 1, 0))
        entry = base.to(tl.uint64) | tl.sum(occupancy | rank_fields, 1)
        tl.store(directory + group, entry, group < groups)
    elif bins:
        # The fallback reuses the same allocation as a globally ordered
        # array of 16-bit token bins. Two lanes can share an output word.
        if tl.program_id(0) == 0:
            tl.store(directory, tl.full((), 1 << 63, tl.uint64))
        ordinal = ((base[:, None] & 65535) + tl.cumsum(counts, 1) - counts).to(tl.int32)
        max_count = tl.max(tl.max(counts, 1), 0)
        for step in range(max_count):
            active = values != 0
            bit = _find_bit(values, 1)
            token_bin = ((word * 32 + bit) % bins).to(tl.uint32)
            index = ordinal + step
            tl.atomic_or(payload + index // 2, token_bin << ((index % 2) * 16), active, sem="relaxed")
            values &= values - 1


@triton.jit
def sparse_bitmap_predecessor(payload, directory, key, valid):
    active = valid & (key >= 0)
    safe_key = tl.maximum(key, 0)
    word = safe_key // 32
    lane = word % 4
    entry = tl.load(directory + word // 4, active, 0)
    base = (entry & 65535).to(tl.int32)
    start = ((entry >> 16) & 65535).to(tl.int32)
    occupancy = ((entry >> 32) & 15).to(tl.uint32)
    relative = tl.where(lane > 0, (entry >> (36 + 8 * tl.maximum(lane - 1, 0))) & 255, 0).to(tl.int32)
    before = _popcount(occupancy & ((1 << lane) - 1))
    exists = ((occupancy >> lane) & 1) != 0
    value = tl.load(payload + start + before, active & exists, 0)
    last_mask = tl.full(key.shape, 0xffffffff, tl.uint32) >> (31 - safe_key % 32)
    return base + relative + _popcount(value & last_mask)


@triton.jit
def pack_local_cutoffs(bitmap, prefixes, payload, directory, pair_directory, words: tl.constexpr,
                       groups: tl.constexpr, block: tl.constexpr, compact: tl.constexpr, group_words: tl.constexpr,
                       interleaved: tl.constexpr = False):
    group = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, group_words)
    word = group[:, None] * group_words + lane[None, :]
    values = tl.load(bitmap + word, word < words, 0)
    count = _popcount(values)
    population = tl.sum(count, 1)
    base = tl.load(prefixes + group - 1, (group > 0) & (group < groups), 0).to(tl.uint32)
    start = (base >> 16).to(tl.int32)
    bitmap_bytes: tl.constexpr = 5 * group_words - 1 if compact else 16
    bitmap_group = population >= bitmap_bytes
    valid = group < groups
    relative = tl.cumsum(count, 1) - count
    length = tl.minimum(population, bitmap_bytes)
    if compact:
        entry = (base & 8191) | (start.to(tl.uint32) << 13) | (length.to(tl.uint32) << 26)
        tl.store(payload + start[:, None] + 4 * group_words + lane[None, :] - 1, relative.to(tl.uint8),
                 (valid & bitmap_group)[:, None] & (lane[None, :] > 0))
    else:
        shift = 37 + 7 * tl.maximum(lane - 1, 0)
        fields = tl.sum(relative.to(tl.uint64) << shift[None, :], 1)
        entry = base.to(tl.uint64) | (length.to(tl.uint64) << 32)
        entry |= tl.where(bitmap_group, fields, 0)
    if pair_directory is None and not interleaved:
        tl.store(directory + group, entry, valid)
    else:
        odd = group % 2 != 0
        pair_base = tl.load(prefixes + group - 2, valid & odd & (group >= 2), 0).to(tl.uint32)
        first_count = (base & 8191) - (pair_base & 8191)
        second = first_count | (length.to(tl.uint32) << 8)
        if interleaved:
            # Words 0 and 2 hold two headers. The two halves of word 1
            # hold their side entries, so an incomplete block needs only
            # its leading one, two, or three words.
            header = (group // 4) * 3 + (group % 4 // 2) * 2
            side = (group // 4) * 6 + 2 + group % 4 // 2
            tl.store(directory + header, entry, valid & ~odd)
            sides = directory.to(tl.pointer_type(tl.uint16))
            tl.store(sides + side, second.to(tl.uint16), valid & odd)
        else:
            tl.store(directory + group // 2, entry, valid & ~odd)
            tl.store(pair_directory + group // 2, second.to(tl.uint16), valid & odd)

    # A bitmap group stores all of its words, even in a final partial group.
    byte = tl.arange(0, 4)
    octets = (values[:, :, None] >> (8 * byte[None, None, :])).to(tl.uint8)
    address = start[:, None, None] + lane[None, :, None] * 4 + byte[None, None, :]
    tl.store(payload + address, octets, (valid & bitmap_group)[:, None, None])

    values = tl.where(bitmap_group[:, None], 0, values)
    ordinal = start[:, None] + tl.cumsum(count, 1) - count
    remaining = tl.where(bitmap_group[:, None], 0, count)
    for step in range(tl.max(tl.max(remaining, 1), 0)):
        active = values != 0
        bit = _find_bit(values, 1)
        local_key = (32 * lane[None, :] + bit).to(tl.uint8)
        tl.store(payload + ordinal + step, local_key, active)
        values &= values - 1


@triton.jit
def _load_local_word(payload, byte_offset, length, active):
    words = payload.to(tl.pointer_type(tl.uint32))
    offset = byte_offset // 4
    residue = byte_offset % 4
    low = tl.load(words + offset, active, 0)
    high = tl.load(words + offset + 1, active & (residue + length > 4), 0)
    return tl.inline_asm_elementwise(
        "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (low, high, residue * 8),
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def local_cutoff_predecessor(payload, directory, pair_directory, key, valid,
                             compact: tl.constexpr, group_words: tl.constexpr, interleaved: tl.constexpr = False):
    active = valid & (key >= 0)
    safe_key = tl.maximum(key, 0)
    local_key = safe_key % (32 * group_words)
    group = safe_key // (32 * group_words)
    if interleaved:
        header = (group // 4) * 3 + (group % 4 // 2) * 2
        entry = tl.load(directory + header, active, 0)
    elif pair_directory is None:
        entry = tl.load(directory + group, active, 0)
    else:
        entry = tl.load(directory + group // 2, active, 0)
    word = local_key // 32
    lane = local_key % 32
    if compact:
        base = (entry & 8191).to(tl.int32)
        start = ((entry >> 13) & 8191).to(tl.int32)
        length = (entry >> 26).to(tl.int32)
        if pair_directory is not None or interleaved:
            odd = group % 2 != 0
            if interleaved:
                side = (group // 4) * 6 + 2 + group % 4 // 2
                sides = directory.to(tl.pointer_type(tl.uint16))
                second = tl.load(sides + side, active & odd, 0).to(tl.int32)
            else:
                second = tl.load(pair_directory + group // 2, active & odd, 0).to(tl.int32)
            base += second & 255
            start += tl.where(odd, length, 0)
            length = tl.where(odd, second >> 8, length)
        bitmap_group = length == 5 * group_words - 1
        before_word = tl.load(payload + start + 4 * group_words + word - 1, active & bitmap_group & (word > 0), 0)
    else:
        base = (entry & 65535).to(tl.int32)
        start = ((entry >> 16) & 65535).to(tl.int32)
        length = ((entry >> 32) & 31).to(tl.int32)
        bitmap_group = length == 16
        shift = 37 + 7 * tl.maximum(word - 1, 0)
        before_word = tl.where(word > 0, (entry >> shift) & 127, 0).to(tl.int32)
    bitmap = _load_local_word(payload, start + word * 4, 4, active & bitmap_group)
    last_mask = tl.full(key.shape, 0xffffffff, tl.uint32) >> (31 - lane)
    rank = tl.where(bitmap_group, before_word + _popcount(bitmap & last_mask), 0)

    # A high bit in each byte prevents a borrow from crossing valid keys.
    target = (local_key & 127).to(tl.uint32) * 0x01010101 | 0x80808080
    left = tl.where(active & ~bitmap_group, length, 0)
    if group_words == 8:
        # Finish with one packed compare after excluding the long prefix
        # and suffix of a sorted byte list.
        lo = tl.full(key.shape, 0, tl.int32)
        hi = left
        narrow = hi - lo > 4
        while tl.max(narrow.to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            pivot = tl.load(payload + start + mid, narrow, 0).to(tl.int32)
            right = narrow & (pivot <= local_key)
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(narrow & ~right, mid, hi)
            narrow = hi - lo > 4
        rank += lo
        start += lo
        left = hi - lo
    while tl.max(left, 0) > 0:
        count = tl.minimum(left, 4)
        values = _load_local_word(payload, start, count, left > 0)
        keep = tl.full(key.shape, 0xffffffff, tl.uint32) >> ((32 - count * 8) & 31)
        if group_words == 8:
            high = values & 0x80808080
            target_high = tl.where(local_key >= 128, 0x80808080, 0).to(tl.uint32)
            low_match = (target - (values & 0x7f7f7f7f)) & 0x80808080
            matches = (low_match & ~(high ^ target_high)) | (target_high & ~high)
        else:
            matches = (target - values) & 0x80808080
        rank += _popcount(matches & tl.where(count > 0, keep, 0))
        start += 4
        left = tl.maximum(left - 4, 0)
    return base + rank
