"""Decode window-local expert alphabets with one or two packed classes."""

import triton
import triton.language as tl

from experiments.compact_moe_route.packed_inverse import _unpack_row


@triton.jit
def alphabet_assignment(words, directory, index, valid, rank_bits: tl.constexpr, window: tl.constexpr):
    header = directory + 4 * (index // window)
    local = index % window
    payload = tl.load(header, valid, 0).to(tl.int32)
    bitmap = tl.load(header + 1, valid, 0).to(tl.int32)
    dictionary = tl.load(header + 2, valid, 0).to(tl.int32)
    meta = tl.load(header + 3, valid, 0)
    short_width = (meta & 15).to(tl.int32)
    long_width = ((meta >> 4) & 15).to(tl.int32)
    short_count = ((meta >> 8) & 65535).to(tl.int32)
    mode = (meta >> 24).to(tl.int32)
    split = valid & (mode == 2)
    word = local // 64
    lane = local % 64
    left = tl.load(directory + bitmap + 2 * word, split, 0).to(tl.uint64)
    right = tl.load(directory + bitmap + 2 * word + 1, split, 0).to(tl.uint64)
    mask = left | (right << 32)
    before = tl.load(directory + bitmap + window // 32 + word // 2, split, 0)
    prefix = ((before >> (16 * (word % 2))) & 65535).to(tl.int32)
    prefix += tl.inline_asm_elementwise(
        "popc.b64 $0, $1;", "=r,l", (mask & ((tl.full(index.shape, 1, tl.uint64) << lane) - 1),),
        dtype=tl.int32, is_pure=True, pack=1,
    )
    second = ((mask >> lane) & 1) != 0
    width = rank_bits + tl.where(second, long_width, short_width)
    ordinal = tl.where(second, prefix, local - prefix)
    offset = tl.where(second, tl.cdiv(short_count * (short_width + rank_bits), 32), 0)
    position = ordinal * width
    address = words + payload + offset + position // 32
    shift = position % 32
    lower = tl.load(address, valid, 0)
    upper = tl.load(address + 1, valid & (shift + width > 32), 0)
    value = tl.inline_asm_elementwise(
        "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (lower, upper, shift),
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    expert_code = ((value & ((1 << width) - 1)) >> rank_bits).to(tl.int32)
    dictionary_index = expert_code + tl.where(second, 1 << short_width, 0)
    labels = directory.to(tl.pointer_type(tl.uint8))
    decoded = tl.load(labels + dictionary + dictionary_index, valid & (mode != 0), 0)
    expert = tl.where(mode != 0, decoded.to(tl.int32), expert_code)
    return expert, (value & ((1 << rank_bits) - 1)).to(tl.int32)


@triton.jit
def bounded_alphabet_assignment(arena, index, valid, bits: tl.constexpr, rank_bits: tl.constexpr, window: tl.constexpr):
    directory_start = tl.load(arena).to(tl.int32)
    if directory_start != 0:
        expert, residue = alphabet_assignment(arena + 1, arena + directory_start, index, valid, rank_bits, window)
    else:
        code = _unpack_row(arena + 1, index, valid, bits)
        expert, residue = code >> rank_bits, code & ((1 << rank_bits) - 1)
    return expert, residue


@triton.jit
def _popcount64(mask):
    return tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", (mask,),
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def tree_alphabet_assignment(words, index, valid, bits: tl.constexpr, rank_bits: tl.constexpr,
                             window: tl.constexpr, words_per_sample: tl.constexpr, compact: tl.constexpr,
                             centered: tl.constexpr, implicit_offsets: tl.constexpr):
    if implicit_offsets:
        descriptor = tl.load(words + index // window, valid, 0)
        active_labels = (descriptor >> 23).to(tl.int32)
        start = (descriptor & 0x7fffff).to(tl.int32)
        dictionary = 4 * start
        indexed = valid & (active_labels != 0)
        node = start + tl.cdiv(active_labels, 4)
    else:
        header = words + (2 if compact else 4) * (index // window)
        dictionary = tl.load(header + 1, valid, 0).to(tl.int32)
        indexed = valid & (dictionary != 0)
        node = tl.load(header, valid, 0).to(tl.int32)
    local = index % window
    for _ in tl.static_range(2):
        descriptor = tl.load(words + node, indexed, 0)
        if compact:
            branch = indexed & ((descriptor >> 31) != 0)
            count = (descriptor & (0x7fff if implicit_offsets else 0x7fffffff)).to(tl.int32)
        else:
            branch = indexed & (descriptor != 0)
            count = tl.load(words + node + 3, branch, 0).to(tl.int32)
        blocks = tl.cdiv(count, 64)
        if implicit_offsets:
            left = node + 1 + 2 * blocks + tl.cdiv(count, 512)
            right = node + ((descriptor >> 15) & 0xffff).to(tl.int32)
            bitmap = words + node + 1
        else:
            left = tl.load(words + node + 1, branch, 0).to(tl.int32)
            right = tl.load(words + node + 2, branch, 0).to(tl.int32)
            bitmap = words + node + (3 if compact else 4)
        word = local // 64
        lane = local % 64
        lo = tl.load(bitmap + 2 * word, branch, 0).to(tl.uint64)
        hi = tl.load(bitmap + 2 * word + 1, branch, 0).to(tl.uint64)
        mask = lo | (hi << 32)
        sample = word // words_per_sample
        prior = tl.load(bitmap + 2 * blocks + sample // 2, branch, 0)
        prefix = ((prior >> (16 * (sample % 2))) & 65535).to(tl.int32)
        before_lane = (tl.full(index.shape, 1, tl.uint64) << lane) - 1
        if centered:
            position = word % 4
            backwards = position < 2
            adjacent = word ^ 1
            active = branch & ((position == 0) | (position == 3)) & (adjacent < blocks)
            lower = tl.load(bitmap + 2 * adjacent, active, 0).to(tl.uint64)
            upper = tl.load(bitmap + 2 * adjacent + 1, active, 0).to(tl.uint64)
            partial = tl.where(backwards, ~before_lane, before_lane)
            distance = _popcount64(mask & partial) + _popcount64(lower | (upper << 32))
            prefix += tl.where(backwards, -distance, distance)
        else:
            for i in tl.static_range(words_per_sample - 1):
                previous = sample * words_per_sample + i
                active = branch & (previous < word)
                lower = tl.load(bitmap + 2 * previous, active, 0).to(tl.uint64)
                upper = tl.load(bitmap + 2 * previous + 1, active, 0).to(tl.uint64)
                prefix += _popcount64(lower | (upper << 32))
            prefix += _popcount64(mask & before_lane)
        second = ((mask >> lane) & 1) != 0
        local = tl.where(branch, tl.where(second, prefix, local - prefix), local)
        node = tl.where(branch, tl.where(second, right, left), node)
    if compact:
        raw_width = bits - rank_bits
        leaf = tl.load(words + node, indexed, 0)
        leaf_width, label_base = (leaf & 255).to(tl.int32), (leaf >> 8).to(tl.int32)
    else:
        raw_width = tl.load(header + 2, valid & ~indexed, 0).to(tl.int32)
        leaf_width = tl.load(words + node + 1, indexed, 0).to(tl.int32)
        label_base = tl.load(words + node + 2, indexed, 0).to(tl.int32)
    width = tl.where(indexed, leaf_width, raw_width) + rank_bits
    position = width * local
    shift = position % 32
    address = words + node + tl.where(indexed, 1 if compact else 4, 0) + position // 32
    lower = tl.load(address, valid, 0)
    upper = tl.load(address + 1, valid & (shift + width > 32), 0)
    value = tl.inline_asm_elementwise(
        "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (lower, upper, shift),
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    expert_code = ((value & ((1 << width) - 1)) >> rank_bits).to(tl.int32)
    labels = words.to(tl.pointer_type(tl.uint8))
    decoded = tl.load(labels + dictionary + label_base + expert_code, indexed, 0)
    return tl.where(indexed, decoded.to(tl.int32), expert_code), (value & ((1 << rank_bits) - 1)).to(tl.int32)


@triton.jit
def bounded_tree_assignment(arena, ids, index, valid, bits: tl.constexpr, rank_bits: tl.constexpr,
                             window: tl.constexpr, implicit_offsets: tl.constexpr, uses_router_ids: tl.constexpr):
    if tl.load(arena) != 0:
        expert, residue = tree_alphabet_assignment(arena + 1, index, valid, bits, rank_bits, window, 4, True, True,
                                                   implicit_offsets)
    else:
        if uses_router_ids:
            expert = tl.load(ids + index, valid, 0).to(tl.int32)
            residue = _unpack_row(arena + 1, index, valid, rank_bits).to(tl.int32)
        else:
            code = _unpack_row(arena + 1, index, valid, bits)
            expert = (code >> rank_bits).to(tl.int32)
            residue = (code & ((1 << rank_bits) - 1)).to(tl.int32)
    return expert, residue
