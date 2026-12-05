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
