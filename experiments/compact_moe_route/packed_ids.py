"""Bit-packed router IDs as a control for the checkpoint route.

IDs are stored at ceil(log2 experts) bits per slot in slot order (strictly
lossless). Lookups unpack them into a UInt8 workspace and then run the
unchanged checkpoint lookups.
"""

import torch
import triton
import triton.language as tl


def id_bits(experts):
    return max(1, (experts - 1).bit_length())


@triton.jit
def _pack(ids, words, size, bits: tl.constexpr, per_word: tl.constexpr, block: tl.constexpr):
    """Each program fills `block` words; a word holds per_word = 32 // bits whole IDs."""
    word = tl.program_id(0) * block + tl.arange(0, block)
    slot = tl.arange(0, 32)
    index = word[:, None] * per_word + slot[None, :]
    valid = (slot[None, :] < per_word) & (index < size)
    value = tl.load(ids + index, valid, 0).to(tl.int32)
    packed = tl.sum(tl.where(valid, value << (slot[None, :] * bits), 0), axis=1)
    tl.store(words + word, packed, word * per_word < size)


@triton.jit
def _unpack(words, out, size, bits: tl.constexpr, per_word: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    word = tl.load(words + index // per_word, valid, 0)
    value = (word >> ((index % per_word) * bits)) & ((1 << bits) - 1)
    tl.store(out + index, value.to(out.dtype.element_ty), valid)


def pack_ids(ids, experts):
    bits = id_bits(experts)
    per_word = 32 // bits
    size = ids.numel()
    words = torch.empty(triton.cdiv(size, per_word), dtype=torch.int32, device=ids.device)
    _pack[(triton.cdiv(words.numel(), 64),)](ids, words, size, bits, per_word, 64)
    return words


def unpack_ids(words, experts, out):
    bits = id_bits(experts)
    _unpack[(triton.cdiv(out.numel(), 1024),)](words, out, out.numel(), bits, 32 // bits, 1024)
    return out
