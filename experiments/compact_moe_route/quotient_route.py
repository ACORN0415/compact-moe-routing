"""Slot-ordered expert/remainder codes with one token anchor per row quotient."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.packed_inverse import _unpack_row


class QuotientRoute(NamedTuple):
    tokens: None
    offsets: torch.Tensor
    words: torch.Tensor
    cutoffs: torch.Tensor
    directory: torch.Tensor | None
    bits: int
    rank_bits: int
    group_tokens: int


@triton.jit
def _quotient_row(words, ends, cutoffs, directory, index, valid, top_k: tl.constexpr,
                  bits: tl.constexpr, rank_bits: tl.constexpr, group_tokens: tl.constexpr,
                  directory_stride: tl.constexpr):
    code = _unpack_row(words, index, valid, bits)
    expert = code >> rank_bits
    token = index // top_k
    if group_tokens:
        ptr = directory + expert * directory_stride + token // group_tokens
        lo = tl.load(ptr, valid, 0).to(tl.int32)
        hi = tl.load(ptr + 1, valid, 0).to(tl.int32)
    else:
        first_row = tl.load(ends + expert - 1, valid & (expert > 0), 0)
        final_row = tl.load(ends + expert, valid, 1) - 1
        lo = first_row >> rank_bits
        hi = final_row >> rank_bits
    # Entry q stores the token of row (q + 1) << rank_bits.
    # Only boundaries strictly inside this expert's rows participate.
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        split = tl.load(cutoffs + mid, lo < hi, 0).to(tl.int32)
        right = (lo < hi) & (token >= split)
        hi = tl.where((lo < hi) & ~right, mid, hi)
        lo = tl.where(right, mid + 1, lo)
    return (lo << rank_bits) | (code & ((1 << rank_bits) - 1))


@triton.jit
def _expand_quotients(words, ends, cutoffs, directory, destination, size: tl.constexpr,
                      top_k: tl.constexpr, bits: tl.constexpr, rank_bits: tl.constexpr,
                      block: tl.constexpr, expert_order: tl.constexpr,
                      group_tokens: tl.constexpr, directory_stride: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = _quotient_row(words, ends, cutoffs, directory, index, valid, top_k,
                        bits, rank_bits, group_tokens, directory_stride)
    if expert_order:
        tl.store(destination + row, index // top_k, valid)
    else:
        tl.store(destination + index, row, valid)


def expand_quotients(route, destination, top_k, *, expert_order):
    block = 128
    size = destination.numel()
    with torch.cuda.device(destination.device):
        _expand_quotients[(triton.cdiv(size, block),)](
            route.words, route.offsets, route.cutoffs, route.directory, destination, size, top_k,
            route.bits, route.rank_bits, block, expert_order, route.group_tokens,
            route.directory.shape[1] if route.directory is not None else 0,
        )
    return destination
