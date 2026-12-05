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
    leaf_width: int = 0
    forecast_row_bits: int = 0
    slot_certificate: bool = False
    relative_forecast: bool = False


@triton.jit
def _quotient_row(words, ends, cutoffs, directory, index, valid, top_k: tl.constexpr,
                  bits: tl.constexpr, rank_bits: tl.constexpr, group_tokens: tl.constexpr,
                  directory_stride: tl.constexpr, leaf_width: tl.constexpr, max_candidates: tl.constexpr,
                  forecast_row_bits: tl.constexpr, slot_certificate: tl.constexpr, relative_forecast: tl.constexpr):
    code = _unpack_row(words, index, valid, bits)
    if slot_certificate:
        slot_exact = (code >> (bits - 1)) == 0
        expert = (code & ((1 << (bits - 1)) - 1)) >> rank_bits
    else:
        expert = code >> rank_bits
    token = index // top_k
    residue_mask: tl.constexpr = (1 << rank_bits) - 1
    if forecast_row_bits:
        group = token // group_tokens
        ptr = directory + expert * directory_stride + group
        if relative_forecast:
            first = tl.load(ends + expert - 1, valid & (expert > 0), 0)
            before = tl.load(ptr, valid, 0).to(tl.int32)
            last_group = group == directory_stride - 1
            next_prefix = tl.load(ptr + 1, valid & ~last_group, 0).to(tl.int32)
            end = tl.load(ends + expert, valid & last_group, 0)
            after = tl.where(last_group, end - first, next_prefix)
            base = first + before
            count = after - before
            certified = slot_exact
        else:
            entry = tl.load(ptr, valid, 0)
            base = (entry & ((1 << forecast_row_bits) - 1)).to(tl.int32)
            count = (((entry & 0x7fffffff) >> forecast_row_bits) + 1).to(tl.int32)
            certified = slot_exact if slot_certificate else (entry & 0x80000000) == 0
        center = base + ((token % group_tokens) * count) // group_tokens
        lower = center - (1 << (rank_bits - 1))
        predicted_row = lower + ((code - lower) & residue_mask)
        lo = base >> rank_bits
        hi = tl.where(certified, lo, (base + count - 1) >> rank_bits)
    elif group_tokens:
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
    if max_candidates > leaf_width:
        active = hi - lo > leaf_width
        while tl.max(active.to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            split = tl.load(cutoffs + mid, active, 0).to(tl.int32)
            right = active & (token >= split)
            hi = tl.where(active & ~right, mid, hi)
            lo = tl.where(right, mid + 1, lo)
            active = hi - lo > leaf_width
    if leaf_width:
        candidate = lo[:, None] + tl.arange(0, leaf_width)[None, :]
        exists = candidate < hi[:, None]
        cutoff = tl.load(cutoffs + candidate, exists, 0).to(tl.int32)
        lo += tl.sum((exists & (token[:, None] >= cutoff)).to(tl.int32), 1)
    row = (lo << rank_bits) | (code & residue_mask)
    if forecast_row_bits:
        row = tl.where(certified, predicted_row, row)
    return row


@triton.jit
def _expand_quotients(words, ends, cutoffs, directory, destination, size: tl.constexpr,
                      top_k: tl.constexpr, bits: tl.constexpr, rank_bits: tl.constexpr,
                      block: tl.constexpr, expert_order: tl.constexpr,
                      group_tokens: tl.constexpr, directory_stride: tl.constexpr, leaf_width: tl.constexpr,
                      forecast_row_bits: tl.constexpr, slot_certificate: tl.constexpr, relative_forecast: tl.constexpr):
    max_candidates: tl.constexpr = tl.cdiv(group_tokens if group_tokens else size // top_k, 1 << rank_bits)
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = _quotient_row(words, ends, cutoffs, directory, index, valid, top_k,
                        bits, rank_bits, group_tokens, directory_stride, leaf_width, max_candidates, forecast_row_bits, slot_certificate, relative_forecast)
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
            route.directory.shape[1] if route.directory is not None else 0, route.leaf_width,
            route.forecast_row_bits, route.slot_certificate, route.relative_forecast,
        )
    return destination
