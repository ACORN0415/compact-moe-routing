"""Slot-ordered expert/remainder codes with one token anchor per row quotient."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.alphabet_cutoffs import (
    alphabet_assignment, bounded_alphabet_assignment, bounded_tree_assignment, tree_alphabet_assignment,
)
from experiments.compact_moe_route.cutoff_bitmap import (
    bitmap_predecessor, local_cutoff_predecessor, packed_bitmap_predecessor, sparse_bitmap_predecessor,
)
from experiments.compact_moe_route.ef_cutoffs import cutoff_predecessor
from experiments.compact_moe_route.frame_cutoffs import frame_predecessor
from experiments.compact_moe_route.group_run_cutoffs import group_predecessor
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
    cutoff_bits: int = 0
    cutoff_highs: torch.Tensor | None = None
    cutoff_samples: torch.Tensor | None = None
    cutoff_bins: int = 0
    cutoff_interval: int = 32

    @property
    def uses_router_ids(self):
        return bool(abs(self.cutoff_interval) & (1 << 23))


def quotient_router_ids(route, ids, device, tokens, top_k):
    if not route.uses_router_ids:
        return None
    if (ids is None or ids.device != device or not ids.is_contiguous() or ids.shape != (tokens, top_k)
            or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("this quotient route requires its original contiguous token-by-top-k router IDs")
    return ids


@triton.jit
def _load_cutoff(cutoffs, position, active, cutoff_bits: tl.constexpr):
    if cutoff_bits == 0 or cutoff_bits == 8 or cutoff_bits == 16:
        value = tl.load(cutoffs + position, active, 0).to(tl.int32)
    else:
        value = _unpack_row(cutoffs, position, active, cutoff_bits)
    return value


@triton.jit
def _binary_quotient_row(words, ends, cutoffs, directory, index, valid, top_k: tl.constexpr,
                  bits: tl.constexpr, rank_bits: tl.constexpr, group_tokens: tl.constexpr,
                  directory_stride: tl.constexpr, leaf_width: tl.constexpr, max_candidates: tl.constexpr,
                  forecast_row_bits: tl.constexpr, slot_certificate: tl.constexpr, relative_forecast: tl.constexpr,
                  cutoff_bits: tl.constexpr):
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
    if cutoff_bits:
        # Within a token group of size Q, a query at or after the cutoff has
        # token residue >= its row residue. If it precedes the cutoff, the
        # remaining tokens must fit Q minus the row residue before that cutoff.
        key = (token >> rank_bits) - ((token & residue_mask) < (code & residue_mask)).to(tl.int32)
    else:
        key = token
    # The slice holds boundaries strictly inside this expert's rows.
    if max_candidates > leaf_width:
        active = hi - lo > leaf_width
        while tl.max(active.to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            split = _load_cutoff(cutoffs, mid, active, cutoff_bits)
            right = active & (key >= split)
            hi = tl.where(active & ~right, mid, hi)
            lo = tl.where(right, mid + 1, lo)
            active = hi - lo > leaf_width
    if leaf_width:
        candidate = lo[:, None] + tl.arange(0, leaf_width)[None, :]
        exists = candidate < hi[:, None]
        cutoff = _load_cutoff(cutoffs, candidate, exists, cutoff_bits)
        lo += tl.sum((exists & (key[:, None] >= cutoff)).to(tl.int32), 1)
    row = (lo << rank_bits) | (code & residue_mask)
    if forecast_row_bits:
        row = tl.where(certified, predicted_row, row)
    return row


@triton.jit
def _quotient_row(words, ids, ends, cutoffs, directory, highs, samples, index, valid, top_k: tl.constexpr,
                  bits: tl.constexpr, rank_bits: tl.constexpr, group_tokens: tl.constexpr,
                  directory_stride: tl.constexpr, leaf_width: tl.constexpr, max_candidates: tl.constexpr,
                  forecast_row_bits: tl.constexpr, slot_certificate: tl.constexpr, relative_forecast: tl.constexpr,
                  cutoff_bits: tl.constexpr, cutoff_bins: tl.constexpr, cutoff_high_words: tl.constexpr,
                  cutoff_interval: tl.constexpr):
    if highs is None:
        row = _binary_quotient_row(words, ends, cutoffs, directory, index, valid, top_k, bits, rank_bits,
                                   group_tokens, directory_stride, leaf_width, max_candidates, forecast_row_bits,
                                   slot_certificate, relative_forecast, cutoff_bits)
    else:
        interval: tl.constexpr = -cutoff_interval if cutoff_interval < 0 else cutoff_interval
        if (interval & 2097152) != 0:
            expert, residue = bounded_tree_assignment(words, ids, index, valid, bits, rank_bits,
                                                       1 << ((interval >> 11) & 31),
                                                       (interval & 4194304) != 0, (interval & 8388608) != 0)
        elif (interval & 131072) != 0:
            expert, residue = tree_alphabet_assignment(words, index, valid, bits, rank_bits,
                                                       1 << ((interval >> 11) & 31),
                                                       4 if (interval & 262144) != 0 else 1,
                                                       (interval & 524288) != 0, (interval & 1048576) != 0,
                                                       (interval & 4194304) != 0)
        elif (interval & 65536) != 0:
            expert, residue = bounded_alphabet_assignment(words, index, valid, bits, rank_bits, 1 << ((interval >> 11) & 31))
        elif (interval & 1024) != 0:
            expert, residue = alphabet_assignment(words, directory, index, valid, rank_bits, 1 << ((interval >> 11) & 31))
        else:
            code = _unpack_row(words, index, valid, bits)
            residue = code & ((1 << rank_bits) - 1)
            expert = code >> rank_bits
        token = index // top_k
        key = expert * cutoff_bins + ((token - residue) >> rank_bits)
        if cutoffs is None:
            if (interval & 131072) != 0:
                quotient = bitmap_predecessor(highs, samples, key, valid, interval & 63)
            elif cutoff_interval == -2 or cutoff_interval == -3 or cutoff_interval == -4 or cutoff_interval == -5:
                quotient = local_cutoff_predecessor(highs, samples, directory, key, valid,
                                                     cutoff_interval != -2, 8 if cutoff_interval == -4 else 4,
                                                     cutoff_interval == -5)
            elif cutoff_interval == -1:
                fallback = (tl.load(samples) >> 63) != 0
                if fallback:
                    row = _binary_quotient_row(
                        words, ends, highs.to(tl.pointer_type(tl.uint16)), directory, index, valid,
                        top_k, bits, rank_bits, group_tokens, directory_stride, leaf_width,
                        max_candidates, forecast_row_bits, slot_certificate, relative_forecast, 16,
                    )
                    quotient = row >> rank_bits
                else:
                    quotient = sparse_bitmap_predecessor(highs, samples, key, valid)
            elif cutoff_interval == 0:
                quotient = sparse_bitmap_predecessor(highs, samples, key, valid)
            elif cutoff_interval == 5 or cutoff_interval == 6 or cutoff_interval == 7 or cutoff_interval == 9:
                quotient = packed_bitmap_predecessor(highs, samples, key, valid, cutoff_interval)
            else:
                quotient = bitmap_predecessor(highs, samples, key, valid, cutoff_interval)
        elif cutoff_interval == -6 or cutoff_interval == -7:
            quotient = frame_predecessor(cutoffs, highs, samples, directory, ends, expert,
                                         (token - residue) >> rank_bits, valid, rank_bits,
                                         cutoff_bins, cutoff_bits, group_tokens, cutoff_interval == -7)
        elif cutoff_interval == -10 or cutoff_interval == -11:
            quotient = group_predecessor(cutoffs, highs, key, valid,
                                         128 if cutoff_interval == -10 else 256, cutoff_bits)
        else:
            quotient = cutoff_predecessor(cutoffs, highs, samples, key, valid, cutoff_bits,
                                          cutoff_high_words, interval & 63,
                                          group_tokens if cutoff_interval < 0 else 0,
                                          (interval >> 6) & 3, (interval & 256) != 0,
                                          group_tokens if (interval & 512) else 0)
        row = (quotient << rank_bits) | residue
    return row


@triton.jit
def _expand_quotients(words, ids, ends, cutoffs, directory, highs, samples, destination, size: tl.constexpr,
                      top_k: tl.constexpr, bits: tl.constexpr, rank_bits: tl.constexpr,
                      block: tl.constexpr, expert_order: tl.constexpr,
                      group_tokens: tl.constexpr, directory_stride: tl.constexpr, leaf_width: tl.constexpr,
                      forecast_row_bits: tl.constexpr, slot_certificate: tl.constexpr, relative_forecast: tl.constexpr,
                      cutoff_bits: tl.constexpr, cutoff_bins: tl.constexpr, cutoff_high_words: tl.constexpr,
                      cutoff_interval: tl.constexpr):
    max_candidates: tl.constexpr = tl.cdiv(group_tokens if group_tokens else size // top_k, 1 << rank_bits)
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = _quotient_row(words, ids, ends, cutoffs, directory, highs, samples, index, valid, top_k,
                        bits, rank_bits, group_tokens, directory_stride, leaf_width, max_candidates,
                        forecast_row_bits, slot_certificate, relative_forecast, cutoff_bits,
                        cutoff_bins, cutoff_high_words, cutoff_interval)
    if expert_order:
        tl.store(destination + row, index // top_k, valid)
    else:
        tl.store(destination + index, row, valid)


def expand_quotients(route, destination, top_k, *, expert_order, ids=None):
    block = 128
    size = destination.numel()
    router_ids = quotient_router_ids(route, ids, destination.device, size // top_k, top_k)
    with torch.cuda.device(destination.device):
        _expand_quotients[(triton.cdiv(size, block),)](
            route.words, router_ids, route.offsets, route.cutoffs, route.directory, route.cutoff_highs,
            route.cutoff_samples, destination, size, top_k,
            route.bits, route.rank_bits, block, expert_order, route.group_tokens,
            route.directory.shape[-1] if route.directory is not None else 0, route.leaf_width,
            route.forecast_row_bits, route.slot_certificate, route.relative_forecast, route.cutoff_bits,
            route.cutoff_bins, route.cutoff_highs.numel() if route.cutoff_highs is not None else 0,
            route.cutoff_interval,
        )
    return destination
