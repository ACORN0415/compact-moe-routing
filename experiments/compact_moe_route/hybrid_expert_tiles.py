"""Place KV-backed decode assignments in the spare rows of FP16 expert tiles."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.claude_grouped_gemm.grouped_gemm import (
    _gemm_tile, _load_bounds, _swizzle, grouped_gemm_direct, num_row_slots,
)
from experiments.compact_moe_route.decode_slots import _select_bit, _valid_cohort, _valid_projection
from moe_forward import _combine_kernel, prepare_route


@triton.jit
def _select_rows(low, high, ranks, ASSIGNMENTS: tl.constexpr):
    low_count = libdevice.popc(low.to(tl.int32))
    if ASSIGNMENTS > 32:
        count = low_count + libdevice.popc(high.to(tl.int32))
        rows = tl.where(ranks < low_count, _select_bit(low, ranks), 32 + _select_bit(high, ranks - low_count))
    else:
        count = low_count
        rows = _select_bit(low, ranks)
    return rows, count


@triton.jit
def _decode_rows(decode_ids, expert, ranks, ASSIGNMENTS: tl.constexpr):
    slots = tl.arange(0, triton.next_power_of_2(ASSIGNMENTS))
    selected = tl.load(decode_ids + slots, slots < ASSIGNMENTS, -1) == expert
    words = tl.where(selected, tl.full(slots.shape, 1, tl.uint32) << (slots % 32), 0).to(tl.uint32)
    low = tl.sum(tl.where(slots < 32, words, 0)).to(tl.uint32)
    high = low
    if ASSIGNMENTS > 32:
        high = tl.sum(tl.where(slots >= 32, words, 0)).to(tl.uint32)
    return _select_rows(low, high, ranks, ASSIGNMENTS)


@triton.jit
def _hybrid_project(a, b, c, prefill_offsets, prefill_tokens, decode, decode_ids, M, N, K, E, PREFIX_SLOTS,
                    stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                    BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr, PREFILL_ROWS: tl.constexpr,
                    DECODE_ASSIGNMENTS: tl.constexpr, TOP_K: tl.constexpr, SWIGLU: tl.constexpr,
                    FILL_TAIL: tl.constexpr, joint_offsets, decode_mask):
    compact: tl.constexpr = joint_offsets is not None
    slot_count = PREFIX_SLOTS if compact else PREFIX_SLOTS + E
    slot, col = _swizzle(tl.program_id(0), slot_count, N, 128, 8)
    ordinary = compact or slot < PREFIX_SLOTS
    if ordinary:
        e_idx = tl.arange(0, BLOCK_E)
        live = e_idx < E
        lattice = joint_offsets if compact else prefill_offsets
        starts = tl.load(lattice + e_idx - 1, mask=live & (e_idx > 0), other=0)
        first = starts // BLOCK_M + e_idx
        expert = tl.sum((live & (first <= slot)).to(tl.int32), axis=0) - 1
        own_first = tl.sum(tl.where(e_idx == expert, first, 0), axis=0)
        start, end = _load_bounds(prefill_offsets, expert, M)
        begin = start + (slot - own_first) * BLOCK_M
    else:
        expert = slot - PREFIX_SLOTS
        start, end = _load_bounds(prefill_offsets, expert, M)
        begin = end
    existing = tl.minimum(tl.maximum(end - begin, 0), BLOCK_M)
    admitted = not ordinary or existing > 0
    if compact:
        j_start, j_end = _load_bounds(joint_offsets, expert, M + DECODE_ASSIGNMENTS)
        admitted = begin - start < j_end - j_start
    if ordinary and (existing == BLOCK_M or not FILL_TAIL):
        if existing > 0:
            _gemm_tile(a, b, c, expert, begin, end, col, N, K,
                       stride_am, stride_ak, stride_be, stride_bk, stride_bn, N, 1,
                       BLOCK_M, 128, 32, prefill_tokens, PREFILL_ROWS, SWIGLU)
    elif admitted:
        rank = tl.arange(0, BLOCK_M)
        earlier = 0
        if compact:
            earlier = tl.maximum(begin - end, 0)
        elif FILL_TAIL and not ordinary:
            earlier = (BLOCK_M - ((end - start) % BLOCK_M)) % BLOCK_M
        ranks = tl.maximum(rank - existing + earlier, 0)
        if compact:
            low = tl.load(decode_mask + expert)
            high = tl.load(decode_mask + E + expert) if DECODE_ASSIGNMENTS > 32 else low
            slots, count = _select_rows(low, high, ranks, DECODE_ASSIGNMENTS)
        else:
            slots, count = _decode_rows(decode_ids, expert, ranks, DECODE_ASSIGNMENTS)
        active_decode = tl.maximum(count - earlier, 0)
        active = tl.minimum(existing + active_decode, BLOCK_M)
        if active > 0:
            position = tl.where(rank < existing, begin + rank, M + slots)
            if SWIGLU:
                token = tl.load(prefill_tokens + begin + rank, rank < existing, 0).to(tl.int32)
                input_rows = tl.where(rank < existing, token, PREFILL_ROWS + slots // TOP_K)
            else:
                input_rows = position
            _gemm_tile(a, b, c, expert, 0, active, col, N, K,
                       stride_am, stride_ak, stride_be, stride_bk, stride_bn, N, 1,
                       BLOCK_M, 128, 32, SWIGLU=SWIGLU, assignment_rows=position,
                       secondary_a=decode, PRIMARY_ROWS=PREFILL_ROWS, input_assignment_rows=input_rows)


def _project(a, b, route, secondary, decode_ids, prefill_rows, block, joint, masks, *, swiglu, fill_tail):
    reduction, columns = b.shape[1:]
    columns = columns // 2 if swiglu else columns
    experts = b.shape[0]
    prefix, suffix = route.tokens.numel(), decode_ids.numel()
    slots = num_row_slots(prefix + (suffix if joint is not None else 0), experts, block)
    launched_slots = slots if joint is not None else slots + experts
    out = a.new_empty((prefix + suffix, columns))
    _hybrid_project[(launched_slots * triton.cdiv(columns, 128),)](
        a, b, out, route.offsets, route.tokens if swiglu else None, secondary, decode_ids,
        prefix, columns, reduction, experts, slots, *a.stride(), *b.stride(),
        block, triton.next_power_of_2(experts), prefill_rows, suffix, decode_ids.shape[1], swiglu, fill_tail,
        joint, masks,
        num_warps=4, num_stages=3,
    )
    return out


def _ordered_outputs(projection, route, primary_probs, decode_probs, *, raw_decode):
    primary, top_k = primary_probs.shape
    output = projection.new_empty((primary + decode_probs.shape[0], projection.shape[1]))
    _combine_kernel[(triton.cdiv(output.numel(), 256),)](
        projection, route.inverse, primary_probs, output, output.numel(), projection.stride(0), output.stride(0),
        output.shape[1], top_k, 256, secondary_probs=decode_probs, PRIMARY_ROWS=primary,
        SECONDARY_RAW_SLOTS=raw_decode,
    )
    return output[:primary], output[primary:]


def joint_sorted_inputs(prefill, decode, weights, block):
    a, ids, probs = prefill
    d, d_ids, d_probs = decode
    with torch.cuda.device(a.device):
        combined_ids = torch.cat((ids, d_ids))
        route = prepare_route(combined_ids, weights[1].shape[0], kernel_sort=True, index_layout="mixed")
        config = {"BLOCK_M": block}
        activation = grouped_gemm_direct(a, weights[0], route.offsets, config=config, swiglu=True,
                                         token_ids=route.tokens, secondary_a=d)
        projection = grouped_gemm_direct(activation, weights[1], route.offsets, config=config)
        del activation
        return _ordered_outputs(projection, route, probs, d_probs, raw_decode=False)


@torch.no_grad()
def hybrid_experts(prefill, decode, weights, block, *, fill_tail=True, compact_grid=False):
    """Use two input pointers and unique, in-range top-k IDs per token."""
    a, ids, probs = prefill
    d, d_ids, d_probs = decode
    if not (_valid_cohort(d, d_ids, d_probs) and _valid_projection(d, *weights, block)
            and a.ndim == ids.ndim == 2 and a.is_contiguous() and ids.is_contiguous()
            and a.device == ids.device == probs.device == d.device and a.dtype == d.dtype
            and a.shape[0] == ids.shape[0] and a.shape[1] == d.shape[1] and a.stride() == d.stride()
            and ids.shape == probs.shape and ids.shape[1] == d_ids.shape[1]
            and probs.is_contiguous() and d_probs.is_contiguous() and block in (16, 32)
            and (fill_tail or not compact_grid)):
        raise ValueError("Expected FP16 prefill and up to eight decode rows with matching experts and top-k")
    with torch.cuda.device(a.device):
        experts = weights[1].shape[0]
        joint = torch.empty(experts, device=a.device, dtype=torch.int32) if compact_grid else None
        masks = torch.empty((2, experts), device=a.device, dtype=torch.uint32) if compact_grid else None
        metadata = (d_ids, masks, joint) if compact_grid else None
        route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed", _decode_metadata=metadata)
        activation = _project(a, weights[0], route, d, d_ids, a.shape[0], block, joint, masks,
                              swiglu=True, fill_tail=fill_tail)
        projection = _project(activation, weights[1], route, None, d_ids, a.shape[0], block, joint, masks,
                              swiglu=False, fill_tail=fill_tail)
        del activation
        return _ordered_outputs(projection, route, probs, d_probs, raw_decode=True)
