"""Place KV-backed decode assignments in the spare rows of FP16 expert tiles."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.claude_grouped_gemm.grouped_gemm import (
    _gemm_tile, _load_bounds, _swizzle, grouped_gemm_direct, num_row_slots,
)
from experiments.compact_moe_route.decode_slots import _select_bit, _valid_cohort, _valid_projection, _valid_residual
from src.moe_forward import _combine_kernel, prepare_route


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
                    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm,
                    BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr, PREFILL_ROWS: tl.constexpr,
                    DECODE_ASSIGNMENTS: tl.constexpr, TOP_K: tl.constexpr, SWIGLU: tl.constexpr,
                    FILL_TAIL: tl.constexpr, joint_offsets, decode_mask, tile_owners,
                    prefix_c=None, decode_c=None, PREFIX_COLUMNS: tl.constexpr = 0):
    compact: tl.constexpr = joint_offsets is not None
    slot_count = PREFIX_SLOTS if compact or DECODE_ASSIGNMENTS == 0 else PREFIX_SLOTS + E
    slot, col = _swizzle(tl.program_id(0), slot_count, N, 128, 8)
    ordinary = compact or slot < PREFIX_SLOTS
    if ordinary:
        lattice = joint_offsets if compact else prefill_offsets
        if tile_owners is None:
            e_idx = tl.arange(0, BLOCK_E)
            live = e_idx < E
            starts = tl.load(lattice + e_idx - 1, mask=live & (e_idx > 0), other=0)
            first = starts // BLOCK_M + e_idx
            expert = tl.sum((live & (first <= slot)).to(tl.int32), axis=0) - 1
            own_first = tl.sum(tl.where(e_idx == expert, first, 0), axis=0)
        else:
            expert = tl.load(tile_owners + slot)
            own_start = tl.load(lattice + expert - 1, mask=expert > 0, other=0)
            own_first = own_start // BLOCK_M + expert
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
    if DECODE_ASSIGNMENTS == 0 or (ordinary and (existing == BLOCK_M or not FILL_TAIL)):
        if existing > 0:
            _gemm_tile(a, b, c, expert, begin, end, col, N, K,
                       stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, 1,
                       BLOCK_M, 128, 32, prefill_tokens, PREFILL_ROWS, SWIGLU,
                       prefix_c=prefix_c, decode_c=decode_c, PREFIX_ASSIGNMENTS=M, PREFIX_COLUMNS=PREFIX_COLUMNS)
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
                       stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, 1,
                       BLOCK_M, 128, 32, SWIGLU=SWIGLU, assignment_rows=position,
                       secondary_a=decode, PRIMARY_ROWS=PREFILL_ROWS, input_assignment_rows=input_rows,
                       prefix_c=prefix_c, decode_c=decode_c, PREFIX_ASSIGNMENTS=M, PREFIX_COLUMNS=PREFIX_COLUMNS)


def _project(a, b, route, secondary, decode_ids, prefill_rows, block, joint, masks, owners, *,
             swiglu, fill_tail, out=None, retired=None):
    reduction, columns = b.shape[1:]
    columns = columns // 2 if swiglu else columns
    experts = b.shape[0]
    prefix, suffix = route.tokens.numel(), decode_ids.numel()
    slots = num_row_slots(prefix + (suffix if joint is not None else 0), experts, block)
    launched_slots = slots if joint is not None or suffix == 0 else slots + experts
    prefix_c, decode_c, recycled = (None, None, 0) if retired is None else retired
    stored_columns = columns - recycled
    if out is None:
        out = a.new_empty((prefix + suffix, stored_columns))
    elif (out.shape != (prefix + suffix, stored_columns) or out.dtype != a.dtype or out.device != a.device
          or out.stride(1) != 1):
        raise ValueError("Expected workspace with contiguous FP16 projection columns")
    _hybrid_project[(launched_slots * triton.cdiv(columns, 128),)](
        a, b, out, route.offsets, route.tokens if swiglu else None, secondary, decode_ids,
        prefix, columns, reduction, experts, slots, *a.stride(), *b.stride(), out.stride(0),
        block, triton.next_power_of_2(experts), prefill_rows, suffix, decode_ids.shape[1], swiglu, fill_tail,
        joint, masks, owners, prefix_c=prefix_c, decode_c=decode_c, PREFIX_COLUMNS=recycled,
        num_warps=4, num_stages=3,
    )
    return out


def _ordered_outputs(projection, route, primary_probs, decode_probs, *, raw_decode, residuals, residual_scale,
                     output=None, donate_residual=False, retired=None, combine_launch=(256, False)):
    primary, top_k = primary_probs.shape
    prefix_source, decode_source, recycled = (None, None, 0) if retired is None else retired
    rows, hidden = primary + decode_probs.shape[0], projection.shape[1] + recycled
    first, second = (None, None) if residuals is None else residuals
    if donate_residual:
        output = first
    elif output is None:
        output = projection.new_empty((rows, hidden))
    total = rows * hidden
    block, column_major = combine_launch
    count = rows * triton.cdiv(hidden, block) if column_major else triton.cdiv(total, block)
    _combine_kernel[(count,)](
        projection, route.inverse, primary_probs, output, total, projection.stride(0), output.stride(0),
        hidden, top_k, block, secondary_probs=decode_probs, PRIMARY_ROWS=primary,
        SECONDARY_RAW_SLOTS=raw_decode, residual=first, secondary_residual=second, RESIDUAL_SCALE=residual_scale,
        RESIDUAL_STRIDE=first.stride(0) if first is not None else 0,
        SECONDARY_RESIDUAL_STRIDE=second.stride(0) if second is not None else 0, DONATE_RESIDUAL=donate_residual,
        prefix_source=prefix_source, decode_source=decode_source, PREFIX_COLUMNS=recycled,
        COLUMN_MAJOR_ROWS=rows if column_major else 0,
    )
    return residuals if donate_residual else (output[:primary], output[primary:])


def reusable_panel_columns(hidden, top_k, width):
    # Each projected assignment gets one share of its token's former normalization result.
    return min(width, hidden // top_k // 128 * 128)


def _panel_outputs(activate, down, route, probs, d_probs, project, width, *, raw_decode, residuals, residual_scale,
                   panel, donate_residual, consumed_inputs=None, combine_launch=(256, False)):
    hidden = down.shape[-1]
    if width < 1:
        raise ValueError("FC2 panel width must be positive")
    width = min(width, hidden)
    output = None if donate_residual else activate.new_empty((probs.shape[0] + d_probs.shape[0], hidden))
    top_k = probs.shape[1]
    reusable = reusable_panel_columns(hidden, top_k, width) if consumed_inputs is not None else 0
    shape = (activate.shape[0], width - reusable)
    if panel is None:
        panel = activate.new_empty(shape)
    elif panel.shape != shape or panel.device != activate.device or panel.dtype != activate.dtype:
        raise ValueError("Expected an FC2 panel with the requested width and assignment positions")
    for start in range(0, hidden, width):
        stop = min(start + width, hidden)
        recycled = min(reusable, stop - start)
        source = panel[:, :stop - start - recycled]
        retired = None
        if recycled:
            prefill, decode = consumed_inputs
            first = prefill.view(-1)[:prefill.shape[0] * top_k * recycled]
            second = decode.view(-1)[:decode.shape[0] * top_k * recycled]
            retired = first, second, recycled
        project(down[..., start:stop], source, retired)
        skips = None if residuals is None else tuple(residual[:, start:stop] for residual in residuals)
        _ordered_outputs(source, route, probs, d_probs, raw_decode=raw_decode, residuals=skips,
                         residual_scale=residual_scale, output=output[:, start:stop] if output is not None else None,
                         donate_residual=donate_residual, retired=retired, combine_launch=combine_launch)
    return residuals if donate_residual else (output[:probs.shape[0]], output[probs.shape[0]:])


def _check_donated_residuals(residuals, inputs, workspace):
    if residuals is None:
        raise ValueError("Residual donation requires both cohort residuals")

    def span(tensor):
        start = tensor.data_ptr()
        if tensor.numel() == 0:
            return start, start
        elements = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
        return start, start + elements * tensor.element_size()

    first, second = residuals
    live = tuple(tensor for tensor in (*inputs, *workspace) if tensor is not None)
    for result, others in ((first, (second, *live)), (second, live)):
        start, end = span(result)
        if any(start < stop and base < end for base, stop in map(span, others)):
            raise ValueError("Donated residuals must be disjoint from each other, inputs and expert scratch")


@torch.no_grad()
def joint_sorted_inputs(prefill, decode, weights, block, *, mapped=False, residuals=None, residual_scale=1.0,
                        panel_width=None, workspace=(None, None), donate_residual=False,
                        combine_launch=(256, False)):
    a, ids, probs = prefill
    d, d_ids, d_probs = decode
    if residuals is not None and not all(_valid_residual(r, x) for r, x in zip(residuals, (a, d), strict=True)):
        raise ValueError("Expected separate contiguous FP16 residual inputs for prefill and decode")
    if donate_residual:
        _check_donated_residuals(residuals, (a, d, ids, d_ids, probs, d_probs, *weights), workspace)
    with torch.cuda.device(a.device):
        combined_ids = torch.cat((ids, d_ids))
        experts = weights[1].shape[0]
        owners = _tile_owners(a, combined_ids.numel(), experts, block) if mapped else None
        meta = (owners, block) if mapped else None
        route = prepare_route(combined_ids, experts, kernel_sort=True, index_layout="mixed", _tile_metadata=meta)
        config = {"BLOCK_M": block}
        activation = grouped_gemm_direct(a, weights[0], route.offsets, config=config, swiglu=True,
                                         token_ids=route.tokens, secondary_a=d, tile_owners=owners, out=workspace[0])
        if panel_width is not None:
            def project(weight, source, retired):
                grouped_gemm_direct(activation, weight, route.offsets, config=config, tile_owners=owners, out=source)

            return _panel_outputs(activation, weights[1], route, probs, d_probs, project, panel_width,
                                  raw_decode=False, residuals=residuals, residual_scale=residual_scale,
                                  panel=workspace[1], donate_residual=donate_residual, combine_launch=combine_launch)
        projection = grouped_gemm_direct(activation, weights[1], route.offsets, config=config, tile_owners=owners)
        del activation
        return _ordered_outputs(projection, route, probs, d_probs, raw_decode=False, residuals=residuals,
                                residual_scale=residual_scale, donate_residual=donate_residual,
                                combine_launch=combine_launch)


def _tile_owners(a, assignments, experts, block):
    return torch.empty(num_row_slots(assignments, experts, block), device=a.device, dtype=torch.int32)


@torch.no_grad()
def hybrid_experts(prefill, decode, weights, block, *, fill_tail=True, compact_grid=False, mapped=False,
                   residuals=None, residual_scale=1.0, panel_width=None, workspace=(None, None), donate_residual=False,
                   reuse_input_panel=False, _prefill_only=False, combine_launch=(256, False)):
    """Use two input pointers and unique, in-range top-k IDs per token."""
    a, ids, probs = prefill
    d, d_ids, d_probs = decode
    own_prefill = _prefill_only and d.ndim == 2 and d.shape[0] == 0
    if not (_valid_cohort(d, d_ids, d_probs, allow_empty=own_prefill) and _valid_projection(d, *weights, block)
            and a.ndim == ids.ndim == 2 and a.is_contiguous() and ids.is_contiguous()
            and a.device == ids.device == probs.device == d.device and a.dtype == d.dtype
            and a.shape[0] == ids.shape[0] and a.shape[1] == d.shape[1] and a.stride() == d.stride()
            and ids.shape == probs.shape and ids.shape[1] == d_ids.shape[1]
            and probs.is_contiguous() and d_probs.is_contiguous() and block in (16, 32)
            and (fill_tail or not compact_grid) and (compact_grid or not mapped)):
        raise ValueError("Expected FP16 prefill and up to eight decode rows with matching experts and top-k")
    if residuals is not None and not all(_valid_residual(r, x) for r, x in zip(residuals, (a, d), strict=True)):
        raise ValueError("Expected separate contiguous FP16 residual inputs for prefill and decode")
    if donate_residual:
        _check_donated_residuals(residuals, (a, d, ids, d_ids, probs, d_probs, *weights), workspace)
    if reuse_input_panel:
        if not donate_residual or panel_width is None:
            raise ValueError("Reusing normalized input as an FC2 panel requires separate residual output")
        _check_donated_residuals((a, d), (*residuals, ids, d_ids, probs, d_probs, *weights), workspace)
    if _prefill_only and (not own_prefill or compact_grid or fill_tail):
        raise ValueError("No decode rows may be added to a prefill-only panel")
    with torch.cuda.device(a.device):
        experts = weights[1].shape[0]
        joint = torch.empty(experts, device=a.device, dtype=torch.int32) if compact_grid else None
        masks = torch.empty((2, experts), device=a.device, dtype=torch.uint32) if compact_grid else None
        metadata = (d_ids, masks, joint) if compact_grid else None
        owners = _tile_owners(a, ids.numel() + d_ids.numel(), experts, block) if mapped else None
        tile_meta = (owners, block) if mapped else None
        route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed", _decode_metadata=metadata,
                              _tile_metadata=tile_meta)
        activation = _project(a, weights[0], route, d, d_ids, a.shape[0], block, joint, masks, owners,
                              swiglu=True, fill_tail=fill_tail, out=workspace[0])
        if panel_width is not None:
            def project(weight, source, retired):
                _project(activation, weight, route, None, d_ids, a.shape[0], block, joint, masks, owners,
                         swiglu=False, fill_tail=fill_tail, out=source, retired=retired)

            return _panel_outputs(activation, weights[1], route, probs, d_probs, project, panel_width,
                                  raw_decode=True, residuals=residuals, residual_scale=residual_scale,
                                  panel=workspace[1], donate_residual=donate_residual,
                                  consumed_inputs=(a, d) if reuse_input_panel else None, combine_launch=combine_launch)
        projection = _project(activation, weights[1], route, None, d_ids, a.shape[0], block, joint, masks, owners,
                              swiglu=False, fill_tail=fill_tail)
        del activation
        return _ordered_outputs(projection, route, probs, d_probs, raw_decode=True, residuals=residuals,
                                residual_scale=residual_scale, donate_residual=donate_residual,
                                combine_launch=combine_launch)
