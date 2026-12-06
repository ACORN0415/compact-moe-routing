"""Forward-only FP16/BF16 MoE experts with GPU-resident top-k routing."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.claude_grouped_gemm.grouped_gemm import (
    _check_indexed_workspace, _page_row_address, grouped_gemm_direct, grouped_gemm_mapped,
)
from src.moe_tile_policy import select_int8_tile
from src.moe_quantization import quantize_activation_rows


class Route(NamedTuple):
    tokens: torch.Tensor | None
    offsets: torch.Tensor
    inverse: torch.Tensor | None
    assignments: torch.Tensor | None = None


@triton.jit
def _decode_tail_metadata(ids, mask, joint_offsets, bounds, experts: tl.constexpr,
                          expert_block: tl.constexpr, suffix: tl.constexpr):
    expert = tl.arange(0, expert_block)
    positions = tl.arange(0, triton.next_power_of_2(suffix))
    active = tl.load(ids + positions, positions < suffix, other=-1)
    hits = expert[:, None] == active[None, :]
    bits = tl.where(hits, tl.full(positions.shape, 1, tl.uint32)[None, :] << (positions[None, :] % 32), 0)
    low = tl.sum(tl.where(positions[None, :] < 32, bits, 0), axis=1).to(tl.uint32)
    tl.store(mask + expert, low, expert < experts)
    if suffix > 32:
        high = tl.sum(tl.where(positions[None, :] >= 32, bits, 0), axis=1).to(tl.uint32)
        tl.store(mask + experts + expert, high, expert < experts)
    hits_per_expert = tl.sum(hits.to(tl.int32), axis=1)
    joint = bounds + tl.cumsum(hits_per_expert)
    tl.store(joint_offsets + expert, joint, expert < experts)
    return joint


@triton.jit
def _tile_owner_metadata(owners, bounds, experts: tl.constexpr, expert_block: tl.constexpr,
                         tile_rows: tl.constexpr, slots: tl.constexpr):
    expert = tl.arange(0, expert_block)
    previous = tl.gather(bounds, tl.maximum(expert - 1, 0), axis=0)
    first = tl.where(expert == 0, 0, previous) // tile_rows + expert
    owner_block: tl.constexpr = triton.next_power_of_2(slots)
    hits = tl.histogram(first, owner_block, mask=expert < experts)
    owner = tl.cumsum(hits) - 1
    i = tl.arange(0, owner_block)
    tl.store(owners + i, owner, i < slots)


@triton.jit
def _route_small(ids, tokens, offsets, inverse, assignments, count,
                 experts: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr,
                 expert_block: tl.constexpr, decode_ids=None, decode_mask=None, joint_offsets=None,
                 suffix: tl.constexpr = 0, tile_owners=None, tile_rows: tl.constexpr = 0, slots: tl.constexpr = 0):
    row = tl.arange(0, block)
    expert = tl.load(ids + row, row < count, other=experts).to(tl.int32)
    valid_expert = (expert >= 0) & (expert < experts)
    expert = tl.where(valid_expert, expert, experts)
    # The assignment index breaks ties, preserving the stable expert order.
    key = tl.sort(expert * block + row, descending=False)
    permutation = key % block
    if tokens is not None:
        tl.store(tokens + row, permutation // top_k, row < count)
    if inverse is not None:
        tl.store(inverse + permutation, row, row < count)
    if assignments is not None:
        tl.store(assignments + row, permutation, row < count)
    counts = tl.histogram(expert, expert_block, mask=(row < count) & valid_expert)
    bounds = tl.cumsum(counts)
    e = tl.arange(0, expert_block)
    tl.store(offsets + e, bounds, e < experts)
    if decode_ids is not None:
        bounds = _decode_tail_metadata(decode_ids, decode_mask, joint_offsets, bounds, experts, expert_block, suffix)
    if tile_owners is not None:
        _tile_owner_metadata(tile_owners, bounds, experts, expert_block, tile_rows, slots)


@triton.jit
def _route_metadata(sorted_ids, permutation, tokens, offsets, inverse, assignments, count,
                    experts: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr,
                    expert_block: tl.constexpr, decode_ids=None, decode_mask=None, joint_offsets=None,
                    suffix: tl.constexpr = 0, tile_owners=None, tile_rows: tl.constexpr = 0, slots: tl.constexpr = 0):
    pid = tl.program_id(0)
    i = pid * block + tl.arange(0, block)
    assignment = tl.load(permutation + i, i < count, 0)
    if tokens is not None:
        tl.store(tokens + i, assignment // top_k, i < count)
    if inverse is not None:
        tl.store(inverse + assignment, i, i < count)
    if assignments is not None:
        tl.store(assignments + i, assignment, i < count)
    if pid == 0:
        expert = tl.arange(0, expert_block)
        lo = tl.full((expert_block,), 0, tl.int32)
        hi = tl.full((expert_block,), count, tl.int32)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            active = lo < hi
            mid = lo + (hi - lo) // 2
            value = tl.load(sorted_ids + mid, active, 0)
            advance = active & (value <= expert)
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(active & ~advance, mid, hi)
        tl.store(offsets + expert, lo, expert < experts)
        if decode_ids is not None:
            lo = _decode_tail_metadata(decode_ids, decode_mask, joint_offsets, lo, experts, expert_block, suffix)
        if tile_owners is not None:
            _tile_owner_metadata(tile_owners, lo, experts, expert_block, tile_rows, slots)


def _route_index_dtype(size, index_layout):
    if index_layout in ("compact", "mixed") and size <= 256:
        return torch.uint8
    if index_layout != "int32" and size <= 65536:
        return torch.uint16
    return torch.int32


def prepare_route(expert_ids, experts, *, fused=True, keep_assignments=False, kernel_sort=False,
                  index_layout="int32", _decode_metadata=None, _tile_metadata=None,
                  _keep_inverse=True, _keep_tokens=True):
    """Sort assignments by expert and retain the inverse for token-order output.

    Compact layouts choose index widths from tensor shape without reading GPU data.
    Expert offsets remain int32. The ordinary int32 layout is the default.
    "uint16" narrows both maps to 16 bits where possible, "compact" also allows
    8-bit indices, and "mixed" keeps token gathers at 16 bits or wider.
    """
    if index_layout not in ("int32", "uint16", "compact", "mixed"):
        raise ValueError("Expected int32, uint16, compact or mixed routing indices")
    if (not _keep_inverse or not _keep_tokens) and not keep_assignments:
        raise ValueError("Keep the forward assignment map when omitting another map")
    if (expert_ids.ndim != 2 or not expert_ids.is_cuda
            or expert_ids.dtype not in (torch.int32, torch.int64) or expert_ids.shape[1] == 0
            or not 1 <= experts <= 1024 or expert_ids.numel() > 2**31 - 1):
        raise ValueError("Expected a CUDA integer [tokens, top_k] tensor and a valid expert count")
    top_k = expert_ids.shape[1]
    count = expert_ids.numel()
    token_layout = "uint16" if index_layout == "mixed" else index_layout
    token_dtype = _route_index_dtype(expert_ids.shape[0], token_layout)
    position_dtype = _route_index_dtype(count, index_layout)
    # A shared assignment map is also the input gather. Keep its minimum at 16 bits.
    assignment_layout = "uint16" if not _keep_tokens and index_layout != "int32" else index_layout
    assignment_dtype = _route_index_dtype(count, assignment_layout)
    meta_args = (None, None, None, 0)
    if _decode_metadata is not None:
        decode_ids, mask, joint = _decode_metadata
        meta_args = (decode_ids, mask, joint, decode_ids.numel())
    if _tile_metadata is not None:
        tile_owners, tile_rows = _tile_metadata
        meta_args += (tile_owners, tile_rows, tile_owners.numel())
    if (_decode_metadata is not None or _tile_metadata is not None) and not fused:
        raise ValueError("Additional device metadata requires fused routing")
    if kernel_sort and count <= 512:
        tokens = torch.empty(count, device=expert_ids.device, dtype=token_dtype) if _keep_tokens else None
        offsets = torch.empty(experts, device=expert_ids.device, dtype=torch.int32)
        inverse = torch.empty(count, device=expert_ids.device, dtype=position_dtype) if _keep_inverse else None
        assignments = torch.empty(count, device=expert_ids.device, dtype=assignment_dtype) if keep_assignments else None
        with torch.cuda.device(expert_ids.device):
            _route_small[(1,)](
                expert_ids.flatten(), tokens, offsets, inverse, assignments, count,
                experts, top_k, max(16, triton.next_power_of_2(count)),
                max(2, triton.next_power_of_2(experts)), *meta_args,
            )
        return Route(tokens, offsets, inverse, assignments)
    sorted_experts, permutation = torch.sort(expert_ids.flatten(), stable=True)
    assignments = permutation if keep_assignments else None
    if fused:
        tokens = torch.empty_like(permutation, dtype=token_dtype) if _keep_tokens else None
        offsets = torch.empty(experts, device=expert_ids.device, dtype=torch.int32)
        inverse = torch.empty_like(permutation, dtype=position_dtype) if _keep_inverse else None
        compact_assignments = None
        if keep_assignments and index_layout != "int32":
            compact_assignments = torch.empty_like(permutation, dtype=assignment_dtype)
            assignments = compact_assignments
        with torch.cuda.device(expert_ids.device):
            _route_metadata[(max(1, triton.cdiv(permutation.numel(), 256)),)](
                sorted_experts, permutation, tokens, offsets, inverse, compact_assignments, count,
                experts, top_k, 256, triton.next_power_of_2(experts), *meta_args,
            )
        return Route(tokens, offsets, inverse, assignments)
    bounds = torch.arange(experts, device=expert_ids.device, dtype=expert_ids.dtype)
    offsets = torch.searchsorted(sorted_experts, bounds, right=True, out_int32=True)
    inverse = None
    if _keep_inverse:
        positions = torch.arange(permutation.numel(), device=expert_ids.device, dtype=torch.int32)
        inverse = torch.empty_like(positions).scatter_(0, permutation, positions).to(position_dtype)
    if keep_assignments and index_layout != "int32":
        assignments = assignments.to(assignment_dtype)
    tokens = (permutation // top_k).to(token_dtype) if _keep_tokens else None
    return Route(tokens, offsets, inverse, assignments)


@triton.jit
def _swiglu_kernel(source, output, total, width: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, column = index // width, index % width
    gate = tl.load(source + row * (2 * width) + column, index < total, 0)
    up = tl.load(source + row * (2 * width) + width + column, index < total, 0)
    gate_fp32 = gate.to(tl.float32)
    activated = (gate_fp32 / (1.0 + tl.exp(-gate_fp32))).to(gate.dtype)
    tl.store(output + index, activated.to(tl.float32) * up.to(tl.float32), index < total)


@triton.jit
def _combine_kernel(source, inverse, probabilities, output, total,
                    source_stride, output_stride, hidden: tl.constexpr,
                    top_k: tl.constexpr, block: tl.constexpr,
                    secondary_probs=None, PRIMARY_ROWS: tl.constexpr = 0,
                    residual=None, secondary_residual=None, RESIDUAL_SCALE: tl.constexpr = 1.0,
                    SECONDARY_RAW_SLOTS: tl.constexpr = False, RESIDUAL_STRIDE: tl.constexpr = 0,
                    SECONDARY_RESIDUAL_STRIDE: tl.constexpr = 0, DONATE_RESIDUAL: tl.constexpr = False,
                    workspace_slot=None, workspace_slots=0, source_slot_stride=0,
                    prefix_source=None, decode_source=None, PREFIX_COLUMNS: tl.constexpr = 0,
                    COLUMN_MAJOR_ROWS: tl.constexpr = 0, source_pages=None, PAGE_ELEMENTS: tl.constexpr = 0,
                    SOURCE_PAGE_PAIR: tl.constexpr = False, PAGE_STRIDE: tl.constexpr = 0,
                    secondary_output=None, secondary_rows_source=None,
                    SOURCE_SPLIT_ROWS: tl.constexpr = 0):
    pid, lanes = tl.program_id(0), tl.arange(0, block)
    if COLUMN_MAJOR_ROWS:
        token = tl.full((block,), 0, tl.int32) + pid % COLUMN_MAJOR_ROWS
        column = (pid // COLUMN_MAJOR_ROWS) * block + lanes
        index = token * hidden + column
        live = column < hidden
    else:
        index = pid * block + lanes
        token, column = index // hidden, index % hidden
        live = index < total
    if workspace_slot is not None:
        target = tl.load(workspace_slot).to(tl.int64)
        live &= (target >= 0) & (target < workspace_slots)
        source += target * source_slot_stride
    if secondary_probs is not None:
        second = token >= PRIMARY_ROWS
        probability_base = tl.where(second, secondary_probs, probabilities)
        probability_start = tl.where(second, token - PRIMARY_ROWS, token) * top_k
    else:
        probability_base = probabilities
        probability_start = token * top_k
    first_rows: tl.constexpr = PRIMARY_ROWS * top_k
    if SOURCE_PAGE_PAIR:
        page_stride: tl.constexpr = PAGE_STRIDE if PAGE_STRIDE else PAGE_ELEMENTS
        first_page = tl.load(source_pages).to(tl.int64) * page_stride
        second_page = tl.load(source_pages + 1).to(tl.int64) * page_stride
    acc = tl.full((block,), 0, tl.float32)
    for i in tl.static_range(top_k):
        assignment = token * top_k + i
        if inverse is None:
            row = assignment
        elif SECONDARY_RAW_SLOTS:
            # Only the primary cohort was sorted. Secondary rows follow in raw slot order.
            sorted_row = tl.load(inverse + assignment, (live) & ~second, 0)
            row = tl.where(second, assignment, sorted_row.to(tl.int32))
        else:
            row = tl.load(inverse + assignment, live, 0)
        row64 = row.to(tl.int64)
        if SOURCE_PAGE_PAIR:
            logical = row64 * source_stride
            base = tl.where(logical < PAGE_ELEMENTS, first_page, second_page - PAGE_ELEMENTS)
            source_cell = source + base + logical + column
        elif source_pages is not None:
            source_cell = _page_row_address(source, source_pages, row64, source_stride, live,
                                            PAGE_ELEMENTS, PAGE_STRIDE) + column
        elif secondary_rows_source is not None:
            later = row64 >= SOURCE_SPLIT_ROWS
            base = tl.where(later, secondary_rows_source, source)
            local_row = tl.where(later, row64 - SOURCE_SPLIT_ROWS, row64)
            source_cell = base + local_row * source_stride + column
        elif prefix_source is not None:
            prefix = column < PREFIX_COLUMNS
            decode_row = row64 >= first_rows
            prefix_base = tl.where(decode_row, decode_source, prefix_source)
            local_row = tl.where(decode_row, row64 - first_rows, row64)
            left = prefix_base + local_row * PREFIX_COLUMNS + column
            right = source + row64 * source_stride + column - PREFIX_COLUMNS
            source_cell = tl.where(prefix, left, right)
        else:
            source_cell = source + row64 * source_stride + column
        value = tl.load(source_cell, live, 0)
        weight = tl.load(probability_base + probability_start + i, live, 0)
        acc += value.to(tl.float32) * weight.to(tl.float32)
    if residual is not None:
        # Match the FP16 tensor boundaries of combine, scale, and residual add.
        acc = acc.to(output.dtype.element_ty).to(tl.float32)
        if RESIDUAL_SCALE != 1.0:
            # Explicit rounding also prevents contraction with the residual add.
            acc = libdevice.mul_rn(acc, RESIDUAL_SCALE).to(output.dtype.element_ty).to(tl.float32)
        if secondary_residual is not None:
            residual_base = tl.where(second, secondary_residual, residual)
            stride: tl.constexpr = RESIDUAL_STRIDE if RESIDUAL_STRIDE else hidden
            second_stride: tl.constexpr = SECONDARY_RESIDUAL_STRIDE if SECONDARY_RESIDUAL_STRIDE else stride
            row = token.to(tl.int64)
            residual_offset = tl.where(second, (row - PRIMARY_ROWS) * second_stride, row * stride) + column
        else:
            residual_base = residual
            residual_offset = token.to(tl.int64) * RESIDUAL_STRIDE + column if RESIDUAL_STRIDE else index
        current = tl.load(residual_base + residual_offset, live, 0).to(tl.float32)
        acc = current + acc
        if DONATE_RESIDUAL:
            tl.store(residual_base + residual_offset, acc, live)
    if not DONATE_RESIDUAL:
        output_row = token.to(tl.int64)
        output_base = output
        if secondary_output is not None:
            second_output = token >= PRIMARY_ROWS
            output_base = tl.where(second_output, secondary_output, output)
            output_row = tl.where(second_output, output_row - PRIMARY_ROWS, output_row)
        tl.store(output_base + output_row * output_stride + column, acc, live)


@triton.jit
def _combine_token_kernel(source, inverse, probabilities, output, source_stride, output_stride,
                          hidden: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr,
                          slot_major_tokens=0):
    token = tl.program_id(0)
    columns = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.full((block,), 0, tl.float32)
    for i in tl.static_range(top_k):
        assignment = token * top_k + i
        if inverse is not None:
            row = tl.load(inverse + assignment)
        elif slot_major_tokens > 0:
            row = i * slot_major_tokens + token
        else:
            row = assignment
        value = tl.load(source + row.to(tl.int64) * source_stride + columns, columns < hidden, 0)
        prob = tl.load(probabilities + assignment)
        acc += value.to(tl.float32) * prob.to(tl.float32)
    tl.store(output + token.to(tl.int64) * output_stride + columns, acc, columns < hidden)


def swiglu(source):
    rows, doubled = source.shape
    width = doubled // 2
    out = torch.empty((rows, width), device=source.device, dtype=source.dtype)
    if out.numel():
        _swiglu_kernel[(triton.cdiv(out.numel(), 256),)](source, out, out.numel(), width, 256)
    return out


def combine(source, inverse, probabilities, out=None, *, token_tiles=False, _indexed_workspace=None,
            _indexed_lease=None):
    """Sum expert rows in assignment order; omit inverse for already ordered rows."""
    tokens, top_k = probabilities.shape
    hidden = source.shape[1]
    if out is None:
        out = torch.empty((tokens, hidden), device=source.device, dtype=source.dtype)
    if _indexed_workspace is None:
        workspace = None, 0, 0
    else:
        workspace = _indexed_workspace
        slot, slots, stride = workspace
        _check_indexed_workspace(slot, slots, (source, stride), lease=_indexed_lease)
    if out.numel() and token_tiles and _indexed_workspace is None and triton.cdiv(hidden, 256) <= 65535:
        _combine_token_kernel[(tokens, triton.cdiv(hidden, 256))](
            source, inverse, probabilities, out, source.stride(0), out.stride(0), hidden, top_k, 256,
        )
    elif out.numel():
        _combine_kernel[(triton.cdiv(out.numel(), 256),)](
            source, inverse, probabilities, out, out.numel(), source.stride(0), out.stride(0),
            hidden, top_k, 256, workspace_slot=workspace[0], workspace_slots=workspace[1],
            source_slot_stride=workspace[2],
        )
    return out


def _chunked_down(activated, down, route, probabilities, width, config, scales, int4_group, *, token_tiles=False):
    hidden = down.shape[2]
    out = activated.new_empty((probabilities.shape[0], hidden))
    scratch = activated.new_empty((activated.shape[0], min(width, hidden)))
    for start in range(0, hidden, width):
        end = min(start + width, hidden)
        pending = scratch[:, :end - start]
        grouped_gemm_direct(activated, down[..., start:end], route.offsets, out=pending, config=config,
                            weight_scales=None if scales is None else scales[..., start:end],
                            int4_group=int4_group)
        combine(pending, route.inverse, probabilities, out=out[:, start:end], token_tiles=token_tiles)
    return out


@torch.no_grad()
def moe_forward(a, gate_up, down, expert_ids, probabilities, *, route=None, config=None,
                scheduler="direct", fused_swiglu=False, down_config=None, fused_combine=False,
                route_kernel_sort=False, weight_scales=None, int4_group=0, combine_chunk_cols=None,
                auto_int8_tiles=False, activation_int8=False, single_token_gemv=False, down_int4_group=None, int4_up_scale_after_dot=False):
    """Return one output row per token, with FP32 weighted accumulation.

    Weights are [experts, hidden, 2*intermediate] and
    [experts, intermediate, hidden]. Expert IDs must be in range. A supplied
    route must have been prepared for the same IDs. Supports up to 1,024 experts
    and 16 assignments per token. Routing probabilities are
    applied after the down projection, and may be FP16, BF16, or FP32.
    Set fused_swiglu to compute the activation inside the gate/up projection.
    Set down_config to tune the second projection independently of config.
    Set fused_combine to accumulate directly in the down projection using FP32
    atomics. Deterministic mode uses the separate ordered reduction.
    Set route_kernel_sort to use single-kernel routing for up to 512 assignments.
    Pass per-output scales for INT8 gate/up and down weights with direct scheduling.
    For packed INT4 weights, set int4_group and pass group-wise FP32 scales.
    Override down_int4_group to configure down independently. A value of 0
    selects INT8 weights with per-output scales when weight_scales is supplied.
    Set combine_chunk_cols to bound the ordered combine workspace by output columns.
    Set auto_int8_tiles to select tested W8A16 tiles for FP16 activations
    where no tiles are supplied.
    Set int4_up_scale_after_dot to apply the gate/up scales after each group dot.
    This experimental path requires one INT4 group per gate/up K tile.
    Set activation_int8 to quantize rows dynamically and use INT8 dot products.
    Set single_token_gemv=True for the W8A16 reduction kernel or "ordered"
    to reuse grouped GEMM accumulation in the one-token path.
    """
    if (a.ndim != 2 or gate_up.ndim != 3 or down.ndim != 3
            or expert_ids.ndim != 2 or expert_ids.shape != probabilities.shape
            or expert_ids.shape[0] != a.shape[0] or not 1 <= expert_ids.shape[1] <= 16
            or gate_up.shape[0] != down.shape[0] or gate_up.shape[2] % 2
            or down.shape[2] != a.shape[1]
            or min(a.shape[1], down.shape[1], down.shape[0]) == 0 or down.shape[0] > 1024
            or a.dtype not in (torch.float16, torch.bfloat16)
            or probabilities.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not a.is_cuda or any(t.device != a.device for t in (gate_up, down, expert_ids, probabilities))):
        raise ValueError("Incompatible CUDA MoE tensors")
    if single_token_gemv is not False and single_token_gemv is not True and single_token_gemv != "ordered":
        raise ValueError('single_token_gemv must be False, True, or "ordered"')
    hidden, intermediate = a.shape[1], gate_up.shape[2] // 2
    down_int4_group = int4_group if down_int4_group is None else down_int4_group
    has_int4 = bool(int4_group or down_int4_group)
    expected_up = triton.cdiv(hidden, 2) if int4_group else hidden
    expected_down = triton.cdiv(intermediate, 2) if down_int4_group else intermediate
    if not intermediate or gate_up.shape[1] != expected_up or down.shape[1] != expected_down:
        raise ValueError("Incompatible expert projection dimensions")
    if scheduler not in ("direct", "mapped-down"):
        raise ValueError("Expected direct or mapped-down scheduling")
    if has_int4 and weight_scales is None:
        raise ValueError("INT4 mode requires group scales")
    if activation_int8 and (weight_scales is None or has_int4 or fused_combine or combine_chunk_cols is not None):
        raise ValueError("W8A8 requires INT8 weights and the full ordered output combination")
    if weight_scales is not None and (scheduler != "direct" or len(weight_scales) != 2
                                      or any(scale is None for scale in weight_scales)):
        raise ValueError("Quantized mode requires direct scheduling and two scale tensors")
    scale_up, scale_down = (None, None) if weight_scales is None else weight_scales
    if combine_chunk_cols is not None and (
            not isinstance(combine_chunk_cols, int) or combine_chunk_cols < 1 or fused_combine
            or scheduler != "direct"):
        raise ValueError("Chunked combine requires a positive width and direct ordered scheduling")
    fused_combine = fused_combine and not torch.are_deterministic_algorithms_enabled()
    if fused_combine and scheduler != "direct":
        raise ValueError("Fused combine requires direct scheduling")
    if (auto_int8_tiles and not activation_int8 and a.shape[0] and a.dtype == torch.float16
            and weight_scales is not None and not has_int4
            and config is None and down_config is None and fused_swiglu
            and not fused_combine and combine_chunk_cols is None):
        config = select_int8_tile(torch.cuda.get_device_name(a.device), a.shape[0],
                                  gate_up.shape[0], hidden, intermediate, expert_ids.shape[1])
    with torch.cuda.device(a.device):
        if (single_token_gemv and a.shape[0] == 1 and weight_scales is not None
                and not activation_int8 and not has_int4 and not fused_combine
                and combine_chunk_cols is None and fused_swiglu and route is None
                and config is None and down_config is None
                # Keep the whole-K reduction tile bounded; grouped GEMM tiles K.
                and (single_token_gemv == "ordered" or max(hidden, intermediate) <= 4096)
                and expert_ids.dtype in (torch.int32, torch.int64)
                and gate_up.dtype == down.dtype == torch.int8
                and all(scale.device == a.device and scale.dtype == torch.float32
                        and scale.shape == (weight.shape[0], weight.shape[2])
                        and scale.stride(1) == 1
                        for scale, weight in zip(weight_scales, (gate_up, down)))):
            from src.granite_decode_gemv import single_token

            return single_token(a, gate_up, down, weight_scales, expert_ids, probabilities,
                                ordered=single_token_gemv == "ordered")
        if route is None:
            route = prepare_route(expert_ids, gate_up.shape[0], keep_assignments=fused_combine,
                                  kernel_sort=route_kernel_sort)
        if route.tokens is None or (route.inverse is None and not fused_combine):
            raise ValueError("This forward path needs token gathers and an inverse map for ordered combine")
        if fused_combine and route.assignments is None:
            raise ValueError("Prepare the route with keep_assignments=True for fused combine")
        first_input, first_scales = quantize_activation_rows(a) if activation_int8 else (a, None)
        first = grouped_gemm_direct(first_input, gate_up, route.offsets, config=config, token_ids=route.tokens,
                                    swiglu=fused_swiglu, weight_scales=scale_up, int4_group=int4_group,
                                    activation_scales=first_scales, activation_dtype=a.dtype,
                                    int4_scale_after_dot=int4_up_scale_after_dot)
        del first_input, first_scales
        activated = first if fused_swiglu else swiglu(first)
        del first
        config_down = config if down_config is None else down_config
        probabilities = probabilities.contiguous()
        if combine_chunk_cols is not None and combine_chunk_cols < hidden:
            return _chunked_down(activated, down, route, probabilities, combine_chunk_cols,
                                 config_down, scale_down, down_int4_group)
        if fused_combine:
            accum = torch.zeros(a.shape, device=a.device, dtype=torch.float32)
            grouped_gemm_direct(activated, down, route.offsets, out=accum, config=config_down,
                                combine_assignments=route.assignments, combine_weights=probabilities,
                                weight_scales=scale_down, int4_group=down_int4_group)
            del activated
            return accum.to(a.dtype)
        if scheduler == "direct":
            second_input, second_scales = quantize_activation_rows(activated) if activation_int8 else (activated, None)
            del activated
            second = grouped_gemm_direct(second_input, down, route.offsets, config=config_down,
                                         weight_scales=scale_down, int4_group=down_int4_group,
                                         activation_scales=second_scales, activation_dtype=a.dtype)
            del second_input, second_scales
        else:
            second = grouped_gemm_mapped(activated, down, route.offsets, config=config_down)
            del activated
        return combine(second, route.inverse, probabilities)
