"""FP16 tiny-batch experts that dispatch and combine directly in top-k order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.claude_grouped_gemm.grouped_gemm import _gemm_tile
from src.moe_forward import _combine_kernel, combine


@triton.jit
def _select_bit(word, rank):
    # PTX fns uses one-based counts from the starting position.
    return tl.inline_asm_elementwise(
        "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
        args=(word, rank + 1), dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _load_ids(ids, secondary, slots, valid, PRIMARY_ASSIGNMENTS: tl.constexpr):
    if secondary is not None:
        second = slots >= PRIMARY_ASSIGNMENTS
        base = tl.where(second, secondary, ids)
        local_slots = tl.where(second, slots - PRIMARY_ASSIGNMENTS, slots)
        return tl.load(base + local_slots, valid, -1)
    return tl.load(ids + slots, valid, -1)


@triton.jit
def _slot_project(a, b, out, ids, hidden, reduction, stride_am, stride_ak,
                  stride_be, stride_bk, stride_bn, TOP_K: tl.constexpr, BLOCK_M: tl.constexpr,
                  SWIGLU: tl.constexpr, secondary_a, secondary_ids, PRIMARY_ROWS: tl.constexpr):
    assignment = tl.program_id(0)
    expert = _load_ids(ids, secondary_ids, assignment, True, PRIMARY_ROWS * TOP_K).to(tl.int32)
    row_start = assignment
    if SWIGLU:
        row_start = 0
        token = assignment // TOP_K
        if secondary_a is not None:
            second = token >= PRIMARY_ROWS
            a = tl.where(second, secondary_a, a)
            token = tl.where(second, token - PRIMARY_ROWS, token)
        a += token.to(tl.int64) * stride_am
        out += assignment.to(tl.int64) * hidden
    _gemm_tile(a, b, out, expert, row_start, row_start + 1, tl.program_id(1), hidden, reduction,
               stride_am, stride_ak, stride_be, stride_bk, stride_bn, hidden, 1,
               BLOCK_M, 128, 32, SWIGLU=SWIGLU)


@triton.jit(do_not_specialize=("cohort_boundary",), do_not_specialize_on_alignment=("cohort_boundary",))
def _expert_project(a, b, out, ids, hidden, reduction, stride_am, stride_ak,
                    stride_be, stride_bk, stride_bn, cohort_boundary, ASSIGNMENTS: tl.constexpr,
                    TOP_K: tl.constexpr, BLOCK_M: tl.constexpr, SWIGLU: tl.constexpr,
                    SLOT_OWNER: tl.constexpr, PARTITION_COHORTS: tl.constexpr,
                    secondary_a, secondary_ids, PRIMARY_ROWS: tl.constexpr):
    owner = tl.program_id(0)
    expert = _load_ids(ids, secondary_ids, owner, True, PRIMARY_ROWS * TOP_K).to(tl.int32) if SLOT_OWNER else owner
    slots = tl.arange(0, triton.next_power_of_2(ASSIGNMENTS))
    selected = _load_ids(ids, secondary_ids, slots, slots < ASSIGNMENTS, PRIMARY_ROWS * TOP_K) == expert
    if PARTITION_COHORTS:
        selected = selected & ((slots < cohort_boundary) == (owner < cohort_boundary))
    bits = tl.where(selected, tl.full(slots.shape, 1, tl.uint32) << (slots % 32), 0).to(tl.uint32)
    lo = tl.sum(tl.where(slots < 32, bits, 0)).to(tl.uint32)
    lo_count = libdevice.popc(lo.to(tl.int32))
    if ASSIGNMENTS > 32:
        hi = tl.sum(tl.where(slots >= 32, bits, 0)).to(tl.uint32)
        count = lo_count + libdevice.popc(hi.to(tl.int32))
    else:
        count = lo_count
    enabled = count > 0
    if SLOT_OWNER:
        enabled = enabled & (owner == tl.min(tl.where(selected, slots, ASSIGNMENTS)))
    if enabled:
        rank = tl.arange(0, BLOCK_M)
        if ASSIGNMENTS > 32:
            rows = tl.where(rank < lo_count, _select_bit(lo, rank), 32 + _select_bit(hi, rank - lo_count))
        else:
            rows = _select_bit(lo, rank)
        _gemm_tile(a, b, out, expert, 0, count, tl.program_id(1), hidden, reduction,
                   stride_am, stride_ak, stride_be, stride_bk, stride_bn, hidden, 1,
                   BLOCK_M, 128, 32, SWIGLU=SWIGLU, assignment_rows=rows,
                   ASSIGNMENT_TOP_K=TOP_K, secondary_a=secondary_a, PRIMARY_ROWS=PRIMARY_ROWS)


def project(a, weights, ids, block_m, *, swiglu, method, cohort_rows=None, secondary_a=None, secondary_ids=None):
    reduction, columns = weights.shape[1:]
    columns = columns // 2 if swiglu else columns
    assignments = ids.numel() + (secondary_ids.numel() if secondary_ids is not None else 0)
    primary_rows = ids.shape[0] if secondary_ids is not None else 0
    out = a.new_empty((assignments, columns))
    kernel_args = (a, weights, out, ids, columns, reduction, *a.stride(), *weights.stride())
    ntiles = triton.cdiv(columns, 128)
    if method != "direct_slots":
        slot_owner = method == "first_slot"
        _expert_project[(assignments if slot_owner else weights.shape[0], ntiles)](
            *kernel_args, 0 if cohort_rows is None else cohort_rows * ids.shape[1],
            assignments, ids.shape[1], block_m, swiglu, slot_owner, cohort_rows is not None,
            secondary_a, secondary_ids, primary_rows, num_warps=4, num_stages=3,
        )
    else:
        _slot_project[(assignments, ntiles)](
            *kernel_args, ids.shape[1], block_m, swiglu, secondary_a, secondary_ids, primary_rows,
            num_warps=4, num_stages=3,
        )
    return out


def _valid_cohort(a, ids, probs, *, allow_empty=False):
    return (a.ndim == ids.ndim == 2 and a.is_cuda and a.dtype == torch.float16
            and a.is_contiguous() and ids.is_contiguous() and ids.shape[0] == a.shape[0]
            and (0 if allow_empty else 1) <= a.shape[0] <= 8 and 1 <= ids.shape[1] <= 8
            and ids.shape == probs.shape
            and ids.dtype in (torch.int32, torch.int64)
            and probs.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and ids.device == probs.device == a.device)


_SLOT_METHODS = frozenset(("direct_slots", "expert_scan", "first_slot"))


def _dispatch_pair(method):
    if isinstance(method, str):
        if method in _SLOT_METHODS:
            return method, method
        first, separator, second = method.partition("+")
        if separator and first in _SLOT_METHODS and second in _SLOT_METHODS:
            return first, second
    raise ValueError("Expected a supported FC1 and FC2 slot dispatch")


def _valid_projection(a, up, down, block_m):
    return (up.device == down.device == a.device
            and up.ndim == down.ndim == 3 and up.dtype == down.dtype == a.dtype
            and min(down.shape) > 0 and a.shape[1] == down.shape[2]
            and up.shape == (down.shape[0], a.shape[1], 2 * down.shape[1])
            and block_m in (16, 32, 64))


def _valid_residual(residual, activation):
    return (residual.shape == activation.shape and residual.device == activation.device
            and residual.dtype == activation.dtype and residual.is_contiguous())


def _combine_slots(projected, probs, *, secondary_probs=None, residual=None,
                   secondary_residual=None, residual_scale=1.0):
    tokens, top_k = probs.shape
    rows = tokens if secondary_probs is None else tokens + secondary_probs.shape[0]
    hidden = projected.shape[1]
    out = projected.new_empty((rows, hidden))
    _combine_kernel[(triton.cdiv(out.numel(), 256),)](
        projected, None, probs, out, out.numel(), projected.stride(0), out.stride(0),
        hidden, top_k, 256, secondary_probs=secondary_probs, PRIMARY_ROWS=tokens,
        residual=residual, secondary_residual=secondary_residual, RESIDUAL_SCALE=residual_scale,
    )
    return out


@torch.no_grad()
def decode_slots(a, ids, probs, weights, block_m, *, method, donate=False, cohort_rows=None,
                 residual=None, residual_scale=1.0):
    """Compute up to eight tokens with unique, in-range HF top-k IDs per token.

    A donated input must be private, at its last use, and otherwise unobserved.
    For first_slot, cohort_rows can restrict expert sharing to either side of
    a row boundary. Passing the full batch keeps every row in the same cohort.
    A plus-separated pair selects distinct FC1 and FC2 dispatches with the same slot order.
    A residual input makes the ordered combine write the final decoder state.
    """
    up, down = weights
    first, second = _dispatch_pair(method)
    if not (_valid_cohort(a, ids, probs) and _valid_projection(a, up, down, block_m)):
        raise ValueError("Expected up to eight FP16 tokens with up to eight top-k assignments")
    if cohort_rows is not None and (first != "first_slot" or second != "first_slot"
                                    or not 1 <= cohort_rows <= a.shape[0]):
        raise ValueError("Expected a valid first_slot cohort boundary")
    if donate and (a.requires_grad or not torch.is_inference_mode_enabled()):
        raise ValueError("Input donation requires inference mode and an input without gradients")
    if residual is not None and (donate or not _valid_residual(residual, a)):
        raise ValueError("Residual combine requires a contiguous FP16 residual and a fresh output")
    with torch.cuda.device(a.device):
        activation = project(a, up, ids, block_m, swiglu=True, method=first, cohort_rows=cohort_rows)
        projected = project(activation, down, ids, block_m, swiglu=False, method=second, cohort_rows=cohort_rows)
        del activation
        probs = probs.contiguous()
        if residual is not None:
            return _combine_slots(projected, probs, residual=residual, residual_scale=residual_scale)
        return combine(projected, None, probs, out=a if donate else None)


@torch.no_grad()
def decode_slot_pair(first, second, weights, block_m, *, method, residuals=None, residual_scale=1.0):
    """Read two contiguous cohorts directly while keeping original top-k assignments."""
    a, ids, probs = first
    a2, ids2, probs2 = second
    up, down = weights
    up_method, down_method = _dispatch_pair(method)
    if not (_valid_cohort(a, ids, probs) and _valid_cohort(a2, ids2, probs2)
            and _valid_projection(a, up, down, block_m)
            and a.shape[0] + a2.shape[0] <= 8 and a.device == a2.device
            and a.shape[1] == a2.shape[1] and a.stride() == a2.stride()
            and ids.shape[1] == ids2.shape[1] and ids.dtype == ids2.dtype
            and probs.dtype == probs2.dtype and probs.is_contiguous() and probs2.is_contiguous()):
        raise ValueError("Expected two nonempty contiguous FP16 cohorts with matched hidden and top-k widths")
    residual, residual2 = (None, None) if residuals is None else residuals
    if residuals is not None and not (_valid_residual(residual, a) and _valid_residual(residual2, a2)):
        raise ValueError("Expected a contiguous FP16 residual for each cohort")
    with torch.cuda.device(a.device):
        activation = project(a, up, ids, block_m, swiglu=True, method=up_method, secondary_a=a2, secondary_ids=ids2)
        projected = project(activation, down, ids, block_m, swiglu=False, method=down_method, secondary_ids=ids2)
        del activation
        return _combine_slots(projected, probs, secondary_probs=probs2, residual=residual,
                              secondary_residual=residual2, residual_scale=residual_scale)
