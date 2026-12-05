"""FP16 tiny-batch experts that dispatch and combine directly in top-k order."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.claude_grouped_gemm.grouped_gemm import _gemm_tile
from moe_forward import combine


@triton.jit
def _select_bit(word, rank):
    # PTX fns uses one-based counts from the starting position.
    return tl.inline_asm_elementwise(
        "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
        args=(word, rank + 1), dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _slot_project(a, b, out, ids, hidden, reduction, stride_am, stride_ak,
                  stride_be, stride_bk, stride_bn, TOP_K: tl.constexpr, BLOCK_M: tl.constexpr,
                  SWIGLU: tl.constexpr):
    assignment = tl.program_id(0)
    expert = tl.load(ids + assignment).to(tl.int32)
    row_start = assignment
    if SWIGLU:
        row_start = 0
        a += (assignment // TOP_K).to(tl.int64) * stride_am
        out += assignment.to(tl.int64) * hidden
    _gemm_tile(a, b, out, expert, row_start, row_start + 1, tl.program_id(1), hidden, reduction,
               stride_am, stride_ak, stride_be, stride_bk, stride_bn, hidden, 1,
               BLOCK_M, 128, 32, SWIGLU=SWIGLU)


@triton.jit
def _expert_project(a, b, out, ids, hidden, reduction, stride_am, stride_ak,
                    stride_be, stride_bk, stride_bn, ASSIGNMENTS: tl.constexpr, TOP_K: tl.constexpr,
                    BLOCK_M: tl.constexpr, SWIGLU: tl.constexpr, SLOT_OWNER: tl.constexpr):
    owner = tl.program_id(0)
    expert = tl.load(ids + owner).to(tl.int32) if SLOT_OWNER else owner
    slots = tl.arange(0, triton.next_power_of_2(ASSIGNMENTS))
    selected = tl.load(ids + slots, slots < ASSIGNMENTS, -1) == expert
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
                   ASSIGNMENT_TOP_K=TOP_K)


def project(a, weights, ids, block_m, *, swiglu, method):
    reduction, columns = weights.shape[1:]
    columns = columns // 2 if swiglu else columns
    assignments = ids.numel()
    out = a.new_empty((assignments, columns))
    kernel_args = (a, weights, out, ids, columns, reduction, *a.stride(), *weights.stride())
    ntiles = triton.cdiv(columns, 128)
    if method != "direct_slots":
        slot_owner = method == "first_slot"
        _expert_project[(assignments if slot_owner else weights.shape[0], ntiles)](
            *kernel_args, assignments, ids.shape[1], block_m, swiglu, slot_owner, num_warps=4, num_stages=3,
        )
    else:
        _slot_project[(assignments, ntiles)](
            *kernel_args, ids.shape[1], block_m, swiglu, num_warps=4, num_stages=3,
        )
    return out


@torch.no_grad()
def decode_slots(a, ids, probs, weights, block_m, *, method, donate=False):
    """Compute up to eight tokens with unique, in-range HF top-k IDs per token.

    A donated input must be private, at its last use, and otherwise unobserved.
    """
    up, down = weights
    if not (a.ndim == ids.ndim == 2 and a.is_cuda and a.dtype == torch.float16
            and a.is_contiguous() and ids.is_contiguous() and ids.shape[0] == a.shape[0]
            and 1 <= a.shape[0] <= 8 and 1 <= ids.shape[1] <= 8 and ids.shape == probs.shape
            and ids.dtype in (torch.int32, torch.int64)
            and probs.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and all(t.device == a.device for t in (ids, probs, up, down))
            and up.ndim == down.ndim == 3 and up.dtype == down.dtype == a.dtype
            and min(down.shape) > 0 and a.shape[1] == down.shape[2]
            and up.shape == (down.shape[0], a.shape[1], 2 * down.shape[1])
            and block_m in (16, 32, 64) and method in ("direct_slots", "expert_scan", "first_slot")):
        raise ValueError("Expected up to eight FP16 tokens with up to eight top-k assignments")
    if donate and (a.requires_grad or not torch.is_inference_mode_enabled()):
        raise ValueError("Input donation requires inference mode and an input without gradients")
    with torch.cuda.device(a.device):
        activation = project(a, up, ids, block_m, swiglu=True, method=method)
        projected = project(activation, down, ids, block_m, swiglu=False, method=method)
        del activation
        return combine(projected, None, probs.contiguous(), out=a if donate else None)
