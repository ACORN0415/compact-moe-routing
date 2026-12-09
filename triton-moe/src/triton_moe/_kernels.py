"""Triton kernels of the fused MoE experts layer.

Everything here works on tensors that are already validated by
``triton_moe.experts``; the functions do not check their arguments. Rows are
the (token, slot) assignments sorted by expert: expert ``e`` owns rows
``offsets[e - 1]:offsets[e]``.

  prepare_route        expert order, per-expert row ends and the inverse map
  grouped_gemm         one grouped GEMM over all experts, optionally with the
                       token gather and SwiGLU fused in
  combine              probability-weighted sum of each token's rows (FP32)
  grouped_weight_grad  per-expert dY^T X
  combine_backward     gradients of the combine
  swiglu_from_projected, swiglu_backward
                       SwiGLU and its derivative on stored pre-activations

No kernel reads routing data on the host, uses atomics, or writes a location
that another program of the same launch reads.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

# Tile sizes and launch options of every kernel, by call site. BASE_TUNING holds
# the values chosen on an RTX 3080 (SM86); they are used on every device that
# has no entry in DEVICE_TUNING. An entry there replaces whole sites for one
# compute capability and was measured on that device only.
#
#   route               up to kernel_sort_rows rows one program sorts the whole route
#   gemm_fused          forward first GEMM, token gather and SwiGLU fused, weights read as a transposed view
#   gemm_projected      the same GEMM without SwiGLU (keep="projected", and backward's recomputation)
#   gemm_down           second forward GEMM, transposed view
#   gemm_grad_down      backward dY @ down on the weights as stored, (experts, out, in)
#   gemm_grad_gate_up   backward dY @ gate_up, likewise
_GEMM = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
_WEIGHT_GRAD = dict(BLOCK_M=32, BLOCK_N=128, BLOCK_K=128, num_warps=4, num_stages=3)
BASE_TUNING = dict(
    route=dict(kernel_sort_rows=512),
    gemm_fused=_GEMM, gemm_projected=_GEMM, gemm_down=_GEMM, gemm_grad_down=_GEMM, gemm_grad_gate_up=_GEMM,
    weight_grad_down=_WEIGHT_GRAD, weight_grad_gate_up=_WEIGHT_GRAD,
    combine=dict(block=256, num_warps=4),
    combine_backward=dict(BLOCK=256, num_warps=4),
    swiglu=dict(BLOCK=1024, num_warps=4),
)
DEVICE_TUNING = {  # (major, minor) compute capability -> {site: options}
    # RTX 4090, benchmarks/out/20261209_1655. The fused GEMM is the large one: with BLOCK_K=32 it read
    # cold weights 1.7 times slower than the same GEMM without SwiGLU.
    (8, 9): dict(
        route=dict(kernel_sort_rows=4096),
        gemm_fused=dict(_GEMM, BLOCK_N=64, BLOCK_K=64),
        gemm_grad_down=dict(_GEMM, BLOCK_N=64, BLOCK_K=64, num_stages=2),
        weight_grad_down=dict(_WEIGHT_GRAD, BLOCK_M=16, BLOCK_N=64, BLOCK_K=256),
    ),
}
_tuning_cache = {}


def tuning(device):
    """The kernel options for a CUDA device: BASE_TUNING with its compute capability's overrides."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _tuning_cache:
        _tuning_cache[index] = {**BASE_TUNING, **DEVICE_TUNING.get(tuple(torch.cuda.get_device_capability(index)), {})}
    return _tuning_cache[index]


class Route(NamedTuple):
    tokens: torch.Tensor  # [rows] token of each expert-ordered row (uint16 or int32)
    offsets: torch.Tensor  # [experts] int32 inclusive cumulative row ends
    inverse: torch.Tensor  # [rows] row of assignment token * top_k + slot (uint8, uint16 or int32)


@triton.jit
def _route_small(ids, tokens, offsets, inverse, count,
                 experts: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr, expert_block: tl.constexpr):
    row = tl.arange(0, block)
    expert = tl.load(ids + row, row < count, other=experts).to(tl.int32)
    valid_expert = (expert >= 0) & (expert < experts)
    expert = tl.where(valid_expert, expert, experts)
    # The assignment index breaks ties, preserving the stable expert order.
    key = tl.sort(expert * block + row, descending=False)
    permutation = key % block
    tl.store(tokens + row, permutation // top_k, row < count)
    tl.store(inverse + permutation, row, row < count)
    counts = tl.histogram(expert, expert_block, mask=(row < count) & valid_expert)
    bounds = tl.cumsum(counts)
    e = tl.arange(0, expert_block)
    tl.store(offsets + e, bounds, e < experts)


@triton.jit
def _route_metadata(sorted_ids, permutation, tokens, offsets, inverse, count,
                    experts: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr, expert_block: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * block + tl.arange(0, block)
    assignment = tl.load(permutation + i, i < count, 0)
    tl.store(tokens + i, assignment // top_k, i < count)
    tl.store(inverse + assignment, i, i < count)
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


def _index_dtype(size, smallest):
    if smallest == torch.uint8 and size <= 256:
        return torch.uint8
    return torch.uint16 if size <= 65536 else torch.int32


def prepare_route(expert_ids, experts, tile=None):
    """Stable sort of the [tokens, top_k] assignments by expert, on the GPU.

    Index widths follow from the shapes, so nothing is read back to the host.
    """
    top_k = expert_ids.shape[1]
    count = expert_ids.numel()
    device = expert_ids.device
    tokens = torch.empty(count, device=device, dtype=_index_dtype(expert_ids.shape[0], torch.uint16))
    offsets = torch.empty(experts, device=device, dtype=torch.int32)
    inverse = torch.empty(count, device=device, dtype=_index_dtype(count, torch.uint8))
    with torch.cuda.device(device):
        if count <= (tile or tuning(device)["route"])["kernel_sort_rows"]:
            _route_small[(1,)](
                expert_ids.flatten(), tokens, offsets, inverse, count,
                experts, top_k, max(16, triton.next_power_of_2(count)), max(2, triton.next_power_of_2(experts)))
        else:
            sorted_experts, permutation = torch.sort(expert_ids.flatten(), stable=True)
            _route_metadata[(triton.cdiv(count, 256),)](
                sorted_experts, permutation, tokens, offsets, inverse, count,
                experts, top_k, 256, triton.next_power_of_2(experts))
    return Route(tokens, offsets, inverse)


@triton.jit
def _gemm_tile(a_ptr, b_ptr, c_ptr, expert, row_start, row_end, pid_n, N, K,
               stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               token_ids=None, input_rows=0, SWIGLU: tl.constexpr = False):
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    mask_m = rows < row_end
    mask_n = cols < N
    # Clamp masked rows/cols to a valid address so loads never form wild pointers.
    safe_rows = tl.where(mask_m, rows, row_start).to(tl.int64)
    if token_ids is not None:
        tokens = tl.load(token_ids + rows, mask=mask_m, other=0)
        if tokens.dtype == tl.uint8 or tokens.dtype == tl.uint16:
            tokens = tokens.to(tl.int32)
        mask_m = mask_m & (tokens >= 0) & (tokens < input_rows)
        safe_rows = tl.where(mask_m, tokens, 0).to(tl.int64)
    safe_cols = tl.where(mask_n, cols, 0).to(tl.int64)
    a_ptrs = a_ptr + safe_rows[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + expert.to(tl.int64) * stride_be + rk[:, None] * stride_bk + safe_cols[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if SWIGLU:
        up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        input_mask = rk[None, :] < k_left
        if token_ids is not None:
            input_mask = input_mask & mask_m[:, None]
        a = tl.load(a_ptrs, mask=input_mask, other=0.0)
        b = tl.load(b_ptrs, mask=rk[:, None] < k_left, other=0.0).to(a.dtype)
        acc = tl.dot(a, b, acc)  # fp16/bf16 operands, fp32 accumulation
        if SWIGLU:
            up = tl.load(b_ptrs + N * stride_bn, mask=rk[:, None] < k_left, other=0.0).to(a.dtype)
            up_acc = tl.dot(a, up, up_acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + rows.to(tl.int64)[:, None] * stride_cm + cols.to(tl.int64)[None, :] * stride_cn
    if SWIGLU:
        gate = acc.to(c_ptr.dtype.element_ty).to(tl.float32)
        activated = (gate / (1.0 + tl.exp(-gate))).to(c_ptr.dtype.element_ty).to(tl.float32)
        acc = activated * up_acc.to(c_ptr.dtype.element_ty).to(tl.float32)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=(rows[:, None] < row_end) & mask_n[None, :])


@triton.jit
def _swizzle(pid, num_slots, N, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    num_pid_n = tl.cdiv(N, BLOCK_N)
    in_group = GROUP_M * num_pid_n
    first_m = (pid // in_group) * GROUP_M
    group_size = tl.minimum(num_slots - first_m, GROUP_M)
    local = pid % in_group
    return first_m + local % group_size, local // group_size


@triton.jit
def _load_bounds(offs_ptr, expert, M):
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    start = tl.minimum(tl.maximum(start, 0), M)
    end = tl.minimum(tl.maximum(end, start), M)
    return start, end


@triton.jit
def _grouped_gemm_kernel(a_ptr, b_ptr, c_ptr, offs_ptr, M, N, K, E, num_slots,
                         stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         BLOCK_E: tl.constexpr, GROUP_M: tl.constexpr,
                         token_ids=None, input_rows=0, SWIGLU: tl.constexpr = False):
    # The grid has E + floor(M / BLOCK_M) row slots. Expert e starting at row
    # a_e owns the slots from floor(a_e / BLOCK_M) + e, always at least
    # ceil(len_e / BLOCK_M) of them; each program finds its expert from the
    # offsets and the excess slots return at once. No tile map, no host read.
    slot, pid_n = _swizzle(tl.program_id(0), num_slots, N, BLOCK_N, GROUP_M)
    e_idx = tl.arange(0, BLOCK_E)
    live = e_idx < E
    starts = tl.load(offs_ptr + e_idx - 1, mask=live & (e_idx > 0), other=0)
    starts = tl.minimum(tl.maximum(starts, 0), M)
    first_slot = starts // BLOCK_M + e_idx
    # first_slot is strictly increasing for non-decreasing offsets and
    # first_slot[0] == 0, so this is the largest e with first_slot[e] <= slot.
    expert = tl.sum((live & (first_slot <= slot)).to(tl.int32), axis=0) - 1
    own_first = tl.sum(tl.where(e_idx == expert, first_slot, 0), axis=0)
    start, end = _load_bounds(offs_ptr, expert, M)
    row_start = start + (slot - own_first) * BLOCK_M
    if row_start < end:
        _gemm_tile(a_ptr, b_ptr, c_ptr, expert, row_start, end, pid_n, N, K,
                   stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
                   BLOCK_M, BLOCK_N, BLOCK_K, token_ids, input_rows, SWIGLU)


def grouped_gemm(a, b, offsets, *, token_ids=None, swiglu=False, tile=None):
    """out[r] = a[r] @ b[e(r)] for fp16/bf16 a [M, K] and b [E, K, N] of any strides.

    With token_ids, row r reads a[token_ids[r]] and M is token_ids.numel().
    With swiglu, b's columns are [gate | up] and the result is
    silu(a @ gate) * (a @ up) with half as many columns, each factor rounded
    to the output dtype first. Rows at or beyond offsets[-1] are not written.
    """
    rows = a.shape[0] if token_ids is None else token_ids.numel()
    experts, K, columns = b.shape
    N = columns // 2 if swiglu else columns
    out = torch.empty((rows, N), device=a.device, dtype=a.dtype)
    if rows == 0 or N == 0:
        return out
    if tile is None:
        tile = tuning(a.device)["gemm_down"]
    slots = experts + rows // tile["BLOCK_M"]
    with torch.cuda.device(a.device):
        _grouped_gemm_kernel[(slots * triton.cdiv(N, tile["BLOCK_N"]),)](
            a, b, out, offsets, rows, N, K, experts, slots,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), b.stride(2), out.stride(0), out.stride(1),
            BLOCK_M=tile["BLOCK_M"], BLOCK_N=tile["BLOCK_N"], BLOCK_K=tile["BLOCK_K"],
            BLOCK_E=max(16, triton.next_power_of_2(experts)), GROUP_M=tile["GROUP_M"],
            token_ids=token_ids, input_rows=a.shape[0], SWIGLU=swiglu,
            num_warps=tile["num_warps"], num_stages=tile["num_stages"])
    return out


@triton.jit
def _combine_kernel(source, inverse, probabilities, output, source_stride, output_stride,
                    hidden: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    columns = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.full((block,), 0, tl.float32)
    for i in tl.static_range(top_k):
        assignment = token * top_k + i
        row = tl.load(inverse + assignment)
        value = tl.load(source + row.to(tl.int64) * source_stride + columns, columns < hidden, 0)
        prob = tl.load(probabilities + assignment)
        acc += value.to(tl.float32) * prob.to(tl.float32)
    tl.store(output + token.to(tl.int64) * output_stride + columns, acc, columns < hidden)


def combine(source, inverse, probabilities, tile=None):
    """out[t] = sum over slots of probabilities[t, slot] * source[inverse[t * top_k + slot]], in slot order, FP32."""
    tokens, top_k = probabilities.shape
    hidden = source.shape[1]
    out = torch.empty((tokens, hidden), device=source.device, dtype=source.dtype)
    if out.numel():
        tile = tile or tuning(source.device)["combine"]
        with torch.cuda.device(source.device):
            _combine_kernel[(tokens, triton.cdiv(hidden, tile["block"]))](
                source, inverse, probabilities, out, source.stride(0), out.stride(0), hidden, top_k, tile["block"],
                num_warps=tile["num_warps"])
    return out


@triton.jit
def _weight_grad_kernel(dy, x, tokens, offsets, out, rows, experts, columns_n, columns_k,
                        dy_stride, x_stride, out_stride_e, out_stride_n,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GATHER: tl.constexpr):
    expert = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
    start = tl.load(offsets + expert - 1, mask=expert > 0, other=0)
    end = tl.minimum(tl.load(offsets + expert), rows)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for first in range(start, end, BLOCK_M):
        row = first + tl.arange(0, BLOCK_M)
        live = row < end
        left = tl.load(dy + row[:, None].to(tl.int64) * dy_stride + n[None, :],
                       mask=live[:, None] & (n[None, :] < columns_n), other=0.0)
        if GATHER:
            source = tl.load(tokens + row, mask=live, other=0).to(tl.int64)
        else:
            source = row.to(tl.int64)
        right = tl.load(x + source[:, None] * x_stride + k[None, :],
                        mask=live[:, None] & (k[None, :] < columns_k), other=0.0)
        acc = tl.dot(tl.trans(left), right, acc)
    target = out + expert.to(tl.int64) * out_stride_e + n[:, None].to(tl.int64) * out_stride_n + k[None, :]
    tl.store(target, acc.to(out.dtype.element_ty), mask=(n[:, None] < columns_n) & (k[None, :] < columns_k))


def grouped_weight_grad(dy, x, offsets, token_ids=None, tile=None):
    """G[e] = dy[rows of e]^T @ x[rows of e] as (experts, dy columns, x columns), FP32 accumulation.

    With token_ids, row r of x is x[token_ids[r]]. Experts without rows get zeros.
    """
    rows, columns_n = dy.shape
    columns_k = x.shape[1]
    experts = offsets.numel()
    out = torch.empty((experts, columns_n, columns_k), device=dy.device, dtype=dy.dtype)
    if out.numel():
        tile = tile or tuning(dy.device)["weight_grad_down"]
        with torch.cuda.device(dy.device):
            _weight_grad_kernel[(experts, triton.cdiv(columns_n, tile["BLOCK_N"]), triton.cdiv(columns_k, tile["BLOCK_K"]))](
                dy, x, token_ids, offsets, out, rows, experts, columns_n, columns_k,
                dy.stride(0), x.stride(0), out.stride(0), out.stride(1),
                BLOCK_M=tile["BLOCK_M"], BLOCK_N=tile["BLOCK_N"], BLOCK_K=tile["BLOCK_K"], GATHER=token_ids is not None,
                num_warps=tile["num_warps"], num_stages=tile["num_stages"])
    return out


@triton.jit
def _combine_backward_kernel(grad_output, expert_output, inverse, probabilities, grad_expert, grad_probabilities,
                             grad_stride, expert_stride, hidden,
                             TOP_K: tl.constexpr, BLOCK: tl.constexpr, PROBABILITY_GRADIENT: tl.constexpr):
    """One token: grad_expert[row] = p * grad_output[token], grad_p = <expert_output[row], grad_output[token]>."""
    token = tl.program_id(0)
    for slot in tl.static_range(TOP_K):
        row = tl.load(inverse + token * TOP_K + slot).to(tl.int64)
        weight = tl.load(probabilities + token * TOP_K + slot).to(tl.float32)
        dot = tl.zeros((BLOCK,), dtype=tl.float32)
        for first in range(0, hidden, BLOCK):
            columns = first + tl.arange(0, BLOCK)
            live = columns < hidden
            grad = tl.load(grad_output + token.to(tl.int64) * grad_stride + columns, mask=live, other=0.0).to(tl.float32)
            tl.store(grad_expert + row * expert_stride + columns, (grad * weight).to(grad_expert.dtype.element_ty), mask=live)
            if PROBABILITY_GRADIENT:
                dot += grad * tl.load(expert_output + row * expert_stride + columns, mask=live, other=0.0).to(tl.float32)
        if PROBABILITY_GRADIENT:
            tl.store(grad_probabilities + token * TOP_K + slot, tl.sum(dot, axis=0).to(grad_probabilities.dtype.element_ty))


def combine_backward(grad_output, expert_output, inverse, probabilities, probability_gradient=True, tile=None):
    """Gradients of combine: (rows, hidden) for the expert output and (tokens, top_k) for the weights."""
    tokens, top_k = probabilities.shape
    grad_expert = torch.empty_like(expert_output)
    grad_probabilities = torch.empty_like(probabilities) if probability_gradient else None
    if grad_expert.numel():
        tile = tile or tuning(grad_output.device)["combine_backward"]
        with torch.cuda.device(grad_output.device):
            _combine_backward_kernel[(tokens,)](
                grad_output, expert_output, inverse, probabilities, grad_expert, grad_probabilities,
                grad_output.stride(0), expert_output.stride(0), expert_output.shape[1],
                TOP_K=top_k, BLOCK=tile["BLOCK"], PROBABILITY_GRADIENT=probability_gradient, num_warps=tile["num_warps"])
    return grad_expert, grad_probabilities


@triton.jit
def _swiglu_kernel(projected, grad_activated, grad_projected, activated, total,
                   WIDTH: tl.constexpr, BLOCK: tl.constexpr, STORE_ACTIVATED: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < total
    row, column = (index // WIDTH).to(tl.int64), index % WIDTH
    gate = tl.load(projected + row * (2 * WIDTH) + column, mask=live, other=0.0).to(tl.float32)
    up = tl.load(projected + row * (2 * WIDTH) + WIDTH + column, mask=live, other=0.0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    silu = (gate * sigmoid).to(projected.dtype.element_ty).to(tl.float32)
    if STORE_ACTIVATED:
        tl.store(activated + index, (silu * up).to(activated.dtype.element_ty), mask=live)
    else:
        grad = tl.load(grad_activated + index, mask=live, other=0.0).to(tl.float32)
        out_type = grad_projected.dtype.element_ty
        tl.store(grad_projected + row * (2 * WIDTH) + column,
                 (grad * up * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(out_type), mask=live)
        tl.store(grad_projected + row * (2 * WIDTH) + WIDTH + column, (grad * silu).to(out_type), mask=live)


def swiglu_from_projected(projected, tile=None):
    """silu(gate) * up from contiguous (rows, 2 * width) pre-activations."""
    rows, doubled = projected.shape
    activated = torch.empty((rows, doubled // 2), device=projected.device, dtype=projected.dtype)
    if activated.numel():
        tile = tile or tuning(projected.device)["swiglu"]
        with torch.cuda.device(projected.device):
            _swiglu_kernel[(triton.cdiv(activated.numel(), tile["BLOCK"]),)](
                projected, None, None, activated, activated.numel(), WIDTH=doubled // 2, BLOCK=tile["BLOCK"],
                STORE_ACTIVATED=True, num_warps=tile["num_warps"])
    return activated


def swiglu_backward(projected, grad_activated, tile=None):
    """Gradient of silu(gate) * up with respect to contiguous (rows, 2 * width) pre-activations."""
    grad_projected = torch.empty_like(projected)
    if grad_projected.numel():
        tile = tile or tuning(projected.device)["swiglu"]
        with torch.cuda.device(projected.device):
            _swiglu_kernel[(triton.cdiv(grad_activated.numel(), tile["BLOCK"]),)](
                projected, grad_activated, grad_projected, None, grad_activated.numel(),
                WIDTH=grad_activated.shape[1], BLOCK=tile["BLOCK"], STORE_ACTIVATED=False, num_warps=tile["num_warps"])
    return grad_projected
