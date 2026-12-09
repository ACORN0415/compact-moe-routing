"""A trainable fused MoE experts layer in Triton: forward and backward.

Forward is the layer of section 56 with stored maps: the FC1 gather and SwiGLU
fused into the first grouped GEMM, a second grouped GEMM and the fused
slot-order combine. By default it keeps two activations for backward, the
SwiGLU output (rows, intermediate) and the expert output (rows, hidden); the
gathered input and the gate/up pre-activations are never stored, and
FusedExperts' keep argument drops the other two as well. Backward recomputes
the pre-activations with one more grouped GEMM and uses

  grouped_weight_grad   per-expert dY^T X, a new kernel (FP32 accumulation)
  grouped_gemm_direct   dY W for the input gradients; with weights stored as
                        (experts, out, in) this reads them without a transpose
  combine               with unit weights, the scatter back to tokens
  combine_backward      the expert-output and probability gradients, one launch
  swiglu_backward       the SwiGLU derivative on the recomputed pre-activations

Weights are in transformers' layout, (experts, out, in). The forward GEMMs
read them through a transposed view; nothing is copied.

This file is the code the recorded benchmarks ran and stays as it is. To use
the layer elsewhere, install triton-moe/ from the repository root: the same
kernels without the research switches, with input checks and tests.
triton-moe/tests/test_legacy_equivalence.py holds the two to the same bits.
"""

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from moe_forward import combine, prepare_route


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


def grouped_weight_grad(dy, x, offsets, token_ids=None, block_m=32, block_n=128, block_k=128):
    """Return G[e] = dy[rows of e]^T @ x[rows of e] as (experts, dy columns, x columns).

    With token_ids, row r of x is x[token_ids[r]].
    """
    rows, columns_n = dy.shape
    columns_k = x.shape[1]
    experts = offsets.numel()
    out = torch.empty((experts, columns_n, columns_k), device=dy.device, dtype=dy.dtype)
    if out.numel():
        with torch.cuda.device(dy.device):
            _weight_grad_kernel[(experts, triton.cdiv(columns_n, block_n), triton.cdiv(columns_k, block_k))](
                dy, x, token_ids, offsets, out, rows, experts, columns_n, columns_k,
                dy.stride(0), x.stride(0), out.stride(0), out.stride(1),
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GATHER=token_ids is not None)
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


def combine_backward(grad_output, expert_output, inverse, probabilities, probability_gradient=True):
    """Gradients of the weighted combine: (rows, hidden) for the expert output and (tokens, top_k) for the weights."""
    tokens, top_k = probabilities.shape
    grad_expert = torch.empty_like(expert_output)
    grad_probabilities = torch.empty_like(probabilities) if probability_gradient else None
    if grad_expert.numel():
        with torch.cuda.device(grad_output.device):
            _combine_backward_kernel[(tokens,)](
                grad_output, expert_output, inverse, probabilities, grad_expert, grad_probabilities,
                grad_output.stride(0), expert_output.stride(0), expert_output.shape[1],
                TOP_K=top_k, BLOCK=256, PROBABILITY_GRADIENT=probability_gradient)
    return grad_expert, grad_probabilities


@triton.jit
def _swiglu_backward_kernel(projected, grad_activated, grad_projected, activated, total,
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


def swiglu_from_projected(projected):
    """silu(gate) * up from the (rows, 2 * width) pre-activations, rounded as the fused forward GEMM rounds."""
    rows, doubled = projected.shape
    activated = torch.empty((rows, doubled // 2), device=projected.device, dtype=projected.dtype)
    if activated.numel():
        with torch.cuda.device(projected.device):
            _swiglu_backward_kernel[(triton.cdiv(activated.numel(), 1024),)](
                projected, None, None, activated, activated.numel(), WIDTH=doubled // 2, BLOCK=1024, STORE_ACTIVATED=True)
    return activated


def swiglu_backward(projected, grad_activated):
    """Gradient of silu(gate) * up with respect to the (rows, 2 * width) pre-activations."""
    grad_projected = torch.empty_like(projected)
    if grad_projected.numel():
        with torch.cuda.device(projected.device):
            _swiglu_backward_kernel[(triton.cdiv(grad_activated.numel(), 1024),)](
                projected, grad_activated, grad_projected, None, grad_activated.numel(),
                WIDTH=grad_activated.shape[1], BLOCK=1024, STORE_ACTIVATED=False)
    return grad_projected


class FusedExperts(torch.autograd.Function):
    """keep selects what the forward stores for backward besides the layer input:

    "both"    the SwiGLU output and the expert output (no recomputation of them)
    "output"  only the expert output; the SwiGLU output comes from the
              pre-activations that backward recomputes anyway
    "none"    nothing; backward also repeats the second GEMM
    "projected"  the gate/up pre-activations and the expert output, so that
              backward repeats no GEMM (the most memory, for shapes where the
              first GEMM is expensive)
    """

    @staticmethod
    def forward(ctx, hidden, gate_up, down, expert_ids, probabilities, keep="both"):
        route = prepare_route(expert_ids, gate_up.shape[0], kernel_sort=True, index_layout="mixed")
        if keep == "projected":
            projected = grouped_gemm_direct(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens)
            activated = swiglu_from_projected(projected)
        else:
            activated = grouped_gemm_direct(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens, swiglu=True)
        expert_output = grouped_gemm_direct(activated, down.transpose(1, 2), route.offsets)
        ctx.route = route
        ctx.keep = keep
        kept = {"both": (activated, expert_output), "output": (expert_output,), "none": (),
                "projected": (projected, expert_output) if keep == "projected" else ()}[keep]
        ctx.save_for_backward(hidden, gate_up, down, probabilities, *kept)
        return combine(expert_output, route.inverse, probabilities, token_tiles=True)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, gate_up, down, probabilities, *kept = ctx.saved_tensors
        route = ctx.route
        if ctx.keep == "projected":
            projected = kept[0]
        else:
            projected = grouped_gemm_direct(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens)
        activated = kept[0] if ctx.keep == "both" else swiglu_from_projected(projected)
        expert_output = kept[-1] if kept else grouped_gemm_direct(activated, down.transpose(1, 2), route.offsets)
        grad_expert, grad_probabilities = combine_backward(
            grad_output.contiguous(), expert_output, route.inverse, probabilities, ctx.needs_input_grad[4])
        del expert_output
        grad_down = grouped_weight_grad(grad_expert, activated, route.offsets) if ctx.needs_input_grad[2] else None
        grad_projected = swiglu_backward(projected, grouped_gemm_direct(grad_expert, down, route.offsets))
        del grad_expert, activated, projected
        grad_gate_up = None
        if ctx.needs_input_grad[1]:
            grad_gate_up = grouped_weight_grad(grad_projected, hidden, route.offsets, token_ids=route.tokens)
        grad_hidden = None
        if ctx.needs_input_grad[0]:
            ones = torch.ones_like(probabilities)
            grad_hidden = combine(grouped_gemm_direct(grad_projected, gate_up, route.offsets), route.inverse, ones, token_tiles=True)
        return grad_hidden, grad_gate_up, grad_down, None, grad_probabilities, None


def triton_train_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return FusedExperts.apply(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights)


def triton_train_output_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return FusedExperts.apply(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights, "output")


def triton_train_none_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return FusedExperts.apply(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights, "none")


class TritonGroupedLinear(torch.autograd.Function):
    """Only the grouped GEMM and its backward in Triton: input rows sorted by expert, weight (experts, out, in)."""

    @staticmethod
    def forward(ctx, rows, weight, offsets):
        ctx.offsets = offsets
        ctx.save_for_backward(rows, weight)
        return grouped_gemm_direct(rows, weight.transpose(1, 2), offsets)

    @staticmethod
    def backward(ctx, grad_output):
        rows, weight = ctx.saved_tensors
        grad_rows = grouped_gemm_direct(grad_output.contiguous(), weight, ctx.offsets) if ctx.needs_input_grad[0] else None
        grad_weight = grouped_weight_grad(grad_output.contiguous(), rows, ctx.offsets) if ctx.needs_input_grad[1] else None
        return grad_rows, grad_weight, None


def triton_gemm_only_train_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' grouped path line for line, with torch's grouped_mm replaced by TritonGroupedLinear."""
    tokens, top_k = top_k_index.shape
    expert_ids, perm = torch.sort(top_k_index.reshape(-1))
    counts = torch.histc(expert_ids.int(), bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    projected = self._apply_gate(TritonGroupedLinear.apply(hidden_states[perm // top_k], self.gate_up_proj, offsets))
    weighted = TritonGroupedLinear.apply(projected, self.down_proj, offsets) * top_k_weights.reshape(-1)[perm].unsqueeze(-1)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), device=perm.device)
    return weighted[inverse].view(tokens, top_k, -1).sum(dim=1).to(hidden_states.dtype)


def padded_bmm_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Stock control without grouped_mm: pad every expert to the largest group and use torch.bmm twice.

    Sort, weighting, inverse gather and sum are transformers' own; reading the
    largest group size is one host sync per call.
    """
    tokens, top_k = top_k_index.shape
    expert_ids, perm = torch.sort(top_k_index.reshape(-1))
    counts = torch.histc(expert_ids.int(), bins=self.num_experts, min=0, max=self.num_experts - 1).long()
    starts = torch.cumsum(counts, dim=0) - counts
    rank = torch.arange(perm.numel(), device=perm.device) - starts[expert_ids]
    padded = hidden_states.new_zeros(self.num_experts, int(counts.max()), hidden_states.shape[1])
    padded[expert_ids, rank] = hidden_states[perm // top_k]
    projected = self._apply_gate(torch.bmm(padded, self.gate_up_proj.transpose(1, 2)))
    rows = torch.bmm(projected, self.down_proj.transpose(1, 2))[expert_ids, rank]
    weighted = rows * top_k_weights.reshape(-1)[perm].unsqueeze(-1)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), device=perm.device)
    return weighted[inverse].view(tokens, top_k, -1).sum(dim=1).to(hidden_states.dtype)


def triton_train_projected_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    return FusedExperts.apply(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights, "projected")
