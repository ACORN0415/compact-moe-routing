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

Weights are in transformers' layout, (experts, out, in). The forward GEMMs
read them through a transposed view; nothing is copied.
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


def grouped_weight_grad(dy, x, offsets, token_ids=None, block_m=32, block_n=64, block_k=64):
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


class FusedExperts(torch.autograd.Function):
    """keep selects what the forward stores for backward besides the layer input:

    "both"    the SwiGLU output and the expert output (no recomputation of them)
    "output"  only the expert output; the SwiGLU output comes from the
              pre-activations that backward recomputes anyway
    "none"    nothing; backward also repeats the second GEMM
    """

    @staticmethod
    def forward(ctx, hidden, gate_up, down, expert_ids, probabilities, keep="both"):
        route = prepare_route(expert_ids, gate_up.shape[0], kernel_sort=True, index_layout="mixed")
        activated = grouped_gemm_direct(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens, swiglu=True)
        expert_output = grouped_gemm_direct(activated, down.transpose(1, 2), route.offsets)
        ctx.route = route
        ctx.keep = keep
        kept = {"both": (activated, expert_output), "output": (expert_output,), "none": ()}[keep]
        ctx.save_for_backward(hidden, gate_up, down, probabilities, *kept)
        return combine(expert_output, route.inverse, probabilities, token_tiles=True)

    @staticmethod
    def backward(ctx, grad_output):
        hidden, gate_up, down, probabilities, *kept = ctx.saved_tensors
        route = ctx.route
        tokens, top_k = probabilities.shape
        positions = route.inverse.view(-1).long()
        gate, up = grouped_gemm_direct(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens).chunk(2, dim=-1)
        sigmoid = torch.sigmoid(gate)
        activated = kept[0] if ctx.keep == "both" else gate * sigmoid * up
        expert_output = kept[-1] if kept else grouped_gemm_direct(activated, down.transpose(1, 2), route.offsets)
        grad_probabilities = None
        if ctx.needs_input_grad[4]:
            picked = expert_output[positions].view(tokens, top_k, -1)
            grad_probabilities = torch.bmm(picked, grad_output.unsqueeze(-1)).squeeze(-1).to(probabilities.dtype)
            del picked
        grad_expert = torch.empty_like(expert_output)
        del expert_output
        grad_expert[positions] = (grad_output.unsqueeze(1) * probabilities.unsqueeze(-1).to(grad_output.dtype)).view(tokens * top_k, -1)
        grad_down = grouped_weight_grad(grad_expert, activated, route.offsets) if ctx.needs_input_grad[2] else None
        grad_activated = grouped_gemm_direct(grad_expert, down, route.offsets)
        del grad_expert, activated
        grad_gate = grad_activated * up * sigmoid * (1 + gate * (1 - sigmoid))
        grad_projected = torch.cat((grad_gate, grad_activated * gate * sigmoid), dim=-1)
        del gate, up, sigmoid, grad_gate, grad_activated
        grad_gate_up = None
        if ctx.needs_input_grad[1]:
            grad_gate_up = grouped_weight_grad(grad_projected, hidden, route.offsets, token_ids=route.tokens)
        grad_hidden = None
        if ctx.needs_input_grad[0]:
            ones = torch.ones((tokens, top_k), device=hidden.device, dtype=torch.float32)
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
