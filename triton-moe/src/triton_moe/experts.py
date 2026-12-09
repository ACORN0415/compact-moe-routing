"""The fused MoE experts layer: one differentiable function.

    out[t] = sum_k probabilities[t, k] * down[e] @ (silu(g) * u),   e = expert_ids[t, k],
    [g; u] = gate_up[e] @ hidden[t]

Weights are in transformers' layout, (experts, out, in), and are read in
place: nothing is transposed or copied, so the layer trains the caller's own
parameters.

Forward is two grouped GEMMs and one combine. The token gather and SwiGLU are
fused into the first GEMM, so the gathered input and (except with
keep="projected") the gate/up pre-activations are never materialised.
Backward recomputes what the forward did not keep.
"""

import warnings

import torch
from torch.autograd.function import once_differentiable

from . import _kernels as K

KEEP_MODES = ("projected", "both", "output", "none")
DEFAULT_KEEP = "output"
MAX_EXPERTS = 1024
MAX_TOP_K = 32
_FLOAT_DTYPES = (torch.bfloat16, torch.float16)
_PROBABILITY_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_INT32_LIMIT = 2**31 - 1


class UnsupportedInputError(ValueError):
    """The inputs are outside what the Triton layer supports; nothing was computed."""


def unsupported_reason(hidden, gate_up, down, expert_ids, probabilities):
    """Return why these tensors cannot go through the Triton layer, or None if they can.

    Only shapes, dtypes and devices are inspected; no tensor data is read, so
    the check costs no GPU synchronisation. Expert IDs outside
    [0, experts) are therefore not detected here; see experts_forward's
    validate argument.
    """
    tensors = (hidden, gate_up, down, expert_ids, probabilities)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return "all five arguments must be tensors"
    if not hidden.is_cuda:
        return f"the layer runs on CUDA only, got device {hidden.device}"
    if any(t.device != hidden.device for t in tensors):
        return "hidden, weights, expert IDs and probabilities must be on the same CUDA device"
    if hidden.dtype not in _FLOAT_DTYPES:
        return f"hidden must be bfloat16 or float16, got {hidden.dtype}"
    if gate_up.dtype != hidden.dtype or down.dtype != hidden.dtype:
        return f"weights must have hidden's dtype {hidden.dtype}, got {gate_up.dtype} and {down.dtype}"
    if hidden.ndim != 2 or gate_up.ndim != 3 or down.ndim != 3:
        return "expected hidden [tokens, hidden], gate_up [experts, 2 * intermediate, hidden], down [experts, hidden, intermediate]"
    width = hidden.shape[1]
    experts, doubled, _ = gate_up.shape
    if doubled % 2 or gate_up.shape[2] != width or down.shape != (experts, width, doubled // 2):
        return (f"inconsistent shapes: hidden {tuple(hidden.shape)}, gate_up {tuple(gate_up.shape)}, down {tuple(down.shape)}; "
                "expected gate_up [experts, 2 * intermediate, hidden] and down [experts, hidden, intermediate]")
    if not 1 <= experts <= MAX_EXPERTS:
        return f"1 to {MAX_EXPERTS} experts are supported, got {experts}"
    if width == 0 or doubled == 0:
        return "hidden and intermediate sizes must be positive"
    if expert_ids.ndim != 2 or expert_ids.shape[0] != hidden.shape[0]:
        return f"expert_ids must be [tokens, top_k] with {hidden.shape[0]} tokens, got {tuple(expert_ids.shape)}"
    if expert_ids.dtype not in (torch.int32, torch.int64):
        return f"expert_ids must be int32 or int64, got {expert_ids.dtype}"
    if not 1 <= expert_ids.shape[1] <= MAX_TOP_K:
        return f"top_k of 1 to {MAX_TOP_K} is supported, got {expert_ids.shape[1]}"
    if probabilities.shape != expert_ids.shape:
        return f"probabilities {tuple(probabilities.shape)} must have expert_ids' shape {tuple(expert_ids.shape)}"
    if probabilities.dtype not in _PROBABILITY_DTYPES:
        return f"probabilities must be bfloat16, float16 or float32, got {probabilities.dtype}"
    rows = expert_ids.numel()
    if rows * max(doubled // 2, 1) > _INT32_LIMIT or rows * width > _INT32_LIMIT:
        return (f"{rows} routed rows with hidden {width} and intermediate {doubled // 2} exceed the kernels' "
                "32-bit element index (rows * max(hidden, intermediate) must stay below 2**31)")
    return None


_noted_devices = set()


def _note_capability(device):
    """Once per device: say that SM90+ is outside what was measured."""
    if device in _noted_devices:
        return
    _noted_devices.add(device)
    capability = torch.cuda.get_device_capability(device)
    if capability[0] >= 9:
        warnings.warn(
            f"triton_moe: {device} has compute capability {capability[0]}.{capability[1]}. The layer was measured only "
            "below SM90 (RTX 3080 and 4090), where PyTorch's grouped_mm runs a per-expert loop. On SM90 and newer, "
            "grouped_mm has a native kernel and transformers ships SonicMoE and DeepGEMM; this layer has not been "
            "compared with them and is not expected to be faster.", stacklevel=3)


class _FusedExperts(torch.autograd.Function):
    """keep selects what the forward stores for backward besides the layer inputs:

    "projected"  the gate/up pre-activations and the expert output; backward repeats no GEMM
    "both"       the SwiGLU output and the expert output; backward repeats the first GEMM
    "output"     the expert output; as "both", with the SwiGLU output rebuilt from the
                 pre-activations that backward recomputes anyway
    "none"       nothing; backward repeats both forward GEMMs
    """

    @staticmethod
    def forward(ctx, hidden, gate_up, down, expert_ids, probabilities, keep):
        tiles = K.tuning(hidden.device)
        route = K.prepare_route(expert_ids, gate_up.shape[0])
        if keep == "projected":
            projected = K.grouped_gemm(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens,
                                       tile=tiles["gemm_projected"])
            activated = K.swiglu_from_projected(projected)
        else:
            activated = K.grouped_gemm(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens, swiglu=True,
                                       tile=tiles["gemm_fused"])
        expert_output = K.grouped_gemm(activated, down.transpose(1, 2), route.offsets, tile=tiles["gemm_down"])
        ctx.route = route
        ctx.keep = keep
        if keep == "projected":
            kept = (projected, expert_output)
        else:
            kept = {"both": (activated, expert_output), "output": (expert_output,), "none": ()}[keep]
        ctx.save_for_backward(hidden, gate_up, down, probabilities, *kept)
        return K.combine(expert_output, route.inverse, probabilities)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        hidden, gate_up, down, probabilities, *kept = ctx.saved_tensors
        route = ctx.route
        tiles = K.tuning(hidden.device)
        if ctx.keep == "projected":
            projected = kept[0]
        else:
            projected = K.grouped_gemm(hidden, gate_up.transpose(1, 2), route.offsets, token_ids=route.tokens,
                                       tile=tiles["gemm_projected"])
        activated = kept[0] if ctx.keep == "both" else K.swiglu_from_projected(projected)
        expert_output = kept[-1] if kept else K.grouped_gemm(activated, down.transpose(1, 2), route.offsets,
                                                             tile=tiles["gemm_down"])
        grad_expert, grad_probabilities = K.combine_backward(
            grad_output.contiguous(), expert_output, route.inverse, probabilities, ctx.needs_input_grad[4])
        del expert_output
        grad_down = None
        if ctx.needs_input_grad[2]:
            grad_down = K.grouped_weight_grad(grad_expert, activated, route.offsets, tile=tiles["weight_grad_down"])
        # With weights stored as (experts, out, in), dY @ W reads them as they are.
        grad_projected = K.swiglu_backward(projected, K.grouped_gemm(grad_expert, down, route.offsets, tile=tiles["gemm_grad_down"]))
        del grad_expert, activated, projected
        grad_gate_up = None
        if ctx.needs_input_grad[1]:
            grad_gate_up = K.grouped_weight_grad(grad_projected, hidden, route.offsets, token_ids=route.tokens,
                                                 tile=tiles["weight_grad_gate_up"])
        grad_hidden = None
        if ctx.needs_input_grad[0]:
            # The scatter back to tokens is the combine at unit weights.
            ones = torch.ones_like(probabilities)
            grad_hidden = K.combine(K.grouped_gemm(grad_projected, gate_up, route.offsets, tile=tiles["gemm_grad_gate_up"]),
                                    route.inverse, ones)
        return grad_hidden, grad_gate_up, grad_down, None, grad_probabilities, None


def experts_forward(hidden, gate_up, down, expert_ids, probabilities, *, keep=DEFAULT_KEEP, validate=False):
    """Run the experts of one MoE layer; differentiable in hidden, both weights and probabilities.

    hidden         [tokens, hidden]                      bfloat16 or float16, CUDA
    gate_up        [experts, 2 * intermediate, hidden]   same dtype; rows are [gate; up]
    down           [experts, hidden, intermediate]       same dtype
    expert_ids     [tokens, top_k]                       int32 or int64, values in [0, experts)
    probabilities  [tokens, top_k]                       bfloat16, float16 or float32
    returns        [tokens, hidden]                      hidden's dtype

    keep ("projected", "both", "output" or "none") selects how much the
    forward stores for backward; it changes memory and time, not the
    function. Without gradients (torch.no_grad, or no argument requiring
    one) nothing is stored and keep has no effect.

    A token may list an expert more than once; each entry is an independent
    assignment. Experts without tokens cost nothing and get zero gradients.
    Unsupported shapes, dtypes or devices raise UnsupportedInputError before
    anything runs (see unsupported_reason). Expert IDs outside [0, experts)
    are not detected by default, since reading them would synchronise with
    the GPU on every call, and give undefined values for the affected
    tokens; validate=True checks them at that cost.

    Second-order gradients are not implemented (backward raises under
    create_graph=True).
    """
    if keep not in KEEP_MODES:
        raise ValueError(f"keep must be one of {KEEP_MODES}, got {keep!r}")
    reason = unsupported_reason(hidden, gate_up, down, expert_ids, probabilities)
    if reason is not None:
        raise UnsupportedInputError(reason)
    _note_capability(hidden.device)
    if validate and expert_ids.numel():
        low, high = int(expert_ids.min()), int(expert_ids.max())
        if low < 0 or high >= gate_up.shape[0]:
            raise ValueError(f"expert IDs must be in [0, {gate_up.shape[0]}), found {low} to {high}")
    # The kernels index hidden, the IDs and the probabilities with unit inner
    # strides; weights may have any strides.
    hidden, expert_ids, probabilities = hidden.contiguous(), expert_ids.contiguous(), probabilities.contiguous()
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (hidden, gate_up, down, probabilities))
    if not needs_grad:
        keep = "none"  # the fused first GEMM; nothing is saved without a graph
    return _FusedExperts.apply(hidden, gate_up, down, expert_ids, probabilities, keep)
