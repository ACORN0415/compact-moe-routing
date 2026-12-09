"""Use the Triton layer as a transformers experts implementation.

    import triton_moe.hf
    triton_moe.hf.register()                       # "triton", keep=DEFAULT_KEEP
    triton_moe.hf.register("triton_none", keep="none")
    model.set_experts_implementation("triton")

transformers dispatches every experts module that was declared with
use_experts_implementation through one registry
(transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS); register adds an entry
there and changes nothing else. The registered function handles what the
Triton layer supports and hands everything else to transformers' own
grouped_mm path, with one warning per reason.
"""

import warnings

import torch
from transformers.integrations import moe as hf_moe

from .experts import DEFAULT_KEEP, KEEP_MODES, experts_forward, unsupported_reason

_warned = set()
_silu_like = {}


def _is_silu(act_fn):
    kind = type(act_fn)
    if kind not in _silu_like:
        probe = torch.linspace(-6.0, 6.0, 25)
        try:
            _silu_like[kind] = bool(torch.equal(act_fn(probe), torch.nn.functional.silu(probe)))
        except Exception:
            _silu_like[kind] = False
    return _silu_like[kind]


def module_unsupported_reason(module):
    """Why this experts module's structure is outside the layer (None if it fits): SwiGLU experts,

    concatenated [gate; up] weights in (experts, out, in) layout, no bias, no
    post-expert norm, no expert-parallel sentinels.
    """
    if not getattr(module, "has_gate", False) or not hasattr(module, "gate_up_proj") or not hasattr(module, "down_proj"):
        return "experts without a fused gate/up projection"
    if getattr(module, "has_bias", False):
        return "experts with bias"
    if getattr(module, "is_transposed", False):
        return "weights stored as (experts, in, out)"
    if not getattr(module, "is_concatenated", True):
        return "interleaved gate/up weights"
    if getattr(module, "has_post_expert_norm", False):
        return "a post-expert norm"
    if getattr(module, "_is_expert_parallel", False):
        return "expert-parallel sentinel routing"
    if getattr(type(module), "_apply_gate", None) is not hf_moe._default_apply_gate:
        return "a custom gate function"
    if not _is_silu(getattr(module, "act_fn", None)):
        return "an activation other than SiLU"
    return None


def make_experts_forward(keep=DEFAULT_KEEP):
    """Return an experts forward with transformers' signature (self, hidden_states, top_k_index, top_k_weights)."""
    if keep not in KEEP_MODES:
        raise ValueError(f"keep must be one of {KEEP_MODES}, got {keep!r}")

    def triton_experts_forward(self, hidden_states, top_k_index, top_k_weights):
        reason = module_unsupported_reason(self)
        if reason is None:
            reason = unsupported_reason(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights)
        if reason is not None:
            if reason not in _warned:
                _warned.add(reason)
                warnings.warn(f"triton_moe: using transformers' grouped_mm instead of the Triton layer: {reason}", stacklevel=2)
            return hf_moe.grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
        return experts_forward(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights, keep=keep)

    return triton_experts_forward


def register(name="triton", keep=DEFAULT_KEEP):
    """Register the layer under name in transformers' experts registry and return the name.

    Select it with model.set_experts_implementation(name). Registering the
    same name again replaces the entry (for example to change keep).
    """
    hf_moe.ALL_EXPERTS_FUNCTIONS.register(name, make_experts_forward(keep))
    return name
