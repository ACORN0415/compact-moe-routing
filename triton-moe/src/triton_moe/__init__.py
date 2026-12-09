"""A fused MoE experts layer in Triton, forward and backward, for GPUs below SM90.

    from triton_moe import experts_forward
    out = experts_forward(hidden, gate_up, down, expert_ids, probabilities)

    import triton_moe.hf                      # needs transformers
    triton_moe.hf.register()                  # adds the "triton" experts implementation
    model.set_experts_implementation("triton")
"""

from .experts import DEFAULT_KEEP, KEEP_MODES, MAX_EXPERTS, MAX_TOP_K, UnsupportedInputError, experts_forward, unsupported_reason

__version__ = "0.1.0"
__all__ = ["experts_forward", "unsupported_reason", "UnsupportedInputError", "KEEP_MODES", "DEFAULT_KEEP", "MAX_EXPERTS", "MAX_TOP_K"]
