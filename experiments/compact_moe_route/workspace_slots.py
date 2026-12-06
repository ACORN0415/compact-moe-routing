"""Run one route slot at a time with a unique-writer FP32 down epilogue."""

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG,
    _strides,
    grouped_gemm_direct,
    grouped_gemm_direct_kernel,
    num_row_slots,
)
from experiments.compact_moe_route.workspace_routes import prepare_windows
from src.moe_forward import prepare_route


def ordered_slots(a, ids, probs, weights, layout, config, *, shared_up=False):
    """Preserve each token's original top-k order across sequential kernel launches."""
    gate_up, down = weights
    rows, hidden = a.shape
    experts, intermediate, _ = down.shape
    top_k = ids.shape[1]
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    slots = num_row_slots(rows, experts, cfg["BLOCK_M"])
    grid = (slots * triton.cdiv(hidden, cfg["BLOCK_N"]),)

    slot_ids = ids.T.contiguous().reshape(-1, 1)
    slot_probs = probs.T.contiguous()
    routes = prepare_windows(slot_ids, experts, rows, layout)
    carry = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    if shared_up:
        full_route = prepare_route(ids, experts, kernel_sort=True, index_layout=layout)
        full_activated = grouped_gemm_direct(a, gate_up, full_route.offsets, token_ids=full_route.tokens,
                                             swiglu=True, config=config)
        inverse = full_route.inverse.int().view(rows, top_k)
        del full_route
    for slot, route in enumerate(routes):
        if shared_up:
            activated = full_activated
            indices = inverse[:, slot].index_select(0, route.tokens.long())
        else:
            activated = grouped_gemm_direct(a, gate_up, route.offsets, token_ids=route.tokens,
                                            swiglu=True, config=config)
            indices = None
        out = torch.empty_like(a) if slot == top_k - 1 else carry
        with torch.cuda.device(a.device):
            grouped_gemm_direct_kernel[grid](
                activated, down, out, route.offsets, rows, hidden, intermediate, experts, slots,
                *_strides(activated, down, out),
                BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
                BLOCK_E=max(16, triton.next_power_of_2(experts)), GROUP_M=cfg["GROUP_M"],
                token_ids=indices, input_rows=activated.shape[0],
                combine_assignments=route.tokens, combine_weights=slot_probs[slot],
                ordered_carry=carry, FIRST_SLOT=slot == 0,
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
            )
        del activated
    return out
