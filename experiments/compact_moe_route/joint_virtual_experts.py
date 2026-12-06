"""Share routed experts across two prefills without materializing joined activations."""

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.joint_route import prepare_joint_route
from src.moe_forward import _combine_kernel, prepare_route


def run_virtual_experts(first, second, weights, panel_width, block_m, *, residuals=None, scale=1.0,
                        combine_block=256, column_major=False, route_block=None, route_cat=False):
    primary, primary_ids, primary_probs = first
    secondary, secondary_ids, secondary_probs = second
    up, down = weights
    if (primary.ndim != 2 or secondary.ndim != 2 or primary.shape[1] != secondary.shape[1]
            or primary.stride() != secondary.stride() or primary.stride(1) != 1):
        raise ValueError("Expected two activation matrices with the same row stride and contiguous columns")
    primary_rows, hidden = primary.shape
    for activation, ids, probs in (first, second):
        if (ids.ndim != 2 or ids.shape != probs.shape or ids.shape[0] != activation.shape[0]
                or not probs.is_contiguous()):
            raise ValueError("Each activation row must have contiguous probabilities for its expert IDs")
    if primary_ids.shape[1] != secondary_ids.shape[1] or not 0 < panel_width <= hidden:
        raise ValueError("The two cohorts must agree on route fanout and use a valid panel width")
    residual_a = residual_b = None
    if residuals is not None:
        residual_a, residual_b = (tensor.view(-1, hidden) for tensor in residuals)
        for activation, residual in ((primary, residual_a), (secondary, residual_b)):
            if residual.shape != activation.shape or residual.stride(1) != 1 or residual.dtype != activation.dtype:
                raise ValueError("A donated residual must have the corresponding activation shape and dtype")
    tokens = primary_rows + secondary.shape[0]
    top_k = primary_ids.shape[1]
    assignments = tokens * top_k
    config = {"BLOCK_M": block_m}
    if route_block is None:
        choices = torch.cat((primary_ids, secondary_ids))
        route = prepare_route(choices, down.shape[0], kernel_sort=True, index_layout="mixed")
        del choices
    else:
        if route_cat:
            choices = torch.cat((primary_ids, secondary_ids))
            primary_ids, secondary_ids = choices.split((primary_rows, secondary.shape[0]))
        route = prepare_joint_route(primary_ids, secondary_ids, down.shape[0], block=route_block)
        if route_cat:
            del choices, primary_ids, secondary_ids
    activation = grouped_gemm_direct(primary, up, route.offsets, token_ids=route.tokens, swiglu=True,
                                     secondary_a=secondary, config=config)
    panel = primary.new_empty((assignments, panel_width))
    for begin in range(0, hidden, panel_width):
        stop = min(begin + panel_width, hidden)
        source = panel[:, :stop - begin]
        grouped_gemm_direct(activation, down[..., begin:stop], route.offsets, out=source, config=config)
        step = stop - begin
        out_a, out_b = primary[:, begin:stop], secondary[:, begin:stop]
        skip_a = None if residual_a is None else residual_a[:, begin:stop]
        skip_b = None if residual_b is None else residual_b[:, begin:stop]
        programs = tokens * triton.cdiv(step, combine_block) if column_major else triton.cdiv(tokens * step, combine_block)
        _combine_kernel[(programs,)](
            source, route.inverse, primary_probs, out_a, tokens * step, panel_width, primary.stride(0),
            step, top_k, combine_block, secondary_probs=secondary_probs, PRIMARY_ROWS=primary_rows,
            COLUMN_MAJOR_ROWS=tokens if column_major else 0,
            secondary_output=out_b if residuals is None else None,
            residual=skip_a, secondary_residual=skip_b, RESIDUAL_SCALE=scale,
            RESIDUAL_STRIDE=0 if skip_a is None else residual_a.stride(0),
            SECONDARY_RESIDUAL_STRIDE=0 if skip_b is None else residual_b.stride(0),
            DONATE_RESIDUAL=residuals is not None,
        )
    return (primary, secondary) if residuals is None else None
