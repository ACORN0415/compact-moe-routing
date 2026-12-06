"""Schedule FC2 panels over the growing dead prefix of RMSNorm output."""

from dataclasses import dataclass

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.joint_route import _prepare_workspace_route
from experiments.compact_moe_route.workspace_output import align, round_allocation
from experiments.compact_moe_route.workspace_retired_fc1 import finish_band
from src.moe_forward import _combine_kernel, _route_small, Route


@dataclass(frozen=True)
class Stripe:
    first: int
    end: int
    width: int
    norm_start: int | None


@dataclass(frozen=True)
class Schedule:
    stripes: tuple[Stripe, ...]
    metadata_bytes: int
    external_elements: int
    route_capacity: int

    @property
    def allocated_bytes(self):
        return self.metadata_bytes + round_allocation(2 * self.external_elements)


def plan_retired_norm(tokens, hidden, intermediate, experts, top_k, chunk, budget, mode, *, column_tile=128,
                      tiled_route=False):
    """Keep FC1 in one external buffer and place FC2 after its input is dead."""
    max_assignments = 8192 if tiled_route else 4096
    if (not 0 < chunk <= tokens or not 1 <= chunk * top_k <= max_assignments
            or mode not in ("local", "prefix", "external", "matched") or column_tile not in (64, 128)):
        raise ValueError("Expected a supported chunk, panel mode and column tile")
    capacity = chunk * top_k
    metadata = 2 * round_allocation(capacity * 2) + round_allocation(experts * 4)
    arena_limit = (budget - metadata) // 512 * 256
    peak_external = 0
    stripes = []
    for first in range(0, tokens, chunk):
        end = min(first + chunk, tokens)
        assignments = (end - first) * top_k
        activation = align(assignments * intermediate)
        if activation > arena_limit:
            raise ValueError("The layer budget cannot hold this FC1 chunk")
        external_width = max(0, (arena_limit - activation) // (assignments * column_tile) * column_tile)
        norm_start = first if mode == "local" else 0
        norm_width = (end - norm_start) * hidden // (assignments * column_tile) * column_tile
        use_norm = mode != "external" and norm_width > external_width
        width = min(hidden, norm_width if use_norm else external_width)
        if not width:
            raise ValueError("The layer budget cannot hold a minimum-width FC2 panel")
        norm_start = norm_start if use_norm and mode != "matched" else None
        peak_external = max(peak_external, activation + (assignments * width if norm_start is None else 0))
        stripes.append(Stripe(first, end, width, norm_start))
    return Schedule(tuple(stripes), metadata, peak_external, capacity)


def run_retired_norm(a, ids, probabilities, weights, residual, plan, block_m, scale, scratch, maps, *,
                     tiled_route=False, terminal_bands=None, disjoint_terminal=None, audit_terminal=False):
    """Write a residual in place and use only rows whose FC1 has completed.

    The caller owns the contiguous RMSNorm activation and its routed inputs.
    Residual, scratch and route maps must have nonoverlapping storage with it.
    The original activation is dead at the call boundary except for this FC1.
    All reads and writes run on the calling stream.
    """
    up, down = weights
    experts, intermediate, hidden = down.shape
    top_k = ids.shape[1]
    token_ids, ends, inverse = maps
    route = Route(token_ids, ends, inverse)
    config = {"BLOCK_M": block_m}
    with torch.cuda.device(a.device):
        for number, stripe in enumerate(plan.stripes):
            first, end, width = stripe.first, stripe.end, stripe.width
            rows = end - first
            assignments = rows * top_k
            activation = scratch[:assignments * intermediate].view(assignments, intermediate)
            chunk_ids = ids[first:end]
            if not tiled_route or not _prepare_workspace_route(chunk_ids, route, activation):
                if assignments > 4096:
                    raise ValueError("This larger window requires tiled route preparation")
                _route_small[(1,)](chunk_ids, token_ids, ends, inverse, None, assignments, experts, top_k,
                                   max(16, triton.next_power_of_2(assignments)), max(2, triton.next_power_of_2(experts)))
            grouped_gemm_direct(a[first:end], up, ends, out=activation, token_ids=token_ids[:assignments],
                                swiglu=True, config=config)
            if stripe.norm_start is None:
                offset = align(assignments * intermediate)
                panel_storage = scratch[offset:offset + assignments * width]
            else:
                dead = a[stripe.norm_start:end].view(-1)
                panel_storage = dead[:assignments * width]
            panel = panel_storage.view(assignments, width)
            terminal = terminal_bands[number] if terminal_bands is not None else None
            for col in range(0, terminal.column if terminal is not None else hidden, width):
                stop = min(hidden, col + width)
                source = panel[:, :stop - col]
                grouped_gemm_direct(activation, down[..., col:stop], ends, out=source, config=config)
                destination = residual[first:end, col:stop]
                count = destination.numel()
                _combine_kernel[(triton.cdiv(count, 256),)](
                    source, inverse[:assignments], probabilities[first:end], destination, count,
                    source.stride(0), destination.stride(0), stop - col, top_k, 256,
                    residual=destination, RESIDUAL_SCALE=scale, RESIDUAL_STRIDE=destination.stride(0),
                    DONATE_RESIDUAL=True,
                )
            if terminal is not None:
                finish_band(activation, down, ends, inverse[:assignments], probabilities[first:end],
                            residual[first:end], panel_storage, terminal, width, block_m, 128, scale,
                            disjoint_storage=disjoint_terminal, audit=audit_terminal)
    return residual
