"""Reuse unwritten output rows for expert workspaces in sequential token waves."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.assignment_order import prepare_assignments
from moe_forward import Route, combine


class Wave(NamedTuple):
    start: int
    count: int
    borrow_activation: bool
    borrow_pending: bool

    @property
    def borrowed(self):
        return self.borrow_activation or self.borrow_pending


def plan_waves(tokens, hidden, intermediate, top_k, *, tail=16, fixed=False, panel_width=None, hybrid=False, phase=False):
    """Plan disjoint output and scratch intervals using only input dimensions."""
    if tokens < 0 or min(hidden, intermediate, top_k, tail) < 1:
        raise ValueError("Expected valid wave dimensions and a positive tail size")
    if panel_width is not None and panel_width < 1:
        raise ValueError("Panel width must be positive")
    width = hidden if panel_width is None else min(panel_width, hidden)
    activation_per_token = top_k * intermediate
    pending_per_token = top_k * width
    scratch_per_token = activation_per_token + pending_per_token
    if phase and width != hidden:
        raise ValueError("Phase overlap requires the entire down projection before combine")
    capacity = tail * scratch_per_token
    start = 0
    waves = []
    while start < tokens:
        remaining = tokens - start
        external_count = min(tail, remaining)
        count, borrow_a, borrow_p = external_count, False, False
        if not fixed:
            both_span = (max(hidden, activation_per_token) + pending_per_token
                         if phase else hidden + scratch_per_token)
            both = remaining * hidden // both_span
            if both >= count:
                count, borrow_a, borrow_p = both, True, True
        if hybrid:
            activation_span = max(hidden, activation_per_token) if phase else hidden + activation_per_token
            only_a = min(remaining * hidden // activation_span, capacity // pending_per_token)
            only_p = min(remaining * hidden // (hidden + pending_per_token),
                         capacity // activation_per_token)
            if only_a > count:
                count, borrow_a, borrow_p = only_a, True, False
            if only_p > count:
                count, borrow_a, borrow_p = only_p, False, True
        waves.append(Wave(start, count, borrow_a, borrow_p))
        start += count
    return tuple(waves)


@triton.jit
def _wave_offsets(ids, bounds, offsets, EXPERTS: tl.constexpr, BLOCK_E: tl.constexpr,
                  BLOCK_A: tl.constexpr):
    wave = tl.program_id(0)
    experts = tl.arange(0, BLOCK_E)
    local = tl.arange(0, BLOCK_A)
    begin = tl.load(bounds + wave)
    end = tl.load(bounds + wave + 1)
    member = tl.load(ids + begin + local, begin + local < end, other=EXPERTS).to(tl.int32)
    counts = tl.sum((experts[:, None] == member[None, :]).to(tl.int32), 1)
    tl.store(offsets + wave * EXPERTS + experts, tl.cumsum(counts), experts < EXPERTS)


@triton.jit
def _wave_assignments(ids, bounds, offsets, assignments, EXPERTS: tl.constexpr, BLOCK_A: tl.constexpr):
    wave, expert = tl.program_id(0), tl.program_id(1)
    local = tl.arange(0, BLOCK_A)
    begin = tl.load(bounds + wave)
    end = tl.load(bounds + wave + 1)
    ids_in = tl.load(ids + begin + local, begin + local < end, other=EXPERTS).to(tl.int32)
    member = ids_in == expert
    base = tl.load(offsets + wave * EXPERTS + expert - 1, expert > 0, other=0)
    position = base + tl.cumsum(member.to(tl.int32)) - 1
    tl.store(assignments + begin + position, local, member)


class WavePlan(NamedTuple):
    waves: tuple
    bounds: torch.Tensor
    top_k: int


def prepare_wave_geometry(ids, hidden, intermediate, tail, *, panel_width=None, phase=True):
    """Bind shape-only boundaries once for a live batch or a CUDA Graph."""
    tokens, top_k = ids.shape
    waves = plan_waves(tokens, hidden, intermediate, top_k, tail=tail, hybrid=True, phase=phase,
                       panel_width=panel_width)
    bounds = torch.tensor([wave.start * top_k for wave in waves] + [tokens * top_k],
                          dtype=torch.int32, device=ids.device)
    return WavePlan(waves, bounds, top_k)


def _prepare_routes(ids, geometry, experts):
    waves = geometry.waves
    count = max(wave.count for wave in waves) * geometry.top_k
    block = triton.next_power_of_2(count)
    if block * triton.next_power_of_2(experts) > 262144:
        raise ValueError("Wave route indexing is experimental for small grouped shapes")
    offsets = torch.empty((len(waves), experts), dtype=torch.int32, device=ids.device)
    index_dtype = torch.uint16 if count <= 65536 else torch.int32
    assignments = torch.empty(ids.numel(), dtype=index_dtype, device=ids.device)
    ids = ids.flatten()
    _wave_offsets[(len(waves),)](ids, geometry.bounds, offsets, experts,
                                 triton.next_power_of_2(experts), block)
    _wave_assignments[(len(waves), experts)](ids, geometry.bounds, offsets, assignments, experts, block)
    return offsets, assignments


@torch.no_grad()
def arena_forward(a, up, down, ids, probabilities, *, tail=16, layout="borrow", config=None, panel_width=None, geometry=None):
    """Execute matching waves in borrowed or external storage, or use fixed waves.

    Each borrowed workspace starts immediately after its wave's output interval.
    Calls share one stream. Phase overlap also lets activation borrow the wave's
    output rows because combine runs only after the last activation read.
    """
    if layout not in ("borrow", "external", "fixed", "hybrid", "phase", "phaseext", "phasepack", "hybridext", "hybridpack"):
        raise ValueError("Invalid output workspace layout")
    if (a.ndim != 2 or up.ndim != 3 or down.ndim != 3 or ids.ndim != 2
            or ids.shape != probabilities.shape or ids.shape[0] != a.shape[0]
            or up.shape != (down.shape[0], a.shape[1], down.shape[1] * 2)
            or down.shape[2] != a.shape[1] or not a.is_cuda
            or any(t.device != a.device for t in (up, down, ids, probabilities))):
        raise ValueError("Incompatible CUDA expert tensors")
    tokens, hidden = a.shape
    intermediate = down.shape[1]
    top_k = ids.shape[1]
    phase = layout in ("phase", "phaseext", "phasepack")
    waves = plan_waves(tokens, hidden, intermediate, top_k, tail=tail, fixed=layout == "fixed",
                       panel_width=panel_width, hybrid=layout in ("hybrid", "hybridext", "hybridpack") or phase, phase=phase)
    packed_route = layout in ("phasepack", "hybridpack")
    if packed_route:
        if geometry is None or geometry.waves != waves or geometry.top_k != top_k or geometry.bounds.device != a.device:
            raise ValueError("Packed routing needs matching shape-only wave boundaries")
    width = hidden if panel_width is None else min(panel_width, hidden)
    probabilities = probabilities.contiguous()
    out = a.new_empty((tokens, hidden))
    flat_out = out.flatten()

    def slabs(wave):
        grouped = wave.count * top_k
        keep_arena = layout in ("borrow", "hybrid", "phase", "phasepack", "hybridpack")
        return (grouped * intermediate if keep_arena and wave.borrow_activation else 0,
                grouped * width if keep_arena and wave.borrow_pending else 0)

    external_capacity = max((wave.count * top_k * (intermediate + width) - sum(slabs(wave))
                             for wave in waves), default=0)
    external = None
    with torch.cuda.device(a.device):
        packed = _prepare_routes(ids, geometry, up.shape[0]) if packed_route and waves else None
        for index, wave in enumerate(waves):
            start, count = wave.start, wave.count
            stop = start + count
            assigned = count * top_k
            activation_size, pending_size = assigned * intermediate, assigned * width
            arena_a, arena_p = slabs(wave)
            if (arena_a != activation_size or arena_p != pending_size) and external is None:
                external = a.new_empty((external_capacity,))
            activation_start = (start if phase else stop) * hidden
            if arena_a:
                activated = flat_out.narrow(0, activation_start, activation_size).view(assigned, intermediate)
            else:
                activated = external[:activation_size].view(assigned, intermediate)
            if arena_p:
                pending_start = max(stop * hidden, activation_start + arena_a)
                pending = flat_out.narrow(0, pending_start, pending_size).view(assigned, width)
            else:
                external_start = 0 if arena_a else activation_size
                pending = external.narrow(0, external_start, pending_size).view(assigned, width)
            if packed is None:
                route = prepare_assignments(ids[start:stop], up.shape[0])
            else:
                offsets, assignments = packed
                route = Route(None, offsets[index], None, assignments[start * top_k:stop * top_k])
            grouped_gemm_direct(a[start:stop], up, route.offsets, out=activated, config=config,
                                token_ids=route.assignments, token_top_k=top_k, swiglu=True)
            for col_start in range(0, hidden, width):
                col_stop = min(col_start + width, hidden)
                panel = pending[:, :col_stop - col_start]
                grouped_gemm_direct(activated, down[..., col_start:col_stop], route.offsets,
                                    out=panel, config=config, output_assignments=route.assignments)
                combine(panel, None, probabilities[start:stop], out=out[start:stop, col_start:col_stop])
            del route, activated, pending, panel
    return out
