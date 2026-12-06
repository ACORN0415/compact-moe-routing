"""Index router IDs with token-window counts and no per-slot payload."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.windowed_inverse import _stable_tile_order


class CheckpointRoute(NamedTuple):
    offsets: torch.Tensor
    checkpoints: torch.Tensor
    window_tokens: int


@triton.jit
def _window_counts(ids, checkpoints, ends, size: tl.constexpr, experts: tl.constexpr,
                   window_routes: tl.constexpr, windows: tl.constexpr,
                   expert_block: tl.constexpr, window_block: tl.constexpr):
    window = tl.program_id(0)
    local = tl.arange(0, window_block)
    index = window * window_routes + local
    valid = (local < window_routes) & (index < size)
    selected = tl.load(ids + index, valid, 0).to(tl.int32)
    count = tl.histogram(selected, expert_block, mask=valid)
    expert = tl.arange(0, expert_block)
    if window == windows - 1:
        tl.store(ends + expert, count, expert < experts)
    else:
        tl.store(checkpoints + window * experts + expert, count, expert < experts)


@triton.jit
def _scan_checkpoints(checkpoints, ends, experts: tl.constexpr, windows: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(0)
    window = tl.arange(0, block)
    address = checkpoints + window * experts + expert
    count = tl.load(address, window < windows - 1, 0).to(tl.int32)
    tl.store(address, tl.cumsum(count), window < windows - 1)
    tl.store(ends + expert, tl.load(ends + expert) + tl.sum(count))


@triton.jit
def _scan_ends(ends, experts: tl.constexpr, block: tl.constexpr):
    expert = tl.arange(0, block)
    counts = tl.load(ends + expert, expert < experts, 0)
    tl.store(ends + expert, tl.cumsum(counts), expert < experts)


@triton.jit
def _expand_checkpoints(ids, checkpoints, ends, destination, size: tl.constexpr, top_k: tl.constexpr,
                        experts: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                        tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
                        expert_order: tl.constexpr):
    tile = tl.program_id(0)
    start = tile * tile_routes
    window = start // window_routes
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (0 < expert) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert,
                    (window > 0) & (expert < experts), 0).to(tl.int32)
    if tile_routes < window_routes:
        if start % window_routes != 0:
            local = tl.arange(0, window_block)
            earlier = local < start % window_routes
            prior = tl.load(ids + window * window_routes + local, earlier, 0).to(tl.int32)
            base += tl.histogram(prior, expert_block, mask=earlier)
    selected, slot, occurrence = _stable_tile_order(ids, start, size, experts, tile_routes, tile_block)
    row = tl.gather(base, tl.minimum(selected, experts - 1), 0) + occurrence
    if expert_order:
        tl.store(destination + row, (start + slot) // top_k, selected < experts)
    else:
        tl.store(destination + start + slot, row, selected < experts)


def prepare_checkpoints(ids, experts, *, window_tokens):
    """Store local ranks at internal token boundaries and the global expert ends."""
    if (ids.ndim != 2 or not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.int32, torch.int64)
            or not 1 <= ids.shape[0] <= 65536 or not 1 <= ids.shape[1] <= min(32, experts)
            or not 1 <= experts <= 256 or window_tokens not in (32, 64, 128, 256, 512)):
        raise ValueError("unsupported token-window checkpoint shape")
    tokens, top_k = ids.shape
    windows = triton.cdiv(tokens, window_tokens)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16, device=ids.device)
    ends = torch.empty(experts, dtype=torch.int32, device=ids.device)
    expert_block = triton.next_power_of_2(experts)
    window_routes = window_tokens * top_k
    with torch.cuda.device(ids.device):
        _window_counts[(windows,)](ids, checkpoints, ends, ids.numel(), experts, window_routes, windows,
                                   expert_block, triton.next_power_of_2(window_routes))
        if windows > 1:
            _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows - 1))
        _scan_ends[(1,)](ends, experts, expert_block)
    return CheckpointRoute(ends, checkpoints, window_tokens)


def expand_checkpoints(ids, route, destination, *, expert_order):
    """Recount the original token-by-slot IDs to materialize either stable map."""
    _, top_k = ids.shape
    experts = route.offsets.numel()
    window_routes = route.window_tokens * top_k
    tile_tokens = min(route.window_tokens, 1 << ((1024 // top_k).bit_length() - 1))
    tile_routes = tile_tokens * top_k
    with torch.cuda.device(ids.device):
        _expand_checkpoints[(triton.cdiv(ids.numel(), tile_routes),)](
            ids, route.checkpoints, route.offsets, destination, ids.numel(), top_k, experts,
            window_routes, triton.next_power_of_2(window_routes), tile_routes, triton.next_power_of_2(tile_routes),
            triton.next_power_of_2(experts), expert_order,
        )
    return destination
