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
def _checkpoint_rows(ids, checkpoints, ends, start, size: tl.constexpr, experts: tl.constexpr,
                     window_routes: tl.constexpr, window_block: tl.constexpr,
                     tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr):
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
    return slot, row, selected < experts


@triton.jit
def _expand_checkpoints(ids, checkpoints, ends, destination, size: tl.constexpr, top_k: tl.constexpr,
                        experts: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                        tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
                        expert_order: tl.constexpr):
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _checkpoint_rows(ids, checkpoints, ends, start, size, experts,
                                        window_routes, window_block, tile_routes, tile_block, expert_block)
    if expert_order:
        tl.store(destination + row, (start + slot) // top_k, valid)
    else:
        tl.store(destination + start + slot, row, valid)


@triton.jit
def _combine_checkpoints(source, ids, checkpoints, ends, probs, output, source_stride,
                         tokens: tl.constexpr, top_k: tl.constexpr, experts: tl.constexpr,
                         expert_block: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                         tile_tokens: tl.constexpr, tile_block: tl.constexpr, row_bits: tl.constexpr,
                         hidden: tl.constexpr, block: tl.constexpr, column_tiles: tl.constexpr):
    tile_routes: tl.constexpr = tile_tokens * top_k
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _checkpoint_rows(ids, checkpoints, ends, start, tokens * top_k, experts,
                                        window_routes, window_block, tile_routes, tile_block, expert_block)
    # Reorder the local ranks into router slot order without writing an inverse map.
    ordered = tl.sort(tl.where(valid, (slot << row_bits) | row, 0x7fffffff), descending=False)
    token_in_tile = tl.arange(0, tile_tokens)
    token = tl.program_id(0) * tile_tokens + token_in_tile
    active = token < tokens
    for tile_offset in range(column_tiles):
        col = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(0, block)
        valid_out = active[:, None] & (col[None, :] < hidden)
        accum = tl.full((tile_tokens, block), 0, tl.float32)
        for i in tl.static_range(top_k):
            expert_row = tl.gather(ordered, token_in_tile * top_k + i, 0) & ((1 << row_bits) - 1)
            address = source + expert_row[:, None].to(tl.int64) * source_stride + col[None, :]
            value = tl.load(address, valid_out, 0)
            weight = tl.load(probs + token * top_k + i, active, 0)
            accum = tl.fma(value.to(tl.float32), weight[:, None].to(tl.float32), accum)
        tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], accum, valid_out)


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


def combine_checkpoints(source, ids, probabilities, route, *, tile_tokens=8, block=128, column_tiles=4):
    """Reconstruct each tile's ranks and reduce its expert rows in one launch."""
    if tile_tokens not in (1, 2, 4, 8, 16) or block not in (64, 128, 256) or column_tiles < 1:
        raise ValueError("unsupported checkpoint combine tile")
    tokens, top_k = ids.shape
    experts = route.offsets.numel()
    hidden = source.shape[1]
    output = source.new_empty((tokens, hidden))
    if not hidden:
        return output
    window_routes = route.window_tokens * top_k
    with torch.cuda.device(ids.device):
        _combine_checkpoints[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block * column_tiles))](
            source, ids, route.checkpoints, route.offsets, probabilities, output, source.stride(0),
            tokens, top_k, experts, triton.next_power_of_2(experts), window_routes,
            triton.next_power_of_2(window_routes), tile_tokens, triton.next_power_of_2(tile_tokens * top_k),
            (ids.numel() - 1).bit_length(), hidden, block, min(column_tiles, triton.cdiv(hidden, block)),
        )
    return output
