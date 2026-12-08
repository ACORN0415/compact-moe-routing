"""Token-window checkpoints for more than 65,536 tokens.

The plain checkpoint route stores every expert's running count at each
window boundary as uint16, which caps a batch at 65,536 tokens. Here the
running count restarts every `segment_tokens` tokens and one int32 base per
expert and segment holds the count before the segment: the two-level rank
directory of succinct bit vectors (Jacobson's superblocks and blocks),
applied to per-expert token-window counts. A lookup adds one base load.

Stored: offsets (int32, experts), checkpoints (uint16, (windows - 1) x experts,
the slot before each segment start is zero) and bases (int32,
(segments - 1) x experts).
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.checkpoint_route import _scan_ends, _window_counts
from experiments.compact_moe_route.windowed_inverse import _stable_tile_order


class SegmentedRoute(NamedTuple):
    offsets: torch.Tensor
    checkpoints: torch.Tensor
    bases: torch.Tensor | None
    window_tokens: int
    group: int  # windows per segment


@triton.jit
def _segment_scan(checkpoints, bases, ends, experts: tl.constexpr, windows: tl.constexpr, block: tl.constexpr,
                  group: tl.constexpr):
    """One expert: window counts -> running counts that restart per segment, plus the segment bases."""
    expert = tl.program_id(0)
    window = tl.arange(0, block)
    inner = window < windows - 1
    address = checkpoints + window * experts + expert
    count = tl.load(address, inner, 0).to(tl.int32)
    running = tl.cumsum(count)
    # Slot w is read by window w + 1; subtract the count before that window's segment.
    first = ((window + 1) // group) * group
    before = tl.where(first > 0, tl.gather(running, tl.maximum(first - 1, 0), 0), 0)
    tl.store(address, running - before, inner)
    closes = inner & ((window + 1) % group == 0)
    tl.store(bases + ((window + 1) // group - 1) * experts + expert, running, closes)
    tl.store(ends + expert, tl.load(ends + expert) + tl.sum(count))


@triton.jit
def _rows(ids, checkpoints, bases, ends, start, size: tl.constexpr, experts: tl.constexpr,
          window_routes: tl.constexpr, window_block: tl.constexpr, tile_routes: tl.constexpr,
          tile_block: tl.constexpr, expert_block: tl.constexpr, group: tl.constexpr, segmented: tl.constexpr):
    window = start // window_routes
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (0 < expert) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert, (window > 0) & (expert < experts), 0).to(tl.int32)
    if segmented:
        segment = window // group
        base += tl.load(bases + (segment - 1) * experts + expert, (segment > 0) & (expert < experts), 0)
    if tile_routes < window_routes:
        prior_routes = start % window_routes
        if prior_routes != 0:
            local = tl.arange(0, window_block)
            earlier = local < prior_routes
            prior = tl.load(ids + start - prior_routes + local, earlier, 0).to(tl.int32)
            base += tl.histogram(prior, expert_block, mask=earlier)
    selected, slot, occurrence = _stable_tile_order(ids, start, size, experts, tile_routes, tile_block)
    row = tl.gather(base, tl.minimum(selected, experts - 1), 0) + occurrence
    return slot, row, selected < experts


@triton.jit
def _expand(ids, checkpoints, bases, ends, destination, size: tl.constexpr, top_k: tl.constexpr,
            experts: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
            tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
            group: tl.constexpr, segmented: tl.constexpr, expert_order: tl.constexpr):
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _rows(ids, checkpoints, bases, ends, start, size, experts, window_routes, window_block,
                             tile_routes, tile_block, expert_block, group, segmented)
    if expert_order:
        tl.store(destination + row, (start + slot) // top_k, valid)
    else:
        tl.store(destination + start + slot, row, valid)


@triton.jit
def _combine(source, ids, checkpoints, bases, ends, probs, output, source_stride,
             tokens: tl.constexpr, top_k: tl.constexpr, experts: tl.constexpr, expert_block: tl.constexpr,
             window_routes: tl.constexpr, window_block: tl.constexpr, tile_tokens: tl.constexpr,
             tile_block: tl.constexpr, row_bits: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr,
             column_tiles: tl.constexpr, group: tl.constexpr, segmented: tl.constexpr):
    tile_routes: tl.constexpr = tile_tokens * top_k
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _rows(ids, checkpoints, bases, ends, start, tokens * top_k, experts, window_routes,
                             window_block, tile_routes, tile_block, expert_block, group, segmented)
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


def default_window(top_k):
    """512 tokens, shortened to hold at most 4,096 routes: lookups recount part of a window.

    Longer windows for small top-k save bytes on large batches but cost 2-6% in the combine on 2,048-4,096-token ones.
    """
    return max(32, min(512, 4096 // triton.next_power_of_2(top_k)))


def prepare(ids, experts, *, window_tokens=512, segment_tokens=65536, wide=False):
    """window_tokens=None picks default_window(top_k).

    wide=True is the plain alternative: one segment with int32 running counts (twice the checkpoint bytes).
    """
    tokens, top_k = ids.shape
    if window_tokens is None:
        window_tokens = default_window(top_k)
    if (ids.ndim != 2 or not ids.is_cuda or not ids.is_contiguous() or not 1 <= top_k <= min(32, experts)
            or not 1 <= experts <= 256 or window_tokens & (window_tokens - 1) or segment_tokens % window_tokens
            or not window_tokens <= segment_tokens <= 65536 or ids.numel() >= 2 ** 28):
        raise ValueError("unsupported segmented checkpoint route")
    windows = triton.cdiv(tokens, window_tokens)
    group = max(windows, 1) if wide else segment_tokens // window_tokens
    segments = triton.cdiv(windows, group)
    window_routes = window_tokens * top_k
    expert_block = triton.next_power_of_2(experts)
    ends = torch.empty(experts, dtype=torch.int32, device=ids.device)
    checkpoints = torch.empty((max(windows - 1, 0), experts), dtype=torch.int32 if wide else torch.uint16,
                              device=ids.device)
    bases = torch.empty((segments - 1, experts), dtype=torch.int32, device=ids.device) if segments > 1 else None
    with torch.cuda.device(ids.device):
        _window_counts[(windows,)](ids, checkpoints, ends, ends, ids.numel(), experts, window_routes, windows,
                                   expert_block, triton.next_power_of_2(window_routes), False)
        if windows > 1:
            _segment_scan[(experts,)](checkpoints, ends if bases is None else bases, ends, experts, windows,
                                      triton.next_power_of_2(windows - 1), group)
        _scan_ends[(1,)](ends, experts, expert_block)
    return SegmentedRoute(ends, checkpoints, bases, window_tokens, group)


def resident_bytes(route):
    return route.offsets.nbytes + route.checkpoints.nbytes + (0 if route.bases is None else route.bases.nbytes)


def _tile_tokens(ids, route):
    tokens, top_k = ids.shape
    sms = torch.cuda.get_device_properties(ids.device).multi_processor_count
    target = max(1, tokens // (4 * sms))
    tile = 1 << (target.bit_length() - 1)
    tile = max(1, min(max(tile, route.window_tokens // 16), route.window_tokens, 128))
    return min(tile, 1 << ((1024 // top_k).bit_length() - 1))


def expand(ids, route, destination, *, expert_order):
    """Materialize the FC1 map (expert_order) or the slot -> row map as int32."""
    _, top_k = ids.shape
    experts = route.offsets.numel()
    window_routes = route.window_tokens * top_k
    tile_routes = _tile_tokens(ids, route) * top_k
    with torch.cuda.device(ids.device):
        _expand[(triton.cdiv(ids.numel(), tile_routes),)](
            ids, route.checkpoints, route.offsets if route.bases is None else route.bases, route.offsets,
            destination, ids.numel(), top_k, experts, window_routes, triton.next_power_of_2(window_routes),
            tile_routes, triton.next_power_of_2(tile_routes), triton.next_power_of_2(experts), route.group,
            route.bases is not None, expert_order)
    return destination


def combine(source, ids, probabilities, route, *, tile_tokens=8, block=128, column_tiles=4):
    tokens, top_k = ids.shape
    experts = route.offsets.numel()
    hidden = source.shape[1]
    output = source.new_empty((tokens, hidden))
    window_routes = route.window_tokens * top_k
    tile_block = triton.next_power_of_2(tile_tokens * top_k)
    row_bits = (ids.numel() - 1).bit_length()
    if row_bits + (tile_block - 1).bit_length() > 31:
        raise ValueError("too many routes for the combined slot and row key")
    with torch.cuda.device(ids.device):
        _combine[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block * column_tiles))](
            source, ids, route.checkpoints, route.offsets if route.bases is None else route.bases, route.offsets,
            probabilities, output, source.stride(0), tokens, top_k, experts, triton.next_power_of_2(experts),
            window_routes, triton.next_power_of_2(window_routes), tile_tokens, tile_block, row_bits, hidden, block,
            min(column_tiles, triton.cdiv(hidden, block)), route.group, route.bases is not None)
    return output


def _backward_kernel():
    from experiments.compact_moe_route.backward_route import _scatter_dot

    @triton.jit
    def _backward(source, grad_out, grad_source, grad_probs, ids, checkpoints, bases, ends, probs, source_stride,
                  tokens, top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr,
                  expert_block: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                  tile_tokens: tl.constexpr, tile_block: tl.constexpr, row_bits: tl.constexpr,
                  hidden: tl.constexpr, block: tl.constexpr, blocks: tl.constexpr, group: tl.constexpr,
                  segmented: tl.constexpr):
        tile_routes: tl.constexpr = tile_tokens * top_k
        start = tl.program_id(0) * tile_routes
        slot, rows, valid = _rows(ids, checkpoints, bases, ends, start, tokens * top_k, experts, window_routes,
                                  window_block, tile_routes, tile_block, expert_block, group, segmented)
        ordered = tl.sort(tl.where(valid, (slot << row_bits) | rows, 0x7fffffff), descending=False)
        token_in_tile = tl.arange(0, tile_tokens)
        token = tl.program_id(0) * tile_tokens + token_in_tile
        active = token < tokens
        column = tl.arange(0, k_block)
        row = tl.zeros((tile_tokens, k_block), tl.int32)
        for i in tl.static_range(top_k):
            picked = tl.gather(ordered, token_in_tile * top_k + i, 0) & ((1 << row_bits) - 1)
            row = tl.where(column[None, :] == i, picked[:, None], row)
        weight = tl.load(probs + token[:, None] * top_k + column[None, :],
                         active[:, None] & (column[None, :] < top_k), 0).to(tl.float32)
        _scatter_dot(source, grad_out, grad_source, grad_probs, token, active, row, weight, source_stride, top_k,
                     k_block, tile_tokens, hidden, block, blocks)

    return _backward


_BACKWARD = None


def backward(source, grad_out, ids, probs, route, *, tile_tokens=8, block=128):
    """Gradients of the combine for the expert rows and the probabilities, with the rows recounted in-kernel."""
    global _BACKWARD
    if _BACKWARD is None:
        _BACKWARD = _backward_kernel()
    tokens, top_k = ids.shape
    experts, hidden = route.offsets.numel(), source.shape[1]
    window_routes = route.window_tokens * top_k
    tile_block = triton.next_power_of_2(tile_tokens * top_k)
    row_bits = (ids.numel() - 1).bit_length()
    if row_bits + (tile_block - 1).bit_length() > 31:
        raise ValueError("too many routes for the combined slot and row key")
    grad_source = torch.empty((ids.numel(), hidden), dtype=source.dtype, device=source.device)
    grad_probs = torch.empty((tokens, top_k), dtype=probs.dtype, device=source.device)
    with torch.cuda.device(ids.device):
        _BACKWARD[(triton.cdiv(tokens, tile_tokens),)](
            source, grad_out, grad_source, grad_probs, ids, route.checkpoints,
            route.offsets if route.bases is None else route.bases, route.offsets, probs, source.stride(0), tokens,
            top_k, triton.next_power_of_2(top_k), experts, triton.next_power_of_2(experts), window_routes,
            triton.next_power_of_2(window_routes), tile_tokens, tile_block, row_bits, hidden, block,
            triton.cdiv(hidden, block), route.group, route.bases is not None)
    return grad_source, grad_probs
