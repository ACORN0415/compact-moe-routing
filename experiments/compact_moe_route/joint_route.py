"""Stable expert routing over two ID buffers without a materialized concatenation."""

import torch
import triton
import triton.language as tl

from src.moe_forward import Route, _route_index_dtype, prepare_route


@triton.jit
def _small_route_expert_rank(ids, tokens, offsets, inverse, COUNT: tl.constexpr, EXPERTS: tl.constexpr,
                             TOP_K: tl.constexpr, ROWS: tl.constexpr, GROUP: tl.constexpr):
    rows = tl.arange(0, ROWS)
    experts = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    source = tl.load(ids + rows, rows < COUNT, other=EXPERTS).to(tl.int32)
    earlier = source[None, :] < experts[:, None]
    hits = (source[None, :] == experts[:, None]).to(tl.int32)
    base = tl.sum(earlier.to(tl.int32), axis=1)
    rank = tl.cumsum(hits, axis=1)
    position = base[:, None] + rank - 1
    assigned = (hits != 0) & (experts[:, None] < EXPERTS)
    tl.store(tokens + position, rows[None, :] // TOP_K, assigned)
    tl.store(inverse + tl.broadcast_to(rows[None, :], (GROUP, ROWS)), position, assigned)
    tl.store(offsets + experts, base + tl.sum(hits, axis=1), experts < EXPERTS)


def prepare_small_rank_route(ids, experts, *, group=1):
    """Produce stable mixed maps for up to 512 valid assignments in one launch."""
    if (ids.ndim != 2 or ids.shape[1] == 0 or not ids.is_cuda or not ids.is_contiguous()
            or ids.dtype not in (torch.int32, torch.int64) or not 1 <= experts <= 128
            or not 1 <= ids.numel() <= 512 or group not in (1, 4)):
        raise ValueError("Expected a contiguous CUDA route with 1–512 assignments and 1–128 experts")
    count = ids.numel()
    tokens = torch.empty(count, device=ids.device, dtype=torch.uint16)
    offsets = torch.empty(experts, device=ids.device, dtype=torch.int32)
    inverse = torch.empty(count, device=ids.device, dtype=_route_index_dtype(count, "mixed"))
    with torch.cuda.device(ids.device):
        _small_route_expert_rank[(triton.cdiv(experts, group),)](
            ids, tokens, offsets, inverse, count, experts, ids.shape[1], max(16, triton.next_power_of_2(count)),
            group, num_warps=4 if group == 4 or count > 128 else 1,
        )
    return Route(tokens, offsets, inverse)


@triton.jit
def _cohort_ids(first, second, assignment, FIRST: tl.constexpr, COUNT: tl.constexpr, EXPERTS: tl.constexpr):
    right = assignment >= FIRST
    base = tl.where(right, second, first)
    local = tl.where(right, assignment - FIRST, assignment)
    expert = tl.load(base + local, assignment < COUNT, other=EXPERTS)
    return tl.where((expert >= 0) & (expert < EXPERTS), expert, EXPERTS).to(tl.int32)


@triton.jit
def _joint_route_histogram(first, second, histogram, FIRST: tl.constexpr, COUNT: tl.constexpr,
                           EXPERTS: tl.constexpr, EXPERT_BLOCK: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    assignment = tile * BLOCK + tl.arange(0, BLOCK)
    expert = _cohort_ids(first, second, assignment, FIRST, COUNT, EXPERTS)
    counts = tl.histogram(expert, EXPERT_BLOCK, mask=expert < EXPERTS)
    ids = tl.arange(0, EXPERT_BLOCK)
    tl.store(histogram + tile * EXPERTS + ids, counts, ids < EXPERTS)


@triton.jit
def _joint_route_prefix(histogram, offsets, TILES: tl.constexpr, EXPERTS: tl.constexpr,
                        TILE_BLOCK: tl.constexpr, EXPERT_BLOCK: tl.constexpr):
    expert = tl.arange(0, EXPERT_BLOCK)
    tile = tl.arange(0, TILE_BLOCK)
    indices = tile[None, :] * EXPERTS + expert[:, None]
    present = (tile[None, :] < TILES) & (expert[:, None] < EXPERTS)
    counts = tl.load(histogram + indices, present, other=0)
    total = tl.sum(counts, axis=1)
    bounds = tl.cumsum(total, axis=0)
    tile_starts = tl.cumsum(counts, axis=1) - counts
    local_expert_start = tl.cumsum(counts, axis=0) - counts
    tl.store(offsets + expert, bounds, expert < EXPERTS)
    # Translate each expert's rank in the local sorted tile to its global rank.
    tl.store(histogram + indices, (bounds - total)[:, None] + tile_starts - local_expert_start, present)


@triton.jit
def _joint_route_maps(first, second, rank_shift, tokens, inverse, FIRST: tl.constexpr,
                       COUNT: tl.constexpr, EXPERTS: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.arange(0, BLOCK)
    assignment = tile * BLOCK + row
    expert = _cohort_ids(first, second, assignment, FIRST, COUNT, EXPERTS)
    key = tl.sort(expert * BLOCK + row, descending=False)
    sorted_expert = key // BLOCK
    original = tile * BLOCK + key % BLOCK
    valid = (sorted_expert < EXPERTS) & (original < COUNT)
    shift = tl.load(rank_shift + tile * EXPERTS + sorted_expert, valid, other=0)
    target = row + shift
    tl.store(tokens + target, original // TOP_K, valid)
    tl.store(inverse + original, target, valid)
    tl.store(inverse + assignment, 0, (assignment < COUNT) & (expert == EXPERTS))


def _launch_joint_route(first, second, route, histogram, experts, count, block, tiles, expert_block):
    with torch.cuda.device(first.device):
        _joint_route_histogram[(tiles,)](first, second, histogram, first.numel(), count,
                                         experts, expert_block, block)
        _joint_route_prefix[(1,)](histogram, route.offsets, tiles, experts,
                                  triton.next_power_of_2(tiles), expert_block)
        _joint_route_maps[(tiles,)](first, second, histogram, route.tokens, route.inverse, first.numel(), count,
                                    experts, first.shape[1], block)


def _prepare_workspace_route(ids, route, activation_scratch, *, block=256):
    """Write sorted maps into existing storages, with a temporary histogram before FC1."""
    count, experts = ids.numel(), route.offsets.numel()
    tiles = triton.cdiv(count, block)
    expert_block = max(2, triton.next_power_of_2(experts))
    if count <= 512 or triton.next_power_of_2(tiles) * expert_block > 8192:
        return False
    histogram_elements = tiles * experts
    if activation_scratch is None:
        histogram = torch.empty(histogram_elements, device=ids.device, dtype=torch.int32)
    else:
        scratch_elements = histogram_elements * 2
        if scratch_elements > activation_scratch.numel() or activation_scratch.storage_offset() % 2:
            return False
        histogram = activation_scratch.view(-1)[:scratch_elements].view(torch.int32)
    _launch_joint_route(ids, ids[:0], route, histogram, experts, count, block, tiles, expert_block)
    return True


def prepare_joint_route(first, second, experts, *, block=256):
    """Keep the same mixed-width stable maps; valid expert IDs are required."""
    if (first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]
            or first.dtype != second.dtype or first.device != second.device or not first.is_cuda
            or first.dtype not in (torch.int32, torch.int64) or not 1 <= experts <= 1024
            or block not in (128, 256, 512)):
        raise ValueError("Expected CUDA ID matrices with a shared fanout and a supported routing tile")
    count = first.numel() + second.numel()
    if first.shape[1] == 0 or count > 2**31 - 1:
        raise ValueError("Expected positive route fanout and an int32 assignment count")
    tiles = triton.cdiv(count, block)
    expert_block = max(2, triton.next_power_of_2(experts))
    if (count <= 512 or triton.next_power_of_2(tiles) * expert_block > 8192
            or not first.is_contiguous() or not second.is_contiguous()):
        return prepare_route(torch.cat((first, second)), experts, kernel_sort=True, index_layout="mixed")
    histogram = torch.empty((tiles, experts), device=first.device, dtype=torch.int32)
    offsets = torch.empty(experts, device=first.device, dtype=torch.int32)
    token_rows = first.shape[0] + second.shape[0]
    tokens = torch.empty(count, device=first.device, dtype=_route_index_dtype(token_rows, "uint16"))
    inverse = torch.empty(count, device=first.device, dtype=_route_index_dtype(count, "mixed"))
    route = Route(tokens, offsets, inverse)
    _launch_joint_route(first, second, route, histogram, experts, count, block, tiles, expert_block)
    return route
