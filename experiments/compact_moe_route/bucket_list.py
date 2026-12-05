"""GPU-built CSR with local token positions and sampled expert-row addresses."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.rank_payload import _bounds, _select_bucket


class BucketListRoute(NamedTuple):
    tokens: None
    offsets: torch.Tensor
    positions: torch.Tensor
    bases: torch.Tensor
    select_buckets: torch.Tensor
    tile_tokens: int
    sample_rows: int
    codes: torch.Tensor | None = None
    code_mode: str = ""


@triton.jit
def _bucket_counts(ids, bases, tokens: tl.constexpr, experts: tl.constexpr, top_k: tl.constexpr,
                   tile_tokens: tl.constexpr, buckets: tl.constexpr,
                   expert_block: tl.constexpr, assignment_block: tl.constexpr):
    bucket = tl.program_id(0)
    local = tl.arange(0, assignment_block)
    index = bucket * tile_tokens * top_k + local
    valid = (local < tile_tokens * top_k) & (index < tokens * top_k)
    selected = tl.load(ids + index, valid, 0).to(tl.int32)
    counts = tl.histogram(selected, expert_block, mask=valid)
    expert = tl.arange(0, expert_block)
    tl.store(bases + expert * buckets + bucket, counts, expert < experts)


@triton.jit
def _scan_counts(bases, ends, experts: tl.constexpr, buckets: tl.constexpr, block: tl.constexpr):
    i = tl.arange(0, block)
    valid = i < experts * buckets
    counts = tl.load(bases + i, valid, 0).to(tl.int32)
    end = tl.cumsum(counts)
    tl.store(bases + i, end - counts, valid)
    tl.store(ends + i // buckets, end, valid & (i % buckets == buckets - 1))


@triton.jit
def _encode_positions(ids, bases, positions, anchors, codes, tokens: tl.constexpr, experts: tl.constexpr,
                      top_k: tl.constexpr, tile_tokens: tl.constexpr, buckets: tl.constexpr,
                      sample_rows: tl.constexpr, plane_width: tl.constexpr, k_block: tl.constexpr,
                      expert_bits: tl.constexpr, code_mode: tl.constexpr, local_starts=None):
    bucket = tl.program_id(0)
    plane = tl.program_id(1) * plane_width
    lane = tl.arange(0, tile_tokens)
    slot = tl.arange(0, k_block)
    token = bucket * tile_tokens + lane
    selected = tl.load(ids + token[:, None] * top_k + slot[None, :],
                       (token[:, None] < tokens) & (slot[None, :] < top_k), -1).to(tl.int32)
    relative = selected - plane
    hit = (relative >= 0) & (relative < plane_width)
    packed = tl.reduce_or(tl.where(hit, tl.full((), 1, tl.uint32) << (relative & 31), 0), 1)
    expert_lane = tl.arange(0, plane_width)
    membership = ((packed[None, :] >> expert_lane[:, None]) & 1).to(tl.int32)
    expert = plane + expert_lane
    directory_entry = expert * buckets + bucket
    rank = tl.cumsum(membership, 1) - 1
    valid = (expert < experts)[:, None] & (membership != 0)
    if positions is not None:
        bases_for_expert = tl.load(bases + directory_entry, expert < experts, 0).to(tl.int32)
        row = bases_for_expert[:, None] + rank
        tl.store(positions + row, lane[None, :], valid)
        if sample_rows:
            tl.store(anchors + row // sample_rows, directory_entry[:, None], valid & (row % sample_rows == 0))
    if codes is not None:
        matches = selected[None, :, :] == expert[:, None, None]
        route_slot = tl.sum(tl.where(matches, slot[None, None, :], 0), 2)
        if code_mode == "escape":
            rank = tl.minimum(rank, (1 << (8 - expert_bits)) - 1)
        elif code_mode == "modulo":
            rank = rank & ((1 << (8 - expert_bits)) - 1)
        if local_starts is None:
            code = (rank << expert_bits) | expert[:, None]
        else:
            start = tl.load(local_starts + directory_entry, expert < experts, 0).to(tl.int32)
            code = (start[:, None] & 255) + rank
        tl.store(codes + token[None, :] * top_k + route_slot, code, valid)


@triton.jit
def _list_select(positions, bases, anchors, expert, rows, valid, buckets: tl.constexpr,
                 tile_tokens: tl.constexpr, assignments, sample_rows: tl.constexpr):
    if sample_rows:
        anchor = rows // sample_rows
        lower = tl.load(anchors + anchor, valid, 0).to(tl.int32)
        upper = tl.load(anchors + anchor + 1, valid & ((anchor + 1) * sample_rows < assignments),
                        65535).to(tl.int32)
        first = tl.maximum(0, lower - expert * buckets)
        limit = tl.minimum(buckets, upper - expert * buckets + 1)
        bucket = _select_bucket(bases, expert, rows, valid, buckets, first, limit)
    else:
        bucket = _select_bucket(bases, expert, rows, valid, buckets)
    local = tl.load(positions + rows, valid, 0).to(tl.int32)
    return bucket * tile_tokens + local


@triton.jit
def _list_rank(positions, bases, ends, expert, token, valid, buckets: tl.constexpr,
               tile_tokens: tl.constexpr):
    bucket = token // tile_tokens
    pos = token % tile_tokens
    base, count = _bounds(bases, ends, expert, bucket, valid, buckets)
    first = tl.arange(0, 8)
    short = valid & (count <= 8)
    value = tl.load(positions + base[:, None] + first[None, :],
                    short[:, None] & (first[None, :] < count[:, None]), 255)
    small_rank = tl.sum((value < pos[:, None]).to(tl.int32), 1)
    lo = tl.full(pos.shape, 0, tl.int32)
    hi = tl.where(valid & ~short, count, 0)
    while tl.sum((lo < hi).to(tl.int32)) > 0:
        active = lo < hi
        mid = lo + (hi - lo) // 2
        candidate = tl.load(positions + base + mid, active, 255)
        lo = tl.where(active & (candidate < pos), mid + 1, lo)
        hi = tl.where(active & (candidate >= pos), mid, hi)
    return base + tl.where(short, small_rank, lo)


@triton.jit
def _coded_rank(positions, bases, ends, code, token, valid, buckets: tl.constexpr,
                tile_tokens: tl.constexpr, expert_bits: tl.constexpr, mode: tl.constexpr):
    expert = code & ((1 << expert_bits) - 1)
    low = code >> expert_bits
    bucket = token // tile_tokens
    base = tl.load(bases + expert * buckets + bucket, valid, 0).to(tl.int32)
    if mode == "exact":
        return base + low
    stride: tl.constexpr = 1 << (8 - expert_bits)
    if mode == "escape":
        overflow = valid & (low == stride - 1)
        result = base + low
        if tl.sum(overflow.to(tl.int32)) > 0:
            row = _list_rank(positions, bases, ends, expert, token, overflow, buckets, tile_tokens)
            result = tl.where(overflow, row, result)
    else:
        # The route is known to be a member. Its residual can name only
        # one ordered subsequence and the first entry is always in bounds.
        local_token = token % tile_tokens
        candidate = tl.load(positions + base + low, valid, 0).to(tl.int32)
        overflow = valid & (candidate != local_token)
        result = base + low
        if tl.sum(overflow.to(tl.int32)) > 0:
            _, count = _bounds(bases, ends, expert, bucket, overflow, buckets)
            lo = tl.where(overflow, 1, 0)
            hi = tl.where(overflow, tl.cdiv(count - low, stride), 0)
            while tl.sum((lo < hi).to(tl.int32)) > 0:
                active = lo < hi
                mid = lo + (hi - lo) // 2
                entry = tl.load(positions + base + low + mid * stride, active, 0).to(tl.int32)
                lo = tl.where(active & (entry < local_token), mid + 1, lo)
                hi = tl.where(active & (entry >= local_token), mid, hi)
            result += lo * stride
    return result


def prepare_bucket_list(ids, experts, *, tile_tokens=128, sample_rows=16, code_mode=""):
    """Encode contiguous top-k IDs with distinct, in-range experts per token."""
    if tile_tokens not in (32, 64, 128, 256):
        raise ValueError("Expected 32, 64, 128 or 256 tokens per bucket")
    tokens, top_k = ids.shape
    buckets = triton.cdiv(tokens, tile_tokens)
    if (not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.int32, torch.int64)
            or not 1 <= top_k <= experts <= 128 or not 1 <= tokens <= 8192
            or buckets * experts > 16384
            or sample_rows not in (0, 8, 16, 32) or code_mode not in ("", "escape", "modulo", "exact")):
        raise ValueError("Unsupported bucket-list routing shape")
    assignments = ids.numel()
    dtype = torch.uint16 if assignments < 65536 else torch.int32
    bases = torch.empty((experts, buckets), dtype=dtype, device=ids.device)
    offsets = torch.empty(experts, dtype=torch.int32, device=ids.device)
    positions = torch.empty(assignments, dtype=torch.uint8, device=ids.device)
    anchors = torch.empty(triton.cdiv(assignments, sample_rows) if sample_rows else 0,
                          dtype=torch.uint16, device=ids.device)
    codes = (torch.empty_like(ids, dtype=torch.uint16 if code_mode == "exact" else torch.uint8)
             if code_mode else None)
    expert_bits = (experts - 1).bit_length()
    plane_width = 8
    with torch.cuda.device(ids.device):
        _bucket_counts[(buckets,)](
            ids, bases, tokens, experts, top_k, tile_tokens, buckets,
            triton.next_power_of_2(experts), triton.next_power_of_2(tile_tokens * top_k),
        )
        _scan_counts[(1,)](
            bases, offsets, experts, buckets, max(16, triton.next_power_of_2(buckets * experts)), num_warps=8,
        )
        _encode_positions[(buckets, triton.cdiv(experts, plane_width))](
            ids, bases, positions, anchors, codes, tokens, experts, top_k, tile_tokens, buckets,
            sample_rows, plane_width, triton.next_power_of_2(top_k), expert_bits, code_mode,
        )
    return BucketListRoute(None, offsets, positions, bases, anchors, tile_tokens, sample_rows, codes, code_mode)
