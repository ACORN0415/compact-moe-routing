"""Prepare several ordered token windows with one stable sort."""

import torch
import triton
import triton.language as tl

from src.moe_forward import Route, _route_index_dtype


@triton.jit
def _window_keys(ids, keys, count, window_size: tl.constexpr,
                 experts: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    expert = tl.load(ids + i, i < count, 0).to(tl.int32)
    tl.store(keys + i, i // window_size * experts + expert, i < count)


@triton.jit
def _window_metadata(sorted_keys, permutation, tokens, inverse, offsets, count, windows,
                     window_size: tl.constexpr, experts: tl.constexpr, top_k: tl.constexpr,
                     block: tl.constexpr, expert_block: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * block + tl.arange(0, block)
    assignment = tl.load(permutation + i, i < count, 0)
    tl.store(tokens + i, assignment % window_size // top_k, i < count)
    tl.store(inverse + assignment, i % window_size, i < count)
    if pid < windows:
        expert = tl.arange(0, expert_block)
        key = pid * experts + expert
        lo = tl.full((expert_block,), 0, tl.int32)
        length = tl.minimum(window_size, count - pid * window_size)
        hi = tl.full((expert_block,), length, tl.int32)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            active = lo < hi
            mid = lo + (hi - lo) // 2
            value = tl.load(sorted_keys + pid * window_size + mid, active, 0)
            lo = tl.where(active & (value <= key), mid + 1, lo)
            hi = tl.where(active & (value > key), mid, hi)
        tl.store(offsets + pid * experts + expert, lo, expert < experts)


@triton.jit
def _window_block_sort(ids, tokens, inverse, offsets, count, window_size: tl.constexpr,
                       experts: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr,
                       expert_block: tl.constexpr):
    window = tl.program_id(0)
    start = window * window_size
    row = tl.arange(0, block)
    valid = (row < window_size) & (start + row < count)
    expert = tl.load(ids + start + row, valid, experts).to(tl.int32)
    key = tl.sort(expert * block + row, descending=False)
    permutation = key % block
    tl.store(tokens + start + row, permutation // top_k, valid)
    tl.store(inverse + start + permutation, row, valid)
    ends = tl.cumsum(tl.histogram(expert, expert_block, mask=valid))
    offset = tl.arange(0, expert_block)
    tl.store(offsets + window * experts + offset, ends, offset < experts)


def prepare_windows(ids, experts, tokens_per_window, layout, *, local_sort=False):
    """Return route views with indices relative to each window, including the tail."""
    rows, top_k = ids.shape
    if tokens_per_window < 1 or not 1 <= experts <= 1024:
        raise ValueError("Expected a positive token window and a supported expert count")
    window_size = tokens_per_window * top_k
    windows = triton.cdiv(rows, tokens_per_window)
    if not (1 < windows and windows * experts <= 2**31 and ids.numel() <= 2**31 - 1):
        raise ValueError("Expected multiple windows with Int32-compatible sort keys")
    if layout not in ("int32", "mixed") or not ids.is_contiguous():
        raise ValueError("Expected contiguous routing IDs and int32 or mixed indices")
    count = ids.numel()
    token_layout = "uint16" if layout == "mixed" else layout
    tokens = torch.empty(count, device=ids.device, dtype=_route_index_dtype(tokens_per_window, token_layout))
    inverse = torch.empty_like(tokens, dtype=_route_index_dtype(window_size, layout))
    offsets = torch.empty((windows, experts), device=ids.device, dtype=torch.int32)
    expert_block = max(2, triton.next_power_of_2(experts))
    block = 256
    with torch.cuda.device(ids.device):
        if local_sort:
            if window_size > 4096:
                raise ValueError("Block sort supports at most 4096 assignments per window")
            _window_block_sort[(windows,)](
                ids, tokens, inverse, offsets, count, window_size, experts, top_k,
                max(16, triton.next_power_of_2(window_size)), expert_block,
            )
        else:
            keys = torch.empty(count, device=ids.device, dtype=torch.int32)
            _window_keys[(triton.cdiv(count, block),)](ids, keys, count, window_size, experts, block)
            sorted_keys, permutation = torch.sort(keys, stable=True)
            _window_metadata[(max(windows, triton.cdiv(count, block)),)](
                sorted_keys, permutation, tokens, inverse, offsets, count, windows,
                window_size, experts, top_k, block, expert_block,
            )
    return tuple(Route(t, o, i) for t, o, i in zip(tokens.split(window_size), offsets.unbind(),
                                                  inverse.split(window_size), strict=True))
