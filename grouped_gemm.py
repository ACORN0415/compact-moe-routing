"""Experimental FP16 grouped matrix multiplication with CUDA-resident offsets."""

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_gemm(
    a, weights, offsets, output, m, groups: tl.constexpr, n: tl.constexpr,
    k: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    slot = tl.program_id(0)
    lo = 0
    hi = groups
    while hi - lo > 1:
        mid = (lo + hi) // 2
        start = tl.minimum(tl.maximum(tl.load(offsets + mid - 1), 0), m)
        boundary = start // bm + mid
        lo, hi = tl.where(boundary <= slot, mid, lo), tl.where(boundary <= slot, hi, mid)

    start = tl.minimum(tl.maximum(tl.load(offsets + lo - 1, lo > 0, other=0), 0), m)
    end = tl.minimum(tl.maximum(tl.load(offsets + lo), 0), m)
    first = start + (slot.to(tl.int64) - start // bm - lo) * bm
    if first < end:
        rows = first + tl.arange(0, bm)
        cols = tl.program_id(1) * bn + tl.arange(0, bn)
        inner = tl.arange(0, bk)
        acc = tl.full((bm, bn), 0, tl.float32)
        for step in range(tl.cdiv(k, bk)):
            depth = step * bk + inner
            left = tl.load(a + rows[:, None] * k + depth[None, :],
                           (rows[:, None] < end) & (depth[None, :] < k), other=0)
            right = tl.load(weights + (lo.to(tl.int64) * n + cols[None, :]) * k + depth[:, None],
                            (cols[None, :] < n) & (depth[:, None] < k), other=0)
            acc = tl.dot(left, right, acc)
        tl.store(output + rows[:, None] * n + cols[None, :], acc,
                 (rows[:, None] < end) & (cols[None, :] < n))


@torch.no_grad()
def grouped_gemm(a, weights, offsets):
    """Multiply packed [M,K] rows by per-group [E,N,K] FP16 weights.

    Contiguous CUDA int32 offsets contain one exclusive end per expert. The caller
    supplies nondecreasing offsets in [0,M] with final end M. Groups can be empty.
    """
    if a.ndim != 2 or weights.ndim != 3 or offsets.ndim != 1:
        raise ValueError("Expected [M,K] input, [E,N,K] weights and [E] offsets")
    groups, n, k = weights.shape
    m = a.shape[0]
    if (not a.is_cuda or a.device != weights.device or a.device != offsets.device
            or a.dtype != torch.float16 or weights.dtype != torch.float16 or offsets.dtype != torch.int32
            or not all(t.is_contiguous() for t in (a, weights, offsets))):
        raise ValueError("Expected contiguous FP16 matrices and int32 offsets on the same CUDA device")
    if groups == 0 or n == 0 or k == 0 or m > 2**31 - 1 or a.shape[1] != k or offsets.numel() != groups:
        raise ValueError("Incompatible matrix dimensions or offsets")
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if m:
        bm, bn, bk = 16, 32, 32
        with torch.cuda.device(a.device):
            _grouped_gemm[(groups + m // bm, triton.cdiv(n, bn))](
                a, weights, offsets, out, m, groups, n, k, bm, bn, bk, num_warps=4,
            )
    return out
