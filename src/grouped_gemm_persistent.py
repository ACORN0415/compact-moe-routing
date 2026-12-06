"""Persistent scheduling control for packed grouped GEMM on NVIDIA GPUs.

Uses the fixed CTA grid and interleaved tile traversal described in Triton's
Group GEMM tutorial, with GPU row offsets and the same tile body as our
direct and mapped implementations.
https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html
"""

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG,
    _check,
    _gemm_tile,
    _load_bounds,
    _strides,
)


@triton.jit
def _persistent(
    a, weights, out, offsets, m, n, k, experts,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    programs: tl.constexpr,
):
    tile = tl.program_id(0)
    group_begin = 0
    col_tiles = tl.cdiv(n, block_n)
    for expert in range(experts):
        start, end = _load_bounds(offsets, expert, m)
        group_end = group_begin + tl.cdiv(end - start, block_m) * col_tiles
        while tile < group_end:
            local = tile - group_begin
            row = start + (local // col_tiles) * block_m
            col = local % col_tiles
            _gemm_tile(a, weights, out, expert, row, end, col, n, k,
                       stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                       stride_cm, stride_cn, block_m, block_n, block_k)
            tile += programs
        group_begin = group_end


def grouped_gemm_persistent(a, weights, offsets, config=None):
    """Multiply packed rows with an SM-sized persistent CTA grid."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if not a.is_cuda:
        raise ValueError("Expected CUDA tensors")
    out = _check(a, weights, offsets, None)
    m, k = a.shape
    experts, _, n = weights.shape
    if not m or not n:
        return out
    programs = torch.cuda.get_device_properties(a.device).multi_processor_count
    with torch.cuda.device(a.device):
        _persistent[(programs,)](
            a, weights, out, offsets, m, n, k, experts, *_strides(a, weights, out),
            cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], programs,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
    return out
