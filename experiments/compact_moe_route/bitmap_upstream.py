"""Adapter for pinned upstream Triton SortTokens, loaded only for that comparison."""

import torch
import triton
import triton.language as tl

from src.moe_forward import Route


@triton.jit
def _pack_input(ids, mask, rows, top_k: tl.constexpr, k_block: tl.constexpr,
                row_block: tl.constexpr, padded_rows: tl.constexpr):
    row = tl.program_id(0) * row_block + tl.arange(0, row_block)
    plane = tl.program_id(1)
    slot = tl.arange(0, k_block)
    expert = tl.load(ids + row[:, None] * top_k + slot[None, :],
                     (row[:, None] < rows) & (slot[None, :] < top_k), -1).to(tl.int32)
    relative = expert - plane * 32
    active = (relative >= 0) & (relative < 32)
    words = tl.reduce_or(tl.where(active, tl.full((), 1, tl.uint32) << (relative & 31), 0), 1)
    tl.store(mask + plane * padded_rows + row, words, row < padded_rows)


def upstream_input(ids, experts):
    rows, top_k = ids.shape
    padded = triton.cdiv(rows, 32) * 32
    planes = triton.cdiv(experts, 32)
    storage = torch.empty((planes, padded), device=ids.device, dtype=torch.uint32)
    with torch.cuda.device(ids.device):
        _pack_input[(triton.cdiv(rows, 64), planes)](
            ids, storage, rows, top_k, triton.next_power_of_2(top_k), 64, padded,
        )
    return storage.T[:rows], ids.to(torch.int16)


def upstream_route(probs, experts, input_):
    from triton_kernels.routing import sort_tokens
    from triton_kernels.tensor import Bitmatrix

    storage, indices = input_
    rows, top_k = probs.shape
    bitmatrix = Bitmatrix(storage, shape=[rows, storage.shape[1] * 32], shape_max=[rows, None])
    hist, gather, inverse, _, starts, _, _ = sort_tokens(probs, indices, experts, bitmatrix)
    # Upstream gather is a flat [token, slot] index. Adapt it to this project's
    # token-gather GEMM, and adapt expert starts to expert ends.
    return Route(gather // top_k, starts[:experts] + hist, inverse)
