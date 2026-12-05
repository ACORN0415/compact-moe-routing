"""Bit-sliced alphabet rank control for small-expert MoE routing."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class PlaneRoute(NamedTuple):
    tokens: None
    offsets: torch.Tensor
    planes: torch.Tensor
    bases: torch.Tensor
    expert_bits: int
    group_routes: int


@triton.jit
def _write_planes(ids, planes, bases, size: tl.constexpr, expert_bits: tl.constexpr,
                  group_routes: tl.constexpr):
    group = tl.program_id(0)
    local = tl.arange(0, group_routes)
    index = group * group_routes + local
    valid = index < size
    expert = tl.load(ids + index, valid, 0).to(tl.int32)
    for bit in tl.static_range(expert_bits):
        value = ((expert >> bit) & 1).to(tl.uint64) << local
        plane = tl.reduce_or(value, 0)
        tl.store(planes + group * expert_bits + bit, plane)
    counts = tl.histogram(expert, 1 << expert_bits, mask=valid)
    code = tl.arange(0, 1 << expert_bits)
    tl.store(bases + group * (1 << expert_bits) + code, counts)


@triton.jit
def _scan_plane_counts(bases, ends, groups: tl.constexpr, block: tl.constexpr,
                       experts: tl.constexpr, expert_bits: tl.constexpr):
    code = tl.arange(0, 1 << expert_bits)
    group = tl.arange(0, block)
    addresses = bases + group[None, :] * (1 << expert_bits) + code[:, None]
    count = tl.load(addresses, group[None, :] < groups, 0).to(tl.int32)
    totals = tl.sum(count, 1)
    finish = tl.cumsum(totals)
    start = finish - totals
    prefix = tl.cumsum(count, 1) - count + start[:, None]
    tl.store(addresses, prefix, group[None, :] < groups)
    tl.store(ends + code, finish, code < experts)


@triton.jit
def _plane_row(planes, bases, index, valid, expert_bits: tl.constexpr, group_routes: tl.constexpr):
    group = index // group_routes
    local = index % group_routes
    prefix_mask = (tl.full(index.shape, 1, tl.uint64) << local) - 1
    expert = tl.full(index.shape, 0, tl.int32)
    for bit in tl.static_range(expert_bits):
        plane = tl.load(planes + group * expert_bits + bit, valid, 0).to(tl.uint64)
        symbol_bit = ((plane >> local) & 1).to(tl.int32)
        expert |= symbol_bit << bit
        prefix_mask &= plane ^ (symbol_bit.to(tl.uint64) - 1)
    if group_routes == 32:
        prior = tl.inline_asm_elementwise("popc.b32 $0, $1;", "=r,r",
                                         [prefix_mask.to(tl.uint32)], dtype=tl.int32,
                                         is_pure=True, pack=1)
    else:
        prior = tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l",
                                         [prefix_mask], dtype=tl.int32, is_pure=True, pack=1)
    base = tl.load(bases + group * (1 << expert_bits) + expert, valid, 0).to(tl.int32)
    return base + prior


@triton.jit
def _expand_planes(planes, bases, destination, size: tl.constexpr, top_k: tl.constexpr,
                   expert_bits: tl.constexpr, group_routes: tl.constexpr,
                   block: tl.constexpr, expert_order: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = _plane_row(planes, bases, index, valid, expert_bits, group_routes)
    if expert_order:
        tl.store(destination + row, index // top_k, valid)
    else:
        tl.store(destination + index, row, valid)


def expand_planes(route, destination, top_k, *, expert_order):
    block = 128
    size = destination.numel()
    with torch.cuda.device(destination.device):
        _expand_planes[(triton.cdiv(size, block),)](
            route.planes, route.bases, destination, size, top_k,
            route.expert_bits, route.group_routes, block, expert_order,
        )
    return destination


def prepare_planes(ids, experts, *, group_routes=64):
    """Store slot-ordered bitplanes and checkpoint stable expert rows."""
    if (not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.int32, torch.int64)
            or not 2 <= experts <= 16 or not 1 <= ids.numel() <= 65536
            or group_routes not in (32, 64)):
        raise ValueError("Unsupported bit-sliced route shape")
    size = ids.numel()
    groups = triton.cdiv(size, group_routes)
    expert_bits = (experts - 1).bit_length()
    code_count = 1 << expert_bits
    plane_dtype = torch.uint32 if group_routes == 32 else torch.uint64
    planes = torch.empty((groups, expert_bits), device=ids.device, dtype=plane_dtype)
    bases = torch.empty((groups, code_count), device=ids.device, dtype=torch.uint16)
    ends = torch.empty(experts, device=ids.device, dtype=torch.int32)
    with torch.cuda.device(ids.device):
        _write_planes[(groups,)](ids, planes, bases, size, expert_bits, group_routes, num_warps=1 if group_routes == 32 else 2)
        _scan_plane_counts[(1,)](bases, ends, groups, triton.next_power_of_2(groups), experts, expert_bits)
    return PlaneRoute(None, ends, planes, bases, expert_bits, group_routes)
