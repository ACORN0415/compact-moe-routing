"""Strictly lossless routes that recover slot order from the probabilities.

The order-free routes (window alphabet, section 16) store each token's expert
set and its probabilities in ascending expert order. They drop the router's
slot order, so the combine adds a token's rows in a different order.

Routers emit slots in descending score order. This route therefore restores
the slot order at lookup time by sorting each token's stored probabilities in
descending order, with ties broken by ascending expert ID. Tokens whose real
slot order differs from that rule (ties in the stored dtype, or any router
that does not sort) are kept as exceptions: one int64 per token holding the
token index and, for every slot, the position of its expert in ascending
expert order (4 bits per slot). Lookups rebuild the exact (tokens, top_k) ID
and probability tensors in slot order, then run the unchanged checkpoint
lookups. Correctness never depends on the descending-order assumption; only
the exception count does.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route import alphabet_route
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints


class ProbOrderRoute(NamedTuple):
    base: alphabet_route.AlphabetRoute  # sets as window-alphabet ranks, probabilities in ascending expert order
    exceptions: torch.Tensor  # int64 (capacity + 1,): token << 32 | 4-bit positions per slot
    count: torch.Tensor  # int32 (1,): exceptions found; lookups are valid only if count <= capacity


@triton.jit
def _exception_codes(ids, probs, codes, tokens, top_k: tl.constexpr, k_block: tl.constexpr, tile: tl.constexpr):
    token = tl.program_id(0) * tile + tl.arange(0, tile)
    slot = tl.arange(0, k_block)
    valid = (token[:, None] < tokens) & (slot[None, :] < top_k)
    address = token[:, None] * top_k + slot[None, :]
    e = tl.load(ids + address, valid, 0).to(tl.int32)
    p = tl.load(probs + address, valid, 0).to(tl.float32)
    position = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other = tl.load(ids + token * top_k + i, token < tokens, 0).to(tl.int32)
        position += (other[:, None] < e).to(tl.int32)
    rank = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other_p = tl.load(probs + token * top_k + i, token < tokens, 0).to(tl.float32)
        other = tl.load(ids + token * top_k + i, token < tokens, 0).to(tl.int32)
        before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] < e))
        rank += before.to(tl.int32)
    differs = tl.sum((valid & (rank != slot[None, :])).to(tl.int32), axis=1) != 0
    packed = tl.sum(tl.where(valid, position.to(tl.int64) << (4 * slot[None, :]).to(tl.int64), 0), axis=1)
    code = tl.where(differs, (token.to(tl.int64) << 32) | packed, -1)
    tl.store(codes + token, code, token < tokens)


@triton.jit
def _restore(sorted_ids, sorted_probs, slot_ids, slot_probs, tokens, top_k: tl.constexpr, k_block: tl.constexpr,
             tile: tl.constexpr):
    token = tl.program_id(0) * tile + tl.arange(0, tile)
    column = tl.arange(0, k_block)
    valid = (token[:, None] < tokens) & (column[None, :] < top_k)
    address = token[:, None] * top_k + column[None, :]
    e = tl.load(sorted_ids + address, valid, 0)
    raw = tl.load(sorted_probs + address, valid, 0)
    p = raw.to(tl.float32)
    rank = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other = tl.load(sorted_probs + token * top_k + i, token < tokens, 0).to(tl.float32)
        before = (other[:, None] > p) | ((other[:, None] == p) & (i < column[None, :]))
        rank += before.to(tl.int32)
    target = token[:, None] * top_k + rank
    tl.store(slot_ids + target, e, valid)
    tl.store(slot_probs + target, raw, valid)


@triton.jit
def _patch(sorted_ids, sorted_probs, slot_ids, slot_probs, exceptions, count, top_k: tl.constexpr,
           k_block: tl.constexpr):
    index = tl.program_id(0)
    if index < tl.load(count):
        code = tl.load(exceptions + index)
        token = (code >> 32).to(tl.int32)
        slot = tl.arange(0, k_block)
        position = ((code >> (4 * slot).to(tl.int64)) & 15).to(tl.int32)
        valid = slot < top_k
        e = tl.load(sorted_ids + token * top_k + position, valid, 0)
        p = tl.load(sorted_probs + token * top_k + position, valid, 0)
        tl.store(slot_ids + token * top_k + slot, e, valid)
        tl.store(slot_probs + token * top_k + slot, p, valid)


def prepare_prob_order_route(ids, probs, experts, *, window_tokens=512, capacity=None):
    tokens, top_k = ids.shape
    if top_k > 8:
        raise ValueError("exception codes hold at most 8 slots")
    if capacity is None:
        capacity = max(16, tokens // 16)
    ids, probs = ids.contiguous(), probs.contiguous()
    base = alphabet_route.prepare_alphabet_route(ids, probs, experts, window_tokens=window_tokens)
    codes = torch.empty(tokens, dtype=torch.int64, device=ids.device)
    _exception_codes[(triton.cdiv(tokens, 64),)](ids, probs, codes, tokens, top_k, triton.next_power_of_2(top_k), 64)
    flagged = codes >= 0
    index = flagged.cumsum(0) - 1
    target = torch.where(flagged & (index < capacity), index, capacity)
    exceptions = torch.zeros(capacity + 1, dtype=torch.int64, device=ids.device).scatter_(0, target, codes)
    return ProbOrderRoute(base, exceptions, flagged.sum(dtype=torch.int32).reshape(1))


def resident_bytes(route, *, allocated=False):
    """Base route plus the exceptions in use (or the whole arena with allocated=True)."""
    capacity = route.exceptions.numel() - 1
    used = capacity if allocated else min(int(route.count), capacity)
    return alphabet_route.resident_bytes(route.base) + 8 * used + route.count.nbytes


def workspaces(route, tokens):
    """Transient lookup buffers; allocate once outside a captured graph."""
    base = route.base
    experts = base.offsets.numel()
    windows = base.bit_offsets.numel() - 1
    device = base.words.device
    dtype = alphabet_route.workspace_dtype(experts)
    return dict(sorted_ids=torch.empty(tokens, base.top_k, dtype=dtype, device=device),
                slot_ids=torch.empty(tokens, base.top_k, dtype=dtype, device=device),
                slot_probs=torch.empty_like(base.probs),
                alphabet=torch.empty((windows, experts), dtype=torch.int32, device=device),
                sizes=torch.empty(windows + 1, dtype=torch.int32, device=device))


def restore(route, tokens, space):
    """Rebuild the router's ID and probability tensors in slot order."""
    base = route.base
    top_k = base.top_k
    k_block = triton.next_power_of_2(top_k)
    alphabet_route.decode_to_workspace(base, tokens, space["sorted_ids"], space["alphabet"], space["sizes"])
    _restore[(triton.cdiv(tokens, 64),)](space["sorted_ids"], base.probs, space["slot_ids"], space["slot_probs"],
                                         tokens, top_k, k_block, 64)
    _patch[(route.exceptions.numel() - 1,)](space["sorted_ids"], base.probs, space["slot_ids"], space["slot_probs"],
                                            route.exceptions, route.count, top_k, k_block)
    return space["slot_ids"], space["slot_probs"]


def expand_prob_order(route, tokens, space, destination, *, expert_order):
    """FC1 map (expert_order=True) or the slot-order rank map."""
    base = route.base
    if expert_order:  # the stable expert-major map does not depend on slot order
        ids = alphabet_route.decode_to_workspace(base, tokens, space["sorted_ids"], space["alphabet"], space["sizes"])
    else:
        ids, _ = restore(route, tokens, space)
    return expand_checkpoints(ids, alphabet_route.checkpoint_view(base), destination, expert_order=expert_order,
                              tile_tokens="auto")


def combine_prob_order(source, route, tokens, space):
    ids, probs = restore(route, tokens, space)
    return combine_checkpoints(source, ids, probs, alphabet_route.checkpoint_view(route.base))
