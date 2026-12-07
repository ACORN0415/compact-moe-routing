"""Backward lookups of the MoE combine, read from the stored routes.

The forward combine is out[t] = sum_s probs[t, s] * source[row(t, s)]. Its
backward pass needs, for the upstream gradient g:

    grad_source[row(t, s)] = probs[t, s] * g[t]          (one write per row)
    grad_probs[t, s]       = <source[row(t, s)], g[t]>    (one dot product per slot)

A route is held between the forward and the backward pass, so this is where
its resident bytes are paid for. Every format computes row(t, s) with its
forward kernels' logic and then runs the same scatter and dot code, so all
formats return bitwise identical tensors.
"""

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route import prob_order_route, ranked_mask_route
from experiments.compact_moe_route.packed_checkpoint_route import _rows, _use_word_prefix, _word_block
from experiments.compact_moe_route.packed_ids import id_bits
from experiments.compact_moe_route.prob_order_route import _mask_slot_rows, _tile_slots
from experiments.compact_moe_route.ranked_mask_route import _slot_rows as _ranked_slot_rows


@triton.jit
def _scatter_dot(source, grad_out, grad_source, grad_probs, token, active, row, weight, source_stride,
                 top_k: tl.constexpr, k_block: tl.constexpr, tile_tokens: tl.constexpr, hidden: tl.constexpr,
                 block: tl.constexpr, blocks: tl.constexpr):
    """row and weight are (tile_tokens, k_block) in router slot order."""
    column = tl.arange(0, k_block)
    dot = tl.zeros((tile_tokens, k_block), tl.float32)
    for c in range(blocks):
        col = c * block + tl.arange(0, block)
        valid = active[:, None] & (col[None, :] < hidden)
        g = tl.load(grad_out + token[:, None].to(tl.int64) * hidden + col[None, :], valid, 0).to(tl.float32)
        for s in tl.static_range(top_k):
            r = tl.sum(tl.where(column[None, :] == s, row, 0), axis=1).to(tl.int64)
            w = tl.sum(tl.where(column[None, :] == s, weight, 0.0), axis=1)
            tl.store(grad_source + r[:, None] * hidden + col[None, :], (g * w[:, None]).to(grad_source.dtype.element_ty),
                     valid)
            v = tl.load(source + r[:, None] * source_stride + col[None, :], valid, 0).to(tl.float32)
            dot += tl.where(column[None, :] == s, tl.sum(v * g, axis=1)[:, None], 0.0)
    tl.store(grad_probs + token[:, None] * top_k + column[None, :], dot.to(grad_probs.dtype.element_ty),
             active[:, None] & (column[None, :] < top_k))


@triton.jit
def _backward_inverse(source, grad_out, grad_source, grad_probs, inverse, probs, source_stride, tokens,
                      top_k: tl.constexpr, k_block: tl.constexpr, tile_tokens: tl.constexpr, hidden: tl.constexpr,
                      block: tl.constexpr, blocks: tl.constexpr):
    token = tl.program_id(0) * tile_tokens + tl.arange(0, tile_tokens)
    active = token < tokens
    column = tl.arange(0, k_block)
    present = active[:, None] & (column[None, :] < top_k)
    address = token[:, None] * top_k + column[None, :]
    row = tl.load(inverse + address, present, 0).to(tl.int32)
    weight = tl.load(probs + address, present, 0).to(tl.float32)
    _scatter_dot(source, grad_out, grad_source, grad_probs, token, active, row, weight, source_stride, top_k, k_block,
                 tile_tokens, hidden, block, blocks)


@triton.jit
def _backward_ids(source, grad_out, grad_source, grad_probs, ids, checkpoints, ends, probs, source_stride, tokens,
                  top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr, expert_block: tl.constexpr,
                  window_routes: tl.constexpr, window_block: tl.constexpr, tile_tokens: tl.constexpr,
                  tile_block: tl.constexpr, row_bits: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr,
                  blocks: tl.constexpr, bits: tl.constexpr, per_word: tl.constexpr, word_block: tl.constexpr,
                  word_prefix: tl.constexpr, window_words: tl.constexpr):
    """Checkpoint route with UInt8/int32 IDs (bits == 0) or bit-packed words."""
    tile_routes: tl.constexpr = tile_tokens * top_k
    start = tl.program_id(0) * tile_routes
    slot, rows, valid = _rows(ids, checkpoints, ends, start, tokens * top_k, experts, window_routes, window_block,
                              tile_routes, tile_block, expert_block, bits, per_word, word_block, word_prefix,
                              window_words)
    ordered = tl.sort(tl.where(valid, (slot << row_bits) | rows, 0x7fffffff), descending=False)
    token_in_tile = tl.arange(0, tile_tokens)
    token = tl.program_id(0) * tile_tokens + token_in_tile
    active = token < tokens
    column = tl.arange(0, k_block)
    row = tl.zeros((tile_tokens, k_block), tl.int32)
    for i in tl.static_range(top_k):
        picked = tl.gather(ordered, token_in_tile * top_k + i, 0) & ((1 << row_bits) - 1)
        row = tl.where(column[None, :] == i, picked[:, None], row)
    weight = tl.load(probs + token[:, None] * top_k + column[None, :], active[:, None] & (column[None, :] < top_k),
                     0).to(tl.float32)
    _scatter_dot(source, grad_out, grad_source, grad_probs, token, active, row, weight, source_stride, top_k, k_block,
                 tile_tokens, hidden, block, blocks)


@triton.jit
def _backward_mask(source, grad_out, grad_source, grad_probs, masks, checkpoints, ends, probs, flips, exceptions, count,
                   source_stride, tokens, top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr,
                   expert_block: tl.constexpr, window_tokens: tl.constexpr, tile_tokens: tl.constexpr,
                   hidden: tl.constexpr, block: tl.constexpr, blocks: tl.constexpr, tie_bits: tl.constexpr,
                   capacity: tl.constexpr, arena_block: tl.constexpr):
    """Bit-mask probability-order route: rows by population counts, slots from the stored probabilities."""
    token, canon = _mask_slot_rows(masks, checkpoints, ends, tl.program_id(0) * tile_tokens, tokens, experts,
                                   window_tokens, tile_tokens, expert_block, window_tokens, top_k, k_block)
    active = token < tokens
    rank, p, present = _tile_slots(probs, flips, exceptions, count, token, active, top_k, k_block, tile_tokens,
                                   capacity, arena_block, tie_bits, True)
    column = tl.arange(0, k_block)
    row = tl.zeros((tile_tokens, k_block), tl.int32)
    weight = tl.zeros((tile_tokens, k_block), tl.float32)
    for s in tl.static_range(top_k):
        pick = present & (rank == s)
        row = tl.where(column[None, :] == s, tl.sum(tl.where(pick, canon, 0), axis=1)[:, None], row)
        weight = tl.where(column[None, :] == s, tl.sum(tl.where(pick, p, 0.0), axis=1)[:, None], weight)
    _scatter_dot(source, grad_out, grad_source, grad_probs, token, active, row, weight, source_stride, top_k, k_block,
                 tile_tokens, hidden, block, blocks)


@triton.jit
def _backward_ranked(source, grad_out, grad_source, grad_probs, words, table, checkpoints, ends, probs, flips,
                     exceptions, count, source_stride, tokens, top_k: tl.constexpr, k_block: tl.constexpr,
                     experts: tl.constexpr, expert_block: tl.constexpr, window_tokens: tl.constexpr,
                     tile_tokens: tl.constexpr, width: tl.constexpr, classes: tl.constexpr,
                     two_halves: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr, blocks: tl.constexpr,
                     tie_bits: tl.constexpr, capacity: tl.constexpr, arena_block: tl.constexpr):
    """Ranked-mask probability-order route: _backward_mask with the masks decoded from their ranks."""
    token, canon = _ranked_slot_rows(words, table, checkpoints, ends, tl.program_id(0) * tile_tokens, tokens,
                                     experts, window_tokens, tile_tokens, expert_block, window_tokens, width, top_k,
                                     k_block, classes, two_halves)
    active = token < tokens
    rank, p, present = _tile_slots(probs, flips, exceptions, count, token, active, top_k, k_block, tile_tokens,
                                   capacity, arena_block, tie_bits, True)
    column = tl.arange(0, k_block)
    row = tl.zeros((tile_tokens, k_block), tl.int32)
    weight = tl.zeros((tile_tokens, k_block), tl.float32)
    for s in tl.static_range(top_k):
        pick = present & (rank == s)
        row = tl.where(column[None, :] == s, tl.sum(tl.where(pick, canon, 0), axis=1)[:, None], row)
        weight = tl.where(column[None, :] == s, tl.sum(tl.where(pick, p, 0.0), axis=1)[:, None], weight)
    _scatter_dot(source, grad_out, grad_source, grad_probs, token, active, row, weight, source_stride, top_k, k_block,
                 tile_tokens, hidden, block, blocks)


def _outputs(source, grad_out, top_k, probs_dtype):
    tokens = grad_out.shape[0]
    return (torch.empty((tokens * top_k, source.shape[1]), dtype=source.dtype, device=source.device),
            torch.empty((tokens, top_k), dtype=probs_dtype, device=source.device))


def backward_inverse(source, grad_out, inverse, probs, *, tile_tokens=8, block=128):
    """Baseline: the explicit slot-to-row map (mixed arrays, or a rank map built from any route)."""
    tokens, top_k = probs.shape
    hidden = source.shape[1]
    grad_source, grad_probs = _outputs(source, grad_out, top_k, probs.dtype)
    _backward_inverse[(triton.cdiv(tokens, tile_tokens),)](
        source, grad_out, grad_source, grad_probs, inverse, probs, source.stride(0), tokens, top_k,
        triton.next_power_of_2(top_k), tile_tokens, hidden, block, triton.cdiv(hidden, block))
    return grad_source, grad_probs


def backward_checkpoints(source, grad_out, ids, probs, route, *, packed=False, tile_tokens=8, block=128):
    """ids: the router's (tokens, top_k) IDs, or the packed words when packed=True."""
    tokens, top_k = probs.shape
    experts, hidden = route.offsets.numel(), source.shape[1]
    bits = id_bits(experts) if packed else 0
    per_word = 32 // bits if packed else 1
    window_routes = route.window_tokens * top_k
    grad_source, grad_probs = _outputs(source, grad_out, top_k, probs.dtype)
    _backward_ids[(triton.cdiv(tokens, tile_tokens),)](
        source, grad_out, grad_source, grad_probs, ids, route.checkpoints, route.offsets, probs, source.stride(0),
        tokens, top_k, triton.next_power_of_2(top_k), experts, triton.next_power_of_2(experts), window_routes,
        triton.next_power_of_2(window_routes), tile_tokens, triton.next_power_of_2(tile_tokens * top_k),
        (tokens * top_k - 1).bit_length(), hidden, block, triton.cdiv(hidden, block), bits, per_word,
        _word_block(window_routes, per_word), packed and _use_word_prefix(None, window_routes),
        triton.cdiv(window_routes, per_word))
    return grad_source, grad_probs


def backward_prob_order(source, grad_out, route, *, tile_tokens=8, block=128):
    """Bit-mask or ranked-mask probability-order route; each tile scans the exception entries in use."""
    base = route.base
    capacity = route.exceptions.numel()
    ranked = prob_order_route._is_ranked(route)
    if not (ranked or prob_order_route._is_mask(route)):
        raise ValueError("backward lookups need bit-mask or ranked-mask sets")
    tokens, top_k = base.probs.shape
    experts, hidden = base.offsets.numel(), source.shape[1]
    tie_bits = route.flips is not None
    grad_source, grad_probs = _outputs(source, grad_out, top_k, base.probs.dtype)
    if ranked:
        _backward_ranked[(triton.cdiv(tokens, tile_tokens),)](
            source, grad_out, grad_source, grad_probs, base.words, base.table, base.checkpoints, base.offsets,
            base.probs, route.flips if tie_bits else route.count, route.exceptions, route.count, source.stride(0),
            tokens, top_k, triton.next_power_of_2(top_k), experts, triton.next_power_of_2(experts),
            base.window_tokens, tile_tokens, base.width, ranked_mask_route.class_constants(experts, top_k),
            experts > 16, hidden, block, triton.cdiv(hidden, block), tie_bits, capacity,
            min(64, triton.next_power_of_2(capacity)))
        return grad_source, grad_probs
    _backward_mask[(triton.cdiv(tokens, tile_tokens),)](
        source, grad_out, grad_source, grad_probs, base.masks, base.checkpoints, base.offsets, base.probs,
        route.flips if tie_bits else route.count, route.exceptions, route.count, source.stride(0), tokens, top_k,
        triton.next_power_of_2(top_k), experts, triton.next_power_of_2(experts), base.window_tokens, tile_tokens,
        hidden, block, triton.cdiv(hidden, block), tie_bits, capacity, min(64, triton.next_power_of_2(capacity)))
    return grad_source, grad_probs
