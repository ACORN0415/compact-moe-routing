"""Order-free route: one expert mask per token plus token-window checkpoints.

Preparation turns the router's top-k IDs into a 32-bit expert mask per token,
moves each token's probabilities into ascending expert order, and stores
every expert's running count at internal window boundaries. After that the
router IDs are no longer needed. A lookup tile expands its tokens' masks
into a token-by-expert bit matrix. A cumulative sum over tokens gives each
assignment's rank within its expert. A cumulative sum over experts gives its
position in the canonical (ascending expert) slot order. No sort is needed.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class MaskRoute(NamedTuple):
    masks: torch.Tensor  # int32 (tokens,)
    probs: torch.Tensor  # (tokens, top_k), ascending expert order
    offsets: torch.Tensor  # int32 (experts,), inclusive expert ends
    checkpoints: torch.Tensor  # uint16 (windows - 1, experts)
    window_tokens: int
    top_k: int


@triton.jit
def _bits(masks, token, valid, experts: tl.constexpr, expert_block: tl.constexpr):
    word = tl.load(masks + token, valid, 0).to(tl.int32)  # masks may be uint8 or uint16 for few experts
    expert = tl.arange(0, expert_block)
    return ((word[:, None] >> expert[None, :]) & 1) * ((expert[None, :] < experts) & valid[:, None])


@triton.jit
def _prepare_masks(ids, probs, masks, sorted_probs, checkpoints, ends, tokens,
                   top_k: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr,
                   windows, token_block: tl.constexpr, expert_block: tl.constexpr):
    window = tl.program_id(0)
    token = window * window_tokens + tl.arange(0, token_block)
    valid = (tl.arange(0, token_block) < window_tokens) & (token < tokens)
    word = tl.zeros((token_block,), tl.int32)
    for i in tl.static_range(top_k):
        word |= (1 << tl.load(ids + token * top_k + i, valid, 0).to(tl.int32))
    tl.store(masks + token, word, valid)
    for i in tl.static_range(top_k):
        e = tl.load(ids + token * top_k + i, valid, 0).to(tl.int32)
        below = word & ((1 << e) - 1)
        slot = tl.zeros_like(below)
        for b in tl.static_range(32):
            slot += (below >> b) & 1
        tl.store(sorted_probs + token * top_k + slot, tl.load(probs + token * top_k + i, valid, 0), valid)
    expert = tl.arange(0, expert_block)
    count = tl.sum(((word[:, None] >> expert[None, :]) & 1) * valid[:, None].to(tl.int32), 0)
    if window == windows - 1:
        tl.store(ends + expert, count, expert < experts)
    else:
        tl.store(checkpoints + window * experts + expert, count, expert < experts)


@triton.jit
def _scan_checkpoints(checkpoints, ends, experts: tl.constexpr, windows, block: tl.constexpr):
    expert = tl.program_id(0)
    window = tl.arange(0, block)
    address = checkpoints + window * experts + expert
    count = tl.load(address, window < windows - 1, 0).to(tl.int32)
    tl.store(address, tl.cumsum(count), window < windows - 1)
    tl.store(ends + expert, tl.load(ends + expert) + tl.sum(count))


@triton.jit
def _scan_ends(ends, experts: tl.constexpr, block: tl.constexpr):
    expert = tl.arange(0, block)
    counts = tl.load(ends + expert, expert < experts, 0)
    tl.store(ends + expert, tl.cumsum(counts), expert < experts)


@triton.jit
def _tile_rows(masks, checkpoints, ends, first, tokens, experts: tl.constexpr, window_tokens: tl.constexpr,
               tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr):
    """Rows (token, expert) of a tile, its bit matrix and its canonical slots."""
    window = first // window_tokens
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (expert > 0) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert, (window > 0) & (expert < experts), 0).to(tl.int32)
    if tile_tokens < window_tokens:
        prior = first % window_tokens
        if prior != 0:
            local = tl.arange(0, window_block)
            earlier = local < prior
            base += tl.sum(_bits(masks, first - prior + local, earlier, experts, expert_block), 0)
    token = first + tl.arange(0, tile_tokens)
    bits = _bits(masks, token, token < tokens, experts, expert_block)
    rank = tl.cumsum(bits, 0) - bits
    slot = tl.cumsum(bits, 1) - bits
    return token, bits, base[None, :] + rank, slot


@triton.jit
def _expand(masks, checkpoints, ends, destination, tokens, experts: tl.constexpr, window_tokens: tl.constexpr,
            tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
            top_k: tl.constexpr, expert_order: tl.constexpr):
    first = tl.program_id(0) * tile_tokens
    token, bits, rows, slot = _tile_rows(masks, checkpoints, ends, first, tokens, experts, window_tokens,
                                         tile_tokens, expert_block, window_block)
    present = bits != 0
    if expert_order:
        tl.store(destination + rows, tl.broadcast_to(token[:, None], rows.shape), present)
    else:
        tl.store(destination + token[:, None] * top_k + slot, rows, present)


@triton.jit
def _combine(source, masks, checkpoints, ends, probs, output, source_stride, tokens,
             top_k: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr,
             tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
             hidden: tl.constexpr, block: tl.constexpr):
    first = tl.program_id(0) * tile_tokens
    token, bits, rows, slot = _tile_rows(masks, checkpoints, ends, first, tokens, experts, window_tokens,
                                         tile_tokens, expert_block, window_block)
    active = token < tokens
    col = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.zeros((tile_tokens, block), tl.float32)
    expert = tl.arange(0, expert_block)
    for e in tl.static_range(experts):
        pick = expert[None, :] == e
        present = tl.sum(tl.where(pick, bits, 0), 1) != 0
        row = tl.sum(tl.where(pick, rows, 0), 1)
        s = tl.sum(tl.where(pick, slot, 0), 1)
        valid = present[:, None] & (col[None, :] < hidden)
        value = tl.load(source + row[:, None].to(tl.int64) * source_stride + col[None, :], valid, 0)
        weight = tl.load(probs + token * top_k + s, present & active, 0)
        acc = tl.where(valid, tl.fma(value.to(tl.float32), weight[:, None].to(tl.float32), acc), acc)
    tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], acc,
             active[:, None] & (col[None, :] < hidden))


def prepare_mask_route(ids, probs, experts, *, window_tokens=512):
    tokens, top_k = ids.shape
    if not (1 <= experts <= 32 and 1 <= top_k <= experts and window_tokens in (32, 64, 128, 256, 512)
            and 1 <= tokens <= 65536 and ids.is_contiguous() and probs.shape == ids.shape):
        raise ValueError("unsupported mask route shape")
    probs = probs.contiguous()
    windows = triton.cdiv(tokens, window_tokens)
    masks = torch.empty(tokens, dtype=torch.int32, device=ids.device)
    sorted_probs = torch.empty_like(probs)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16, device=ids.device)
    ends = torch.empty(experts, dtype=torch.int32, device=ids.device)
    expert_block = triton.next_power_of_2(experts)
    _prepare_masks[(windows,)](ids, probs, masks, sorted_probs, checkpoints, ends, tokens, top_k, experts,
                               window_tokens, windows, window_tokens, expert_block)
    if windows > 1:
        _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows - 1))
    _scan_ends[(1,)](ends, experts, expert_block)
    return MaskRoute(masks, sorted_probs, ends, checkpoints, window_tokens, top_k)


def _tile(route):
    return min(route.window_tokens, 64)


def expand_mask_route(route, *, expert_order):
    tokens = route.masks.numel()
    experts = route.offsets.numel()
    destination = torch.empty(tokens * route.top_k, dtype=torch.int32, device=route.masks.device)
    tile = _tile(route)
    _expand[(triton.cdiv(tokens, tile),)](route.masks, route.checkpoints, route.offsets, destination, tokens,
                                          experts, route.window_tokens, tile, triton.next_power_of_2(experts),
                                          route.window_tokens, route.top_k, expert_order)
    return destination


def combine_mask_route(source, route, *, tile_tokens=8, block=128):
    tokens = route.masks.numel()
    experts = route.offsets.numel()
    hidden = source.shape[1]
    output = source.new_empty((tokens, hidden))
    _combine[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block))](
        source, route.masks, route.checkpoints, route.offsets, route.probs, output, source.stride(0), tokens,
        route.top_k, experts, route.window_tokens, tile_tokens, triton.next_power_of_2(experts),
        route.window_tokens, hidden, block)
    return output
