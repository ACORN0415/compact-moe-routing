"""Order-free route: bit-packed combinadic ranks plus token-window checkpoints.

Each token's ascending expert set e_1 < ... < e_k is stored as the fixed-width
rank sum_i C(e_i, i) (positions counted from 1), packed back to back into
32-bit words. Probabilities move to ascending expert order. Lookups decode
ranks greedily with a binomial table: for i = k..1 the expert is the largest
e below the previous one with C(e, i) <= remaining rank.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class CombinadicRoute(NamedTuple):
    words: torch.Tensor  # int32, bit-packed ranks
    probs: torch.Tensor  # (tokens, top_k), ascending expert order
    offsets: torch.Tensor  # int32 (experts,)
    checkpoints: torch.Tensor  # uint16 (windows - 1, experts)
    table: torch.Tensor  # int64 (experts + 1, top_k + 1) binomials
    window_tokens: int
    top_k: int
    rank_bits: int


_TABLES = {}


def binomial_table(experts, top_k, device):
    """Cached so that graph capture reuses a table built outside the capture."""
    key = (experts, top_k, str(device))
    if key not in _TABLES:
        rows = [[math.comb(n, r) for r in range(top_k + 1)] for n in range(experts + 1)]
        _TABLES[key] = torch.tensor(rows, dtype=torch.int64, device=device)
    return _TABLES[key]


@triton.jit
def _decode(words, table, token, valid, rank_bits: tl.constexpr, experts: tl.constexpr,
            top_k: tl.constexpr, k_block: tl.constexpr, search_steps: tl.constexpr):
    """Return (tokens, k_block) ascending experts; padding columns hold `experts`."""
    bit = token.to(tl.int64) * rank_bits
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    w0 = tl.load(words + index, valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(words + index + 1, valid & (rank_bits + shift > 32), 0).to(tl.uint32).to(tl.int64)
    w2 = tl.load(words + index + 2, valid & (rank_bits + shift > 64), 0).to(tl.uint32).to(tl.int64)
    low = (w0 | (w1 << 32)).to(tl.uint64) >> shift.to(tl.uint64)
    high = tl.where(shift > 0, (w2.to(tl.uint64) << (64 - shift).to(tl.uint64)), 0)
    remaining = (low | high).to(tl.int64)
    if rank_bits < 64:
        remaining = remaining & ((tl.full((), 1, tl.int64) << rank_bits) - 1)
    column = tl.arange(0, k_block)
    out = tl.full((token.shape[0], k_block), experts, tl.int32)
    upper = tl.full(token.shape, experts, tl.int32)
    for i in tl.static_range(top_k, 0, -1):
        lo = tl.full(token.shape, i - 1, tl.int32)
        hi = upper - 1
        # Largest e in [lo, hi] with C(e, i) <= remaining; C(i - 1, i) = 0 always qualifies.
        for _ in tl.static_range(search_steps):
            mid = (lo + hi + 1) // 2
            value = tl.load(table + mid.to(tl.int64) * (top_k + 1) + i, valid & (mid <= hi), 0)
            take = (mid <= hi) & (value <= remaining)
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        remaining -= tl.load(table + lo.to(tl.int64) * (top_k + 1) + i, valid, 0)
        out = tl.where(column[None, :] == i - 1, lo[:, None], out)
        upper = lo
    return out


@triton.jit
def _prepare(ids, probs, words, sorted_probs, checkpoints, ends, table, tokens,
             top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr, expert_block: tl.constexpr,
             window_tokens: tl.constexpr, windows, token_block: tl.constexpr, rank_bits: tl.constexpr,
             route_block: tl.constexpr):
    window = tl.program_id(0)
    local = tl.arange(0, token_block)
    token = window * window_tokens + local
    valid = (local < window_tokens) & (token < tokens)
    column = tl.arange(0, k_block)
    slot_valid = valid[:, None] & (column[None, :] < top_k)
    e = tl.load(ids + token[:, None] * top_k + column[None, :], slot_valid, experts).to(tl.int32)
    p = tl.load(probs + token[:, None] * top_k + column[None, :], slot_valid, 0)
    # Canonical slot = number of the token's experts below this one.
    below = tl.sum((e[:, None, :] < e[:, :, None]).to(tl.int32), 2)
    tl.store(sorted_probs + token[:, None] * top_k + below, p, slot_valid)
    term = tl.load(table + e.to(tl.int64) * (top_k + 1) + below + 1, slot_valid, 0)
    rank = tl.sum(term, 1)
    bit = token.to(tl.int64) * rank_bits
    index = bit >> 5
    shift = bit & 31
    tl.atomic_or(words + index, (rank << shift).to(tl.int32), valid)
    tl.atomic_or(words + index + 1, (rank >> (32 - shift)).to(tl.int32), valid & (rank_bits + shift > 32))
    tl.atomic_or(words + index + 2, (rank >> (64 - shift)).to(tl.int32), valid & (rank_bits + shift > 64))
    route = tl.arange(0, route_block)
    route_valid = (route < window_tokens * top_k) & (window * window_tokens * top_k + route < tokens * top_k)
    flat = tl.load(ids + window * window_tokens * top_k + route, route_valid, 0).to(tl.int32)
    count = tl.histogram(flat, expert_block, mask=route_valid)
    expert = tl.arange(0, expert_block)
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
def _tile_rows(words, table, checkpoints, ends, first, tokens, rank_bits: tl.constexpr, experts: tl.constexpr,
               expert_block: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr,
               search_steps: tl.constexpr, window_tokens: tl.constexpr, tile_tokens: tl.constexpr,
               chunk: tl.constexpr):
    window = first // window_tokens
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (expert > 0) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert, (window > 0) & (expert < experts), 0).to(tl.int32)
    start = window * window_tokens
    for c in range(start, first, chunk):
        token = c + tl.arange(0, chunk)
        valid = token < first
        e = _decode(words, table, token, valid, rank_bits, experts, top_k, k_block, search_steps)
        # Padding columns decode to `experts`, which matches no expert lane.
        hit = (e[:, :, None] == expert[None, None, :]) & valid[:, None, None]
        base += tl.sum(tl.sum(hit.to(tl.int32), 1), 0)
    token = first + tl.arange(0, tile_tokens)
    valid = token < tokens
    e = _decode(words, table, token, valid, rank_bits, experts, top_k, k_block, search_steps)
    bits = tl.sum((e[:, :, None] == expert[None, None, :]).to(tl.int32), 1)
    rank = tl.cumsum(bits, 0) - bits
    rows = tl.sum(tl.where(e[:, :, None] == expert[None, None, :], base[None, None, :] + rank[:, None, :], 0), 2)
    return token, valid, e, rows


@triton.jit
def _expand(words, table, checkpoints, ends, destination, tokens, rank_bits: tl.constexpr, experts: tl.constexpr,
            expert_block: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr, search_steps: tl.constexpr,
            window_tokens: tl.constexpr, tile_tokens: tl.constexpr, chunk: tl.constexpr, expert_order: tl.constexpr):
    first = tl.program_id(0) * tile_tokens
    token, valid, e, rows = _tile_rows(words, table, checkpoints, ends, first, tokens, rank_bits, experts,
                                       expert_block, top_k, k_block, search_steps, window_tokens, tile_tokens, chunk)
    column = tl.arange(0, k_block)
    present = valid[:, None] & (column[None, :] < top_k)
    if expert_order:
        tl.store(destination + rows, tl.broadcast_to(token[:, None], rows.shape), present)
    else:
        tl.store(destination + token[:, None] * top_k + column[None, :], rows, present)


@triton.jit
def _combine(source, words, table, checkpoints, ends, probs, output, source_stride, tokens,
             rank_bits: tl.constexpr, experts: tl.constexpr, expert_block: tl.constexpr, top_k: tl.constexpr,
             k_block: tl.constexpr, search_steps: tl.constexpr, window_tokens: tl.constexpr,
             tile_tokens: tl.constexpr, chunk: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr):
    first = tl.program_id(0) * tile_tokens
    token, valid, e, rows = _tile_rows(words, table, checkpoints, ends, first, tokens, rank_bits, experts,
                                       expert_block, top_k, k_block, search_steps, window_tokens, tile_tokens, chunk)
    col = tl.program_id(1) * block + tl.arange(0, block)
    column = tl.arange(0, k_block)
    acc = tl.zeros((tile_tokens, block), tl.float32)
    for i in tl.static_range(top_k):
        row = tl.sum(tl.where(column[None, :] == i, rows, 0), 1)
        ok = valid[:, None] & (col[None, :] < hidden)
        value = tl.load(source + row[:, None].to(tl.int64) * source_stride + col[None, :], ok, 0)
        weight = tl.load(probs + token * top_k + i, valid, 0)
        acc = tl.fma(value.to(tl.float32), weight[:, None].to(tl.float32), acc)
    tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], acc, valid[:, None] & (col[None, :] < hidden))


def _meta(experts, top_k):
    return dict(experts=experts, expert_block=triton.next_power_of_2(experts), top_k=top_k,
                k_block=triton.next_power_of_2(top_k), search_steps=max(1, experts.bit_length()))


def prepare_combinadic_route(ids, probs, experts, *, window_tokens=512):
    tokens, top_k = ids.shape
    rank_bits = max(1, math.ceil(math.log2(math.comb(experts, top_k))))
    if not (1 <= top_k <= min(16, experts) and experts <= 256 and rank_bits <= 63
            and window_tokens in (32, 64, 128, 256, 512) and 1 <= tokens <= 65536 and probs.shape == ids.shape):
        raise ValueError("unsupported combinadic route shape")
    ids, probs = ids.contiguous(), probs.contiguous()
    windows = triton.cdiv(tokens, window_tokens)
    words = torch.zeros(triton.cdiv(tokens * rank_bits, 32) + 2, dtype=torch.int32, device=ids.device)
    sorted_probs = torch.empty_like(probs)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16, device=ids.device)
    ends = torch.empty(experts, dtype=torch.int32, device=ids.device)
    table = binomial_table(experts, top_k, ids.device)
    m = _meta(experts, top_k)
    _prepare[(windows,)](ids, probs, words, sorted_probs, checkpoints, ends, table, tokens, top_k, m["k_block"],
                         experts, m["expert_block"], window_tokens, windows, window_tokens, rank_bits,
                         triton.next_power_of_2(window_tokens * top_k))
    if windows > 1:
        _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows - 1))
    _scan_ends[(1,)](ends, experts, m["expert_block"])
    return CombinadicRoute(words, sorted_probs, ends, checkpoints, table, window_tokens, top_k, rank_bits)


def decode_ranks(route, tokens):
    """Debug helper: decode every token's ascending expert set."""
    experts = route.offsets.numel()
    out = torch.empty(tokens, route.top_k, dtype=torch.int32, device=route.words.device)
    _decode_kernel[(triton.cdiv(tokens, 64),)](route.words, route.table, out, tokens, route.rank_bits,
                                               **_meta(experts, route.top_k), block=64)
    return out


@triton.jit
def _decode_kernel(words, table, out, tokens, rank_bits: tl.constexpr, experts: tl.constexpr,
                   expert_block: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr,
                   search_steps: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    e = _decode(words, table, token, valid, rank_bits, experts, top_k, k_block, search_steps)
    column = tl.arange(0, k_block)
    tl.store(out + token[:, None] * top_k + column[None, :], e, valid[:, None] & (column[None, :] < top_k))


def expand_combinadic_route(route, tokens, *, expert_order, tile_tokens=16, chunk=32):
    experts = route.offsets.numel()
    destination = torch.empty(tokens * route.top_k, dtype=torch.int32, device=route.words.device)
    tile = min(tile_tokens, route.window_tokens)
    _expand[(triton.cdiv(tokens, tile),)](route.words, route.table, route.checkpoints, route.offsets, destination,
                                          tokens, route.rank_bits, **_meta(experts, route.top_k),
                                          window_tokens=route.window_tokens, tile_tokens=tile, chunk=chunk,
                                          expert_order=expert_order)
    return destination


def combine_combinadic_route(source, route, tokens, *, tile_tokens=8, block=128, chunk=32):
    experts = route.offsets.numel()
    hidden = source.shape[1]
    output = source.new_empty((tokens, hidden))
    _combine[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block))](
        source, route.words, route.table, route.checkpoints, route.offsets, route.probs, output, source.stride(0),
        tokens, route.rank_bits, **_meta(experts, route.top_k), window_tokens=route.window_tokens,
        tile_tokens=tile_tokens, chunk=chunk, hidden=hidden, block=block)
    return output


# Staged lookups: decode every token once into a temporary ID workspace, then
# reuse the slot-ordered checkpoint kernels. Checkpoints depend only on window
# counts, so the combinadic route's checkpoints serve the decoded IDs as-is.

def workspace_dtype(experts):
    # The checkpoint tile pads loads with `experts`, which must stay representable.
    return torch.uint8 if experts < 256 else torch.int16


def decode_to_workspace(route, tokens, workspace=None):
    experts = route.offsets.numel()
    if workspace is None:
        workspace = torch.empty(tokens, route.top_k, dtype=workspace_dtype(experts), device=route.words.device)
    _decode_kernel[(triton.cdiv(tokens, 64),)](route.words, route.table, workspace, tokens, route.rank_bits,
                                               **_meta(experts, route.top_k), block=64)
    return workspace


def checkpoint_view(route):
    from experiments.compact_moe_route.checkpoint_route import CheckpointRoute
    return CheckpointRoute(route.offsets, route.checkpoints, route.window_tokens)


def expand_staged(route, tokens, *, expert_order, workspace=None, destination=None):
    from experiments.compact_moe_route.checkpoint_route import expand_checkpoints
    ids = decode_to_workspace(route, tokens, workspace)
    if destination is None:
        destination = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
    return expand_checkpoints(ids, checkpoint_view(route), destination, expert_order=expert_order)


def combine_staged(source, route, tokens, *, workspace=None):
    from experiments.compact_moe_route.checkpoint_route import combine_checkpoints
    ids = decode_to_workspace(route, tokens, workspace)
    return combine_checkpoints(source, ids, route.probs, checkpoint_view(route))
