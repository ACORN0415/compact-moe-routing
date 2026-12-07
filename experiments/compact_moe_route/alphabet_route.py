"""Order-free route: combinadic ranks over each window's active-expert alphabet.

A window's active experts (count > 0) follow from the checkpoints the route
keeps anyway. Each token's ascending expert set is ranked among C(a_w, k)
subsets of the window's a_w active experts, using local expert indices.
Ranks in window w have a fixed width, and `bit_offsets[w]` (int32, windows + 1)
gives each window's first bit, so token t starts at
bit_offsets[w] + (t - w * W) * width_w with
width_w = (bit_offsets[w + 1] - bit_offsets[w]) / tokens_in_w.

Lookups are staged as in section 13: rebuild each window's active list from
the checkpoints, decode every token once into a UInt8/Int16 ID workspace,
then run the slot-ordered checkpoint kernels.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.combinadic_route import _scan_checkpoints, _scan_ends, binomial_table, workspace_dtype


class AlphabetRoute(NamedTuple):
    words: torch.Tensor  # int32, bit-packed local ranks
    bit_offsets: torch.Tensor  # int32 (windows + 1,)
    probs: torch.Tensor  # (tokens, top_k), ascending expert order
    offsets: torch.Tensor  # int32 (experts,)
    checkpoints: torch.Tensor  # uint16 (windows - 1, experts)
    table: torch.Tensor  # int64 (experts + 1, top_k + 1) binomials
    widths: torch.Tensor  # int32 (experts + 1,): ceil(log2 C(a, k)), 0 when C(a, k) <= 1
    window_tokens: int
    top_k: int


_WIDTHS = {}


def width_table(experts, top_k, device):
    key = (experts, top_k, str(device))
    if key not in _WIDTHS:
        rows = [math.ceil(math.log2(math.comb(a, top_k))) if math.comb(a, top_k) > 1 else 0 for a in range(experts + 1)]
        _WIDTHS[key] = torch.tensor(rows, dtype=torch.int32, device=device)
    return _WIDTHS[key]


@triton.jit
def _count(ids, checkpoints, ends, local, bits, widths, tokens, top_k: tl.constexpr, experts: tl.constexpr,
           expert_block: tl.constexpr, window_tokens: tl.constexpr, windows, route_block: tl.constexpr):
    window = tl.program_id(0)
    route = tl.arange(0, route_block)
    route_valid = (route < window_tokens * top_k) & (window * window_tokens * top_k + route < tokens * top_k)
    flat = tl.load(ids + window * window_tokens * top_k + route, route_valid, 0).to(tl.int32)
    count = tl.histogram(flat, expert_block, mask=route_valid)
    expert = tl.arange(0, expert_block)
    if window == windows - 1:
        tl.store(ends + expert, count, expert < experts)
    else:
        tl.store(checkpoints + window * experts + expert, count, expert < experts)
    active = (count > 0).to(tl.int32)
    tl.store(local + window * experts + expert, tl.cumsum(active) - active, expert < experts)
    n = tl.minimum(tokens - window * window_tokens, window_tokens)
    tl.store(bits + window + 1, tl.load(widths + tl.sum(active)) * n)
    if window == 0:
        tl.store(bits, 0)


@triton.jit
def _pack(ids, probs, words, sorted_probs, local, bit_offsets, table, tokens, top_k: tl.constexpr,
          k_block: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr, token_block: tl.constexpr):
    window = tl.program_id(0)
    offset = tl.arange(0, token_block)
    token = window * window_tokens + offset
    valid = (offset < window_tokens) & (token < tokens)
    column = tl.arange(0, k_block)
    slot_valid = valid[:, None] & (column[None, :] < top_k)
    e = tl.load(ids + token[:, None] * top_k + column[None, :], slot_valid, experts).to(tl.int32)
    p = tl.load(probs + token[:, None] * top_k + column[None, :], slot_valid, 0)
    below = tl.sum((e[:, None, :] < e[:, :, None]).to(tl.int32), 2)
    tl.store(sorted_probs + token[:, None] * top_k + below, p, slot_valid)
    li = tl.load(local + window * experts + e, slot_valid, 0)
    rank = tl.sum(tl.load(table + li.to(tl.int64) * (top_k + 1) + below + 1, slot_valid, 0), 1)
    start = tl.load(bit_offsets + window)
    n = tl.minimum(tokens - window * window_tokens, window_tokens)
    width = (tl.load(bit_offsets + window + 1) - start) // n
    bit = start.to(tl.int64) + offset.to(tl.int64) * width
    index = bit >> 5
    shift = bit & 31
    write = valid & (width > 0)
    tl.atomic_or(words + index, (rank << shift).to(tl.int32), write)
    tl.atomic_or(words + index + 1, (rank >> (32 - shift)).to(tl.int32), write & (width + shift > 32))
    tl.atomic_or(words + index + 2, (rank >> (64 - shift)).to(tl.int32), write & (width + shift > 64))


@triton.jit
def _active_lists(checkpoints, ends, alphabet, sizes, experts: tl.constexpr, expert_block: tl.constexpr, windows):
    """Rebuild window w's ascending active-expert list from the scanned checkpoints and ends."""
    window = tl.program_id(0)
    expert = tl.arange(0, expert_block)
    inside = expert < experts
    total = tl.load(ends + expert, inside, 0) - tl.load(ends + expert - 1, inside & (expert > 0), 0)
    upto = tl.where(window == windows - 1, total, tl.load(checkpoints + window * experts + expert,
                                                         inside & (window < windows - 1), 0).to(tl.int32))
    before = tl.load(checkpoints + (window - 1) * experts + expert, inside & (window > 0), 0).to(tl.int32)
    active = (inside & (upto > before)).to(tl.int32)
    slot = tl.cumsum(active) - active
    tl.store(alphabet + window * experts + slot, expert, active > 0)
    if window == 0:
        tl.store(sizes, 0)
    tl.store(sizes + window + 1, tl.sum(active))


@triton.jit
def _decode(words, bit_offsets, table, alphabet, sizes, out, tokens, experts: tl.constexpr, top_k: tl.constexpr,
            k_block: tl.constexpr, search_steps: tl.constexpr, window_tokens: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    window = token // window_tokens
    start = tl.load(bit_offsets + window, valid, 0)
    n = tl.minimum(tokens - window * window_tokens, window_tokens)
    width = (tl.load(bit_offsets + window + 1, valid, 0) - start) // n
    bit = start.to(tl.int64) + (token - window * window_tokens).to(tl.int64) * width
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    w0 = tl.load(words + index, valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(words + index + 1, valid & (width + shift > 32), 0).to(tl.uint32).to(tl.int64)
    w2 = tl.load(words + index + 2, valid & (width + shift > 64), 0).to(tl.uint32).to(tl.int64)
    low = (w0 | (w1 << 32)).to(tl.uint64) >> shift.to(tl.uint64)
    high = tl.where(shift > 0, (w2.to(tl.uint64) << (64 - shift).to(tl.uint64)), 0)
    remaining = (low | high).to(tl.int64) & ((tl.full((), 1, tl.int64) << width.to(tl.int64)) - 1)
    column = tl.arange(0, k_block)
    out_local = tl.zeros((block, k_block), tl.int32)
    upper = tl.load(sizes + window + 1, valid, top_k)
    for i in tl.static_range(top_k, 0, -1):
        lo = tl.full(token.shape, i - 1, tl.int32)
        hi = upper - 1
        for _ in tl.static_range(search_steps):
            mid = (lo + hi + 1) // 2
            value = tl.load(table + mid.to(tl.int64) * (top_k + 1) + i, valid & (mid <= hi), 0)
            take = (mid <= hi) & (value <= remaining)
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        remaining -= tl.load(table + lo.to(tl.int64) * (top_k + 1) + i, valid, 0)
        out_local = tl.where(column[None, :] == i - 1, lo[:, None], out_local)
        upper = lo
    present = valid[:, None] & (column[None, :] < top_k)
    e = tl.load(alphabet + window[:, None] * experts + out_local, present, 0)
    tl.store(out + token[:, None] * top_k + column[None, :], e, present)


def prepare_alphabet_route(ids, probs, experts, *, window_tokens=512):
    tokens, top_k = ids.shape
    if not (1 <= top_k <= min(16, experts) and experts <= 256 and math.comb(experts, top_k) < 2**63
            and window_tokens in (32, 64, 128, 256, 512) and 1 <= tokens <= 65536 and probs.shape == ids.shape):
        raise ValueError("unsupported alphabet route shape")
    ids, probs = ids.contiguous(), probs.contiguous()
    device = ids.device
    windows = triton.cdiv(tokens, window_tokens)
    max_bits = max(1, math.ceil(math.log2(math.comb(experts, top_k))))
    words = torch.zeros(triton.cdiv(tokens * max_bits, 32) + 2, dtype=torch.int32, device=device)
    sorted_probs = torch.empty_like(probs)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16, device=device)
    ends = torch.empty(experts, dtype=torch.int32, device=device)
    local = torch.empty((windows, experts), dtype=torch.int32, device=device)
    bits = torch.empty(windows + 1, dtype=torch.int32, device=device)
    table = binomial_table(experts, top_k, device)
    widths = width_table(experts, top_k, device)
    expert_block = triton.next_power_of_2(experts)
    k_block = triton.next_power_of_2(top_k)
    _count[(windows,)](ids, checkpoints, ends, local, bits, widths, tokens, top_k, experts, expert_block,
                       window_tokens, windows, triton.next_power_of_2(window_tokens * top_k))
    bit_offsets = bits.cumsum(0, dtype=torch.int32)
    _pack[(windows,)](ids, probs, words, sorted_probs, local, bit_offsets, table, tokens, top_k, k_block, experts,
                      window_tokens, window_tokens)
    if windows > 1:
        _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows - 1))
    _scan_ends[(1,)](ends, experts, expert_block)
    return AlphabetRoute(words, bit_offsets, sorted_probs, ends, checkpoints, table, widths, window_tokens, top_k)


def resident_bytes(route):
    """Packed ranks rounded up to bytes, plus offsets, checkpoints and window bit offsets."""
    used = -(-int(route.bit_offsets[-1]) // 8)
    return used + route.bit_offsets.nbytes + route.offsets.nbytes + route.checkpoints.nbytes


def decode_to_workspace(route, tokens, workspace=None, alphabet=None, sizes=None, *, block=64):
    experts = route.offsets.numel()
    windows = route.bit_offsets.numel() - 1
    device = route.words.device
    if workspace is None:
        workspace = torch.empty(tokens, route.top_k, dtype=workspace_dtype(experts), device=device)
    if alphabet is None:
        alphabet = torch.empty((windows, experts), dtype=torch.int32, device=device)
    if sizes is None:
        sizes = torch.empty(windows + 1, dtype=torch.int32, device=device)
    _active_lists[(windows,)](route.checkpoints, route.offsets, alphabet, sizes, experts,
                              triton.next_power_of_2(experts), windows)
    _decode[(triton.cdiv(tokens, block),)](route.words, route.bit_offsets, route.table, alphabet, sizes, workspace,
                                           tokens, experts, route.top_k, triton.next_power_of_2(route.top_k),
                                           max(1, experts.bit_length()), route.window_tokens, block)
    return workspace


def checkpoint_view(route):
    from experiments.compact_moe_route.checkpoint_route import CheckpointRoute
    return CheckpointRoute(route.offsets, route.checkpoints, route.window_tokens)


def expand_alphabet(route, tokens, *, expert_order, workspace=None, destination=None, alphabet=None, sizes=None):
    from experiments.compact_moe_route.checkpoint_route import expand_checkpoints
    ids = decode_to_workspace(route, tokens, workspace, alphabet, sizes)
    if destination is None:
        destination = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
    return expand_checkpoints(ids, checkpoint_view(route), destination, expert_order=expert_order)


def combine_alphabet(source, route, tokens, *, workspace=None, alphabet=None, sizes=None):
    from experiments.compact_moe_route.checkpoint_route import combine_checkpoints
    ids = decode_to_workspace(route, tokens, workspace, alphabet, sizes)
    return combine_checkpoints(source, ids, route.probs, checkpoint_view(route))
