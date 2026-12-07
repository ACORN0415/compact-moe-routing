"""Order-free route coding each token against the previous one (staged lookups).

Layout (see delta_route_sizes.py for the size model): tokens form groups of
R consecutive tokens inside W-token checkpoint windows. Every token stores j,
the number of experts it shares with the previous token, in a fixed-width
array of ceil(log2(k+1)) bits (0 for the first token of a group). A separate
variable-length stream holds, per token, LSB first:
  first token of a group: the window-alphabet rank (section 14),
                          ceil(log2 C(a_w, k)) bits
  other tokens:
    shared rank  combinadic rank of the shared experts'     ceil(log2 C(k, j)) bits
                 positions in the previous sorted set
    new rank     combinadic rank of the new experts among  ceil(log2 C(a_w-k, k-j)) bits
                 the window's active experts not in the
                 previous set
Every length follows from j and a_w, and a_w follows from the checkpoints, so
stream positions are a prefix sum that lookups recompute. No offsets are
stored.

A lookup decodes in three parallel steps: per-token lengths and a prefix sum;
per-token unranking of both combinadic fields (the expensive binary
searches, independent of the previous token); and a short serial pass per
group (R steps of register work) that maps the decoded fields through the
previous set. The result goes to a UInt8/Int16 ID workspace for the
slot-ordered checkpoint kernels, as in section 13.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.alphabet_route import _active_lists
from experiments.compact_moe_route.combinadic_route import _scan_checkpoints, _scan_ends, binomial_table, workspace_dtype


class DeltaRoute(NamedTuple):
    words: torch.Tensor  # int32, variable-length rank stream
    shared: torch.Tensor  # int32, fixed-width j per token
    probs: torch.Tensor  # (tokens, top_k), ascending expert order
    offsets: torch.Tensor  # int32 (experts,)
    checkpoints: torch.Tensor  # uint16 (windows - 1, experts)
    table: torch.Tensor  # int64 binomials (experts + 1, top_k + 1)
    widths: torch.Tensor  # int32 (experts + 1, 2 * top_k + 3), see width_table
    used_bits: torch.Tensor  # int32 (1,), total packed bits
    window_tokens: int
    restart: int
    top_k: int


_WIDTHS = {}


def ceil_log2(n):
    return math.ceil(math.log2(n)) if n > 1 else 0


def width_table(experts, top_k, device):
    """Row a: [new width for j = 0..k] + [first-token width] + [shared width for j = 0..k]."""
    key = (experts, top_k, str(device))
    if key not in _WIDTHS:
        shared = [ceil_log2(math.comb(top_k, j)) for j in range(top_k + 1)]
        rows = []
        for a in range(experts + 1):
            new = [ceil_log2(math.comb(a - top_k, top_k - j)) if a >= top_k else 0 for j in range(top_k + 1)]
            rows.append(new + [ceil_log2(math.comb(a, top_k))] + shared)
        _WIDTHS[key] = torch.tensor(rows, dtype=torch.int32, device=device)
    return _WIDTHS[key]


@triton.jit
def _count(ids, checkpoints, ends, local, sizes, tokens, top_k: tl.constexpr, experts: tl.constexpr,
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
    tl.store(sizes + window, tl.sum(active))


@triton.jit
def _fields(ids, probs, sorted_probs, local, sizes, table, widths, lengths, values, shared_words, tokens,
            top_k: tl.constexpr,
            k_block: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr, restart: tl.constexpr,
            j_bits: tl.constexpr, block: tl.constexpr):
    """Per token: canonical probabilities, packed field value and its bit length."""
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    window = token // window_tokens
    column = tl.arange(0, k_block)
    slot = valid[:, None] & (column[None, :] < top_k)
    e = tl.load(ids + token[:, None] * top_k + column[None, :], slot, experts).to(tl.int32)
    p = tl.load(probs + token[:, None] * top_k + column[None, :], slot, 0)
    below = tl.sum((e[:, None, :] < e[:, :, None]).to(tl.int32), 2)
    tl.store(sorted_probs + token[:, None] * top_k + below, p, slot)
    li = tl.load(local + window[:, None] * experts + e, slot, 0)
    a = tl.load(sizes + window, valid, top_k)
    wrow = widths + a * (2 * top_k + 3)
    first = (token % restart) == 0
    first_rank = tl.sum(tl.load(table + li.to(tl.int64) * (top_k + 1) + below + 1, slot, 0), 1)
    prev_slot = slot & ~first[:, None]
    q = tl.load(ids + (token[:, None] - 1) * top_k + column[None, :], prev_slot, experts + 1).to(tl.int32)
    qli = tl.load(local + window[:, None] * experts + q, prev_slot, 0)
    shared = (tl.sum((e[:, :, None] == q[:, None, :]).to(tl.int32), 2) > 0) & slot
    j = tl.sum(shared.to(tl.int32), 1)
    # Shared experts: combinadic rank of their positions in the previous sorted set.
    pos = tl.sum((q[:, None, :] < e[:, :, None]).to(tl.int32), 2)
    order_s = tl.sum((shared[:, None, :] & (e[:, None, :] < e[:, :, None])).to(tl.int32), 2)
    shared_rank = tl.sum(tl.load(table + pos.to(tl.int64) * (top_k + 1) + order_s + 1, shared, 0), 1)
    # New experts: index among the window's active experts not in the previous set.
    new = slot & ~shared
    m = li - tl.sum(((qli[:, None, :] < li[:, :, None]) & prev_slot[:, None, :]).to(tl.int32), 2)
    order_n = tl.sum((new[:, None, :] & (e[:, None, :] < e[:, :, None])).to(tl.int32), 2)
    new_rank = tl.sum(tl.load(table + m.to(tl.int64) * (top_k + 1) + order_n + 1, new, 0), 1)
    sw = tl.load(wrow + top_k + 2 + j, valid, 0)
    nw = tl.load(wrow + j, valid, 0)
    fw = tl.load(wrow + top_k + 1, valid, 0)
    delta = shared_rank | (new_rank << sw.to(tl.int64))
    tl.store(values + token, tl.where(first, first_rank, delta), valid)
    tl.store(lengths + token, tl.where(first, fw, sw + nw), valid)
    jv = tl.where(first, 0, j)
    bit = token * j_bits
    tl.atomic_or(shared_words + (bit >> 5), jv << (bit & 31), valid)
    tl.atomic_or(shared_words + (bit >> 5) + 1, jv >> (32 - (bit & 31)), valid & ((bit & 31) + j_bits > 32))


@triton.jit
def _pack(values, starts, words, tokens, block: tl.constexpr):
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    value = tl.load(values + token, valid, 0)
    bit = tl.load(starts + token, valid, 0).to(tl.int64)
    end = tl.load(starts + token + 1, valid, 0).to(tl.int64)
    write = valid & (end > bit)
    index = bit >> 5
    shift = bit & 31
    tl.atomic_or(words + index, (value << shift).to(tl.int32), write)
    tl.atomic_or(words + index + 1, (value >> (32 - shift)).to(tl.int32), write & (end - bit + shift > 32))
    tl.atomic_or(words + index + 2, (value >> (64 - shift)).to(tl.int32), write & (end - bit + shift > 64))


@triton.jit
def _read(words, bit, valid):
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    w0 = tl.load(words + index, valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(words + index + 1, valid, 0).to(tl.uint32).to(tl.int64)
    w2 = tl.load(words + index + 2, valid, 0).to(tl.uint32).to(tl.int64)
    low = (w0 | (w1 << 32)).to(tl.uint64) >> shift.to(tl.uint64)
    high = tl.where(shift > 0, (w2.to(tl.uint64) << (64 - shift).to(tl.uint64)), 0)
    return (low | high).to(tl.int64)


@triton.jit
def _unrank(table, rank, count, upper, valid, top_k: tl.constexpr, k_block: tl.constexpr,
            search_steps: tl.constexpr):
    """Decode `count` (per lane, <= top_k) ascending elements below `upper` from a combinadic rank.

    Returns (lanes, k_block) with element i in column i for i < count, padding elsewhere.
    """
    column = tl.arange(0, k_block)
    out = tl.zeros((rank.shape[0], k_block), tl.int32)
    for i in tl.static_range(top_k, 0, -1):
        live = valid & (i <= count)
        lo = tl.full(rank.shape, i - 1, tl.int32)
        hi = upper - 1
        for _ in tl.static_range(search_steps):
            mid = (lo + hi + 1) // 2
            value = tl.load(table + mid.to(tl.int64) * (top_k + 1) + i, live & (mid <= hi), 0)
            take = live & (mid <= hi) & (value <= rank)
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        rank -= tl.load(table + lo.to(tl.int64) * (top_k + 1) + i, live, 0)
        out = tl.where((column[None, :] == i - 1) & live[:, None], lo[:, None], out)
        upper = tl.where(live, lo, upper)
    return out


@triton.jit
def _sort_rows(x, valid_cols, k_block: tl.constexpr):
    """Sort each row's first valid columns ascending (distinct values); padding stays last."""
    column = tl.arange(0, k_block)
    big = tl.where(valid_cols, x, 1 << 30)
    rank = tl.sum((big[:, None, :] < big[:, :, None]).to(tl.int32), 2)
    return tl.sum(tl.where(rank[:, :, None] == column[None, None, :], big[:, :, None], 0), 1)


@triton.jit
def _load_j(shared_words, token, valid, j_bits: tl.constexpr):
    bit = token * j_bits
    w0 = tl.load(shared_words + (bit >> 5), valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(shared_words + (bit >> 5) + 1, valid, 0).to(tl.uint32).to(tl.int64)
    return (((w0 | (w1 << 32)) >> (bit & 31).to(tl.int64)) & ((1 << j_bits) - 1)).to(tl.int32)


@triton.jit
def _decode_lengths(shared_words, widths, sizes, lengths, tokens, top_k: tl.constexpr, window_tokens: tl.constexpr,
                    restart: tl.constexpr, j_bits: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    a = tl.load(sizes + token // window_tokens + 1, valid, top_k)
    wrow = widths + a * (2 * top_k + 3)
    j = _load_j(shared_words, token, valid, j_bits)
    first = (token % restart) == 0
    length = tl.where(first, tl.load(wrow + top_k + 1, valid, 0),
                      tl.load(wrow + top_k + 2 + j, valid, 0) + tl.load(wrow + j, valid, 0))
    tl.store(lengths + token, length, valid)


@triton.jit
def _decode_ranks(words, shared_words, starts, table, widths, sizes, fields, tokens, experts: tl.constexpr,
                  top_k: tl.constexpr, k_block: tl.constexpr, window_tokens: tl.constexpr, restart: tl.constexpr,
                  j_bits: tl.constexpr, search_steps: tl.constexpr, block: tl.constexpr):
    """Per token: first tokens -> sorted window-local indices; others -> shared positions | new indices."""
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    a = tl.load(sizes + token // window_tokens + 1, valid, top_k)
    wrow = widths + a * (2 * top_k + 3)
    first = (token % restart) == 0
    j = _load_j(shared_words, token, valid, j_bits)
    value = _read(words, tl.load(starts + token, valid, 0).to(tl.int64), valid)
    sw = tl.where(first, tl.load(wrow + top_k + 1, valid, 0), tl.load(wrow + top_k + 2 + j, valid, 0))
    nw = tl.where(first, 0, tl.load(wrow + j, valid, 0))
    lo_rank = value & ((tl.full((), 1, tl.int64) << sw.to(tl.int64)) - 1)
    hi_rank = (value >> sw.to(tl.int64)) & ((tl.full((), 1, tl.int64) << nw.to(tl.int64)) - 1)
    lo = _unrank(table, lo_rank, tl.where(first, top_k, j), tl.where(first, a, top_k), valid, top_k, k_block,
                 search_steps)
    hi = _unrank(table, hi_rank, tl.where(first, 0, top_k - j), a - top_k, valid, top_k, k_block, search_steps)
    column = tl.arange(0, k_block)
    # Row layout: columns [0, j) shared positions, [j, k) new indices; first tokens: k local indices.
    shifted = tl.sum(tl.where(column[None, :, None] - j[:, None, None] == column[None, None, :], hi[:, None, :], 0), 2)
    row = tl.where(first[:, None] | (column[None, :] < j[:, None]), lo, shifted)
    tl.store(fields + token[:, None] * top_k + column[None, :], row, valid[:, None] & (column[None, :] < top_k))


@triton.jit
def _decode_map(fields, shared_words, alphabet, out, tokens, groups, experts: tl.constexpr, top_k: tl.constexpr,
                k_block: tl.constexpr, window_tokens: tl.constexpr, restart: tl.constexpr, j_bits: tl.constexpr,
                block: tl.constexpr):
    group = tl.program_id(0) * block + tl.arange(0, block)
    gvalid = group < groups
    column = tl.arange(0, k_block)
    in_k = column[None, :] < top_k
    first_token = group * restart
    window = first_token // window_tokens
    valid = gvalid & (first_token < tokens)
    prev = tl.load(fields + first_token[:, None] * top_k + column[None, :], valid[:, None] & in_k, 0).to(tl.int32)
    expert = tl.load(alphabet + window[:, None] * experts + prev, valid[:, None] & in_k, 0)
    tl.store(out + first_token[:, None] * top_k + column[None, :], expert, valid[:, None] & in_k)
    for step in range(1, restart):
        token = first_token + step
        valid = gvalid & (token < tokens)
        row = tl.load(fields + token[:, None] * top_k + column[None, :], valid[:, None] & in_k, 0).to(tl.int32)
        j = _load_j(shared_words, token, valid, j_bits)
        kept = tl.sum(tl.where(row[:, :, None] == column[None, None, :], prev[:, None, :], 0), 2)
        m = row
        for c in tl.static_range(top_k):
            p = tl.sum(tl.where(column[None, :] == c, prev, 0), 1)
            m = m + (p[:, None] <= m).to(tl.int32)
        current = _sort_rows(tl.where(column[None, :] < j[:, None], kept, m), in_k, k_block)
        expert = tl.load(alphabet + window[:, None] * experts + current, valid[:, None] & in_k, 0)
        tl.store(out + token[:, None] * top_k + column[None, :], expert, valid[:, None] & in_k)
        prev = tl.where(valid[:, None], current, prev)


def prepare_delta_route(ids, probs, experts, *, window_tokens=512, restart=32):
    tokens, top_k = ids.shape
    if not (1 <= top_k <= min(16, experts) and experts <= 256 and math.comb(experts, top_k) < 2**58
            and window_tokens in (32, 64, 128, 256, 512) and restart in (8, 16, 32, 64) and restart <= window_tokens
            and 1 <= tokens <= 65536 and probs.shape == ids.shape):
        raise ValueError("unsupported delta route shape")
    ids, probs = ids.contiguous(), probs.contiguous()
    device = ids.device
    windows = triton.cdiv(tokens, window_tokens)
    groups = triton.cdiv(tokens, restart)
    checkpoints = torch.empty((windows - 1, experts), dtype=torch.uint16, device=device)
    ends = torch.empty(experts, dtype=torch.int32, device=device)
    local = torch.empty((windows, experts), dtype=torch.int32, device=device)
    sizes = torch.empty(windows, dtype=torch.int32, device=device)
    table = binomial_table(experts, top_k, device)
    widths = width_table(experts, top_k, device)
    expert_block = triton.next_power_of_2(experts)
    k_block = triton.next_power_of_2(top_k)
    _count[(windows,)](ids, checkpoints, ends, local, sizes, tokens, top_k, experts, expert_block, window_tokens,
                       windows, triton.next_power_of_2(window_tokens * top_k))
    sorted_probs = torch.empty_like(probs)
    lengths = torch.zeros(tokens, dtype=torch.int32, device=device)
    values = torch.empty(tokens, dtype=torch.int64, device=device)
    j_bits = top_k.bit_length()
    shared = torch.zeros(triton.cdiv(tokens * j_bits, 32) + 2, dtype=torch.int32, device=device)
    _fields[(triton.cdiv(tokens, 64),)](ids, probs, sorted_probs, local, sizes, table, widths, lengths, values, shared,
                                        tokens, top_k, k_block, experts, window_tokens, restart, j_bits, 64)
    starts = torch.zeros(tokens + 1, dtype=torch.int32, device=device)
    starts[1:] = lengths.cumsum(0)
    words = torch.zeros(triton.cdiv(64 * tokens, 32) + 3, dtype=torch.int32, device=device)
    _pack[(triton.cdiv(tokens, 256),)](values, starts, words, tokens, 256)
    if windows > 1:
        _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows - 1))
    _scan_ends[(1,)](ends, experts, expert_block)
    return DeltaRoute(words, shared, sorted_probs, ends, checkpoints, table, widths, starts[tokens:tokens + 1],
                      window_tokens, restart, top_k)


def resident_bytes(route):
    """Rank stream and j array rounded up to bytes, plus offsets and checkpoints."""
    tokens = route.probs.shape[0]
    return (-(-int(route.used_bits) // 8) + -(-tokens * route.top_k.bit_length() // 8) + route.offsets.nbytes
            + route.checkpoints.nbytes)


def decode_to_workspace(route, tokens, workspace=None, alphabet=None, sizes=None):
    experts = route.offsets.numel()
    windows = route.checkpoints.shape[0] + 1
    top_k = route.top_k
    device = route.words.device
    if workspace is None:
        workspace = torch.empty(tokens, top_k, dtype=workspace_dtype(experts), device=device)
    if alphabet is None:
        alphabet = torch.empty((windows, experts), dtype=torch.int32, device=device)
    if sizes is None:
        sizes = torch.empty(windows + 1, dtype=torch.int32, device=device)
    _active_lists[(windows,)](route.checkpoints, route.offsets, alphabet, sizes, experts,
                              triton.next_power_of_2(experts), windows)
    j_bits = top_k.bit_length()
    k_block = triton.next_power_of_2(top_k)
    lengths = torch.empty(tokens, dtype=torch.int32, device=device)
    _decode_lengths[(triton.cdiv(tokens, 256),)](route.shared, route.widths, sizes, lengths, tokens, top_k,
                                                 route.window_tokens, route.restart, j_bits, 256)
    starts = torch.zeros(tokens + 1, dtype=torch.int32, device=device)
    starts[1:] = lengths.cumsum(0)
    fields = torch.empty(tokens, top_k, dtype=torch.int16, device=device)
    _decode_ranks[(triton.cdiv(tokens, 16),)](route.words, route.shared, starts, route.table, route.widths, sizes,
                                              fields, tokens, experts, top_k, k_block, route.window_tokens,
                                              route.restart, j_bits, max(1, experts.bit_length()), 16)
    groups = triton.cdiv(tokens, route.restart)
    # One group per program: the serial chain is short register work, so more programs win.
    _decode_map[(groups,)](fields, route.shared, alphabet, workspace, tokens, groups, experts, top_k, k_block,
                           route.window_tokens, route.restart, j_bits, 1, num_warps=1)
    return workspace


def checkpoint_view(route):
    from experiments.compact_moe_route.checkpoint_route import CheckpointRoute
    return CheckpointRoute(route.offsets, route.checkpoints, route.window_tokens)


def expand_delta(route, tokens, *, expert_order, workspace=None, destination=None, alphabet=None, sizes=None):
    from experiments.compact_moe_route.checkpoint_route import expand_checkpoints
    ids = decode_to_workspace(route, tokens, workspace, alphabet, sizes)
    if destination is None:
        destination = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
    return expand_checkpoints(ids, checkpoint_view(route), destination, expert_order=expert_order)


def combine_delta(source, route, tokens, *, workspace=None, alphabet=None, sizes=None):
    from experiments.compact_moe_route.checkpoint_route import combine_checkpoints
    ids = decode_to_workspace(route, tokens, workspace, alphabet, sizes)
    return combine_checkpoints(source, ids, route.probs, checkpoint_view(route))
