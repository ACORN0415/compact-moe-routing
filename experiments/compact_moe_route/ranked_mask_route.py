"""Expert bit masks stored as fixed-width subset ranks and decoded by table inside the lookup kernels.

The bit-mask route (section 11) spends `experts` bits per token on a mask
that has exactly top_k bits set. This route stores the mask's rank among the
C(experts, top_k) masks instead: 24 bits for 32 experts and top-8, 11 bits
for 16 experts and top-4.

The rank is built so that a lookup decodes it in constant time. Split the
mask into its low and high 16 bits. With j bits in the low half,

    rank = before[j] + low_rank * C(high_bits, top_k - j) + high_rank

where before[j] counts the masks with fewer than j low bits, and low_rank /
high_rank are the ranks of each half among 16-bit words of the same
population count, in increasing value. Decoding compares the rank with the
top_k + 1 class starts, divides once, and reads each half from a 65,536-entry
table shared by every route. This is the class/offset block code of
Raman, Raman and Rao (RRR) with 16-bit blocks; because the total population
count is fixed, the two class fields fold into the rank and are not stored.

Token t's rank starts at bit t * width, so access is random and 32 tokens
fill a whole number of words. Everything else (probabilities in ascending
expert order, checkpoints, tie-direction bits, exceptions) is the
probability-order bit-mask route, and the kernels below are that route's
kernels with the mask load replaced by the decode.
"""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl


class RankedMaskRoute(NamedTuple):
    words: torch.Tensor  # int32, bit-packed ranks; token t starts at bit t * width
    probs: torch.Tensor  # (tokens, top_k), ascending expert order
    offsets: torch.Tensor  # int32 (experts,), inclusive expert ends
    checkpoints: torch.Tensor  # uint16 (windows - 1, experts)
    window_tokens: int
    top_k: int
    width: int
    codec: torch.Tensor  # int32: class starts (top_k + 2), high-half counts (top_k + 1), table bases (17)
    table: torch.Tensor  # uint16 (65536,): 16-bit words ordered by (population count, value); shared constant


# Up to this many experts lookups decode the ranks inside the mask kernels. Above it (none at present) they
# would decode all tokens once into the ID workspace and run the checkpoint kernels, which was slower on Granite.
DIRECT_EXPERTS = 32

_SHARED = {}
_CODECS = {}


def shared_tables(device):
    """(decode, encode): words by (population count, value), and each word's rank within its count."""
    key = str(device)
    if key not in _SHARED:
        value = torch.arange(65536)
        count = sum((value >> b) & 1 for b in range(16))
        order = torch.argsort(count * 65536 + value)
        base = torch.tensor([sum(math.comb(16, i) for i in range(c)) for c in range(17)])
        rank = torch.empty(65536, dtype=torch.int64)
        rank[order] = torch.arange(65536) - base[count[order]]
        _SHARED[key] = (order.to(torch.uint16).to(device), rank.to(torch.uint16).to(device))
    return _SHARED[key]


def class_constants(experts, top_k):
    """Flat tuple: class starts (top_k + 2), high-half counts (top_k + 1), table bases by population count (17)."""
    key = (experts, top_k)
    if key not in _CODECS:
        low, high = min(experts, 16), experts - min(experts, 16)
        per_class = [math.comb(low, j) * math.comb(high, top_k - j) for j in range(top_k + 1)]
        before = [sum(per_class[:j]) for j in range(top_k + 2)]
        high_count = [max(1, math.comb(high, top_k - j)) for j in range(top_k + 1)]
        base = [sum(math.comb(16, i) for i in range(c)) for c in range(17)]
        _CODECS[key] = tuple(before + high_count + base)
    return _CODECS[key]


def codec(experts, top_k, device):
    """The class constants as a tensor, for the encoder."""
    key = (experts, top_k, str(device))
    if key not in _CODECS:
        _CODECS[key] = torch.tensor(class_constants(experts, top_k), dtype=torch.int32, device=device)
    return _CODECS[key]


def rank_width(experts, top_k):
    return max(1, math.ceil(math.log2(math.comb(experts, top_k))))


@triton.jit
def _masks_at(words, table, token, valid, width: tl.constexpr, top_k: tl.constexpr,
              classes: tl.constexpr, two_halves: tl.constexpr):
    """Decode the tokens' ranks to int32 expert masks."""
    bit = token * width
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    w0 = tl.load(words + index, valid, 0).to(tl.uint32).to(tl.int64)
    w1 = tl.load(words + index + 1, valid & (shift + width > 32), 0).to(tl.uint32).to(tl.int64)
    rank = (((w0 | (w1 << 32)) >> shift) & ((1 << width) - 1)).to(tl.int32)
    if two_halves:
        # The class starts, high-half counts and table bases are compile-time constants, so finding the class
        # and splitting the rank is register arithmetic (constant divisors); only the two table reads touch memory.
        low_index = tl.zeros_like(rank)
        high_index = tl.zeros_like(rank)
        for c in tl.static_range(top_k + 1):
            if classes[c + 1] > classes[c]:
                inside = (rank >= classes[c]) & (rank < classes[c + 1])
                local = rank - classes[c]
                low_rank = local // classes[top_k + 2 + c]
                low_index = tl.where(inside, classes[2 * top_k + 3 + c] + low_rank, low_index)
                high_index = tl.where(inside, classes[3 * top_k + 3 - c] + local - low_rank * classes[top_k + 2 + c],
                                      high_index)
        low = tl.load(table + low_index, valid, 0).to(tl.int32)
        high = tl.load(table + high_index, valid, 0).to(tl.int32)
        mask = low | (high << 16)
    else:
        mask = tl.load(table + classes[3 * top_k + 3] + rank, valid, 0).to(tl.int32)
    return mask


@triton.jit
def _bits(words, table, token, valid, experts: tl.constexpr, expert_block: tl.constexpr,
          width: tl.constexpr, top_k: tl.constexpr, classes: tl.constexpr, two_halves: tl.constexpr):
    word = _masks_at(words, table, token, valid, width, top_k, classes, two_halves)
    expert = tl.arange(0, expert_block)
    return ((word[:, None] >> expert[None, :]) & 1) * ((expert[None, :] < experts) & valid[:, None])


@triton.jit
def _tile_rows(words, table, checkpoints, ends, first, tokens, experts: tl.constexpr,
               window_tokens: tl.constexpr, tile_tokens: tl.constexpr, expert_block: tl.constexpr,
               window_block: tl.constexpr, width: tl.constexpr, top_k: tl.constexpr, classes: tl.constexpr,
               two_halves: tl.constexpr):
    """Rows (token, expert) of a tile, its bit matrix and its ascending-expert positions."""
    window = first // window_tokens
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (expert > 0) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert, (window > 0) & (expert < experts), 0).to(tl.int32)
    if tile_tokens < window_tokens:
        prior = first % window_tokens
        if prior != 0:
            local = tl.arange(0, window_block)
            earlier = local < prior
            base += tl.sum(_bits(words, table, first - prior + local, earlier, experts, expert_block, width,
                                 top_k, classes, two_halves), 0)
    token = first + tl.arange(0, tile_tokens)
    bits = _bits(words, table, token, token < tokens, experts, expert_block, width, top_k, classes,
                 two_halves)
    rank = tl.cumsum(bits, 0) - bits
    place = tl.cumsum(bits, 1) - bits
    return token, bits, base[None, :] + rank, place


@triton.jit
def _slot_rows(words, table, checkpoints, ends, first, tokens, experts: tl.constexpr,
               window_tokens: tl.constexpr, tile_tokens: tl.constexpr, expert_block: tl.constexpr,
               window_block: tl.constexpr, width: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr,
               classes: tl.constexpr, two_halves: tl.constexpr):
    """Stable rows of a tile's assignments, indexed by ascending-expert position within the token."""
    token, bits, rows, place = _tile_rows(words, table, checkpoints, ends, first, tokens, experts,
                                          window_tokens, tile_tokens, expert_block, window_block, width, top_k,
                                          classes, two_halves)
    column = tl.arange(0, k_block)
    canon = tl.zeros((tile_tokens, k_block), tl.int32)
    for j in tl.static_range(top_k):
        row = tl.sum(tl.where((bits != 0) & (place == j), rows, 0), axis=1)
        canon = tl.where(column[None, :] == j, row[:, None], canon)
    return token, canon


@triton.jit
def _prepare(ids, probs, words, sorted_probs, codec, encode, exceptions, count, flips, tokens, capacity,
             top_k: tl.constexpr, k_block: tl.constexpr, tile: tl.constexpr, width: tl.constexpr,
             word_block: tl.constexpr, two_halves: tl.constexpr, tie_bits: tl.constexpr):
    """Ranks, probabilities in ascending expert order and the exception list, in one pass over the router output."""
    first = tl.program_id(0) * tile
    token = first + tl.arange(0, tile)
    slot = tl.arange(0, k_block)
    valid = (token[:, None] < tokens) & (slot[None, :] < top_k)
    address = token[:, None] * top_k + slot[None, :]
    e = tl.load(ids + address, valid, 0).to(tl.int32)
    raw = tl.load(probs + address, valid, 0)
    p = raw.to(tl.float32)
    mask = tl.sum(tl.where(valid, 1 << e, 0), axis=1)
    low_rank = tl.load(encode + (mask & 0xffff), token < tokens, 0).to(tl.int32)
    if two_halves:
        low_bits = tl.sum((valid & (e < 16)).to(tl.int32), axis=1)
        high_rank = tl.load(encode + ((mask >> 16) & 0xffff), token < tokens, 0).to(tl.int32)
        code = (tl.load(codec + low_bits, token < tokens, 0)
                + low_rank * tl.load(codec + top_k + 2 + low_bits, token < tokens, 1) + high_rank)
    else:
        code = low_rank
    own = tl.arange(0, word_block)
    own_words = (tl.minimum(tile, tokens - first) * width + 31) // 32
    tl.store(words + (first * width) // 32 + own, 0, own < own_words)
    bit = token * width
    index = bit >> 5
    shift = (bit & 31).to(tl.int64)
    wide = code.to(tl.int64) << shift
    tl.atomic_or(words + index, wide.to(tl.int32), token < tokens)
    tl.atomic_or(words + index + 1, (wide >> 32).to(tl.int32), (token < tokens) & (shift + width > 32))
    position = tl.zeros((tile, k_block), tl.int32)
    rank = tl.zeros((tile, k_block), tl.int32)
    reverse = tl.zeros((tile, k_block), tl.int32)
    for i in tl.static_range(top_k):
        other_p = tl.load(probs + token * top_k + i, token < tokens, 0).to(tl.float32)
        other = tl.load(ids + token * top_k + i, token < tokens, 0).to(tl.int32)
        position += (other[:, None] < e).to(tl.int32)
        before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] < e))
        rank += before.to(tl.int32)
        if tie_bits:
            before = (other_p[:, None] > p) | ((other_p[:, None] == p) & (other[:, None] > e))
            reverse += before.to(tl.int32)
    tl.store(sorted_probs + token[:, None] * top_k + position, raw, valid)
    differs = (tl.sum((valid & (rank != slot[None, :])).to(tl.int32), axis=1) != 0).to(tl.int32)
    if tie_bits:
        flip = differs * (tl.sum((valid & (reverse != slot[None, :])).to(tl.int32), axis=1) == 0).to(tl.int32)
        differs = differs - flip
        lane = tl.arange(0, tile)
        for w in tl.static_range(tile // 32):
            word = tl.sum(tl.where(lane // 32 == w, flip << (lane % 32), 0))
            tl.store(flips + tl.program_id(0) * (tile // 32) + w, word, first + w * 32 < tokens)
    found = tl.sum(differs)
    if found != 0:
        digit = tl.zeros((tile, k_block), tl.int32)
        for s in tl.static_range(top_k):
            later = tl.sum(tl.where(slot[None, :] == s, position, 0), axis=1)
            digit += ((later[:, None] < position) & (slot[None, :] < s)).to(tl.int32)
        weight = tl.zeros((k_block,), tl.int32)
        factorial = 1
        for s in tl.static_range(top_k - 1, -1, -1):
            weight = tl.where(slot == s, factorial, weight)
            factorial = factorial * (top_k - s)
        lehmer = tl.sum(tl.where(valid, digit * weight[None, :], 0), axis=1)
        entry = tl.atomic_add(count, found) + tl.cumsum(differs) - differs
        tl.store(exceptions + entry, (token << 16) | lehmer, (differs != 0) & (entry < capacity))


@triton.jit
def _expand(words, table, checkpoints, ends, destination, tokens, experts: tl.constexpr,
            window_tokens: tl.constexpr, tile_tokens: tl.constexpr, expert_block: tl.constexpr,
            window_block: tl.constexpr, width: tl.constexpr, top_k: tl.constexpr, classes: tl.constexpr,
            two_halves: tl.constexpr):
    """FC1 map. It does not depend on slot order, so it needs neither probabilities nor exceptions."""
    token, bits, rows, place = _tile_rows(words, table, checkpoints, ends, tl.program_id(0) * tile_tokens,
                                          tokens, experts, window_tokens, tile_tokens, expert_block, window_block,
                                          width, top_k, classes, two_halves)
    tl.store(destination + rows, tl.broadcast_to(token[:, None], rows.shape), bits != 0)


@triton.jit
def _rank_map(words, table, checkpoints, ends, probs, flips, exceptions, count, destination, tokens,
              top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr, window_tokens: tl.constexpr,
              tile_tokens: tl.constexpr, expert_block: tl.constexpr, window_block: tl.constexpr,
              width: tl.constexpr, classes: tl.constexpr, two_halves: tl.constexpr, tie_bits: tl.constexpr,
              capacity: tl.constexpr, arena_block: tl.constexpr):
    token, canon = _slot_rows(words, table, checkpoints, ends, tl.program_id(0) * tile_tokens, tokens,
                              experts, window_tokens, tile_tokens, expert_block, window_block, width, top_k,
                              k_block, classes, two_halves)
    rank, p, present = _tile_slots(probs, flips, exceptions, count, token, token < tokens, top_k, k_block,
                                   tile_tokens, capacity, arena_block, tie_bits, True)
    tl.store(destination + token[:, None] * top_k + rank, canon, present)


@triton.jit
def _combine(source, words, table, checkpoints, ends, probs, flips, exceptions, count, output, source_stride,
             tokens, top_k: tl.constexpr, k_block: tl.constexpr, experts: tl.constexpr,
             window_tokens: tl.constexpr, tile_tokens: tl.constexpr, expert_block: tl.constexpr,
             window_block: tl.constexpr, width: tl.constexpr, classes: tl.constexpr, two_halves: tl.constexpr,
             hidden: tl.constexpr, block: tl.constexpr, column_tiles: tl.constexpr, tie_bits: tl.constexpr,
             capacity: tl.constexpr, arena_block: tl.constexpr):
    token, canon = _slot_rows(words, table, checkpoints, ends, tl.program_id(0) * tile_tokens, tokens,
                              experts, window_tokens, tile_tokens, expert_block, window_block, width, top_k,
                              k_block, classes, two_halves)
    active = token < tokens
    rank, p, present = _tile_slots(probs, flips, exceptions, count, token, active, top_k, k_block, tile_tokens,
                                   capacity, arena_block, tie_bits, True)
    for tile_offset in range(column_tiles):
        col = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(0, block)
        valid_out = active[:, None] & (col[None, :] < hidden)
        accum = tl.full((tile_tokens, block), 0, tl.float32)
        for s in tl.static_range(top_k):
            pick = present & (rank == s)
            row = tl.sum(tl.where(pick, canon, 0), axis=1)
            weight = tl.sum(tl.where(pick, p, 0), axis=1)
            value = tl.load(source + row[:, None].to(tl.int64) * source_stride + col[None, :], valid_out, 0)
            accum = tl.fma(value.to(tl.float32), weight[:, None], accum)
        tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], accum, valid_out)


@triton.jit
def _restore(words, table, sorted_probs, slot_ids, slot_probs, flips, exceptions, count, tokens,
             experts: tl.constexpr, expert_block: tl.constexpr, top_k: tl.constexpr, k_block: tl.constexpr,
             block: tl.constexpr, width: tl.constexpr, classes: tl.constexpr, two_halves: tl.constexpr,
             tie_bits: tl.constexpr, capacity: tl.constexpr, arena_block: tl.constexpr,
             inline_exceptions: tl.constexpr):
    """Write each token's IDs and probabilities in router slot order."""
    token = tl.program_id(0) * block + tl.arange(0, block)
    valid = token < tokens
    bits = _bits(words, table, token, valid, experts, expert_block, width, top_k, classes, two_halves)
    place = tl.cumsum(bits, axis=1) - bits
    expert = tl.arange(0, expert_block)
    column = tl.arange(0, k_block)
    e = tl.zeros((block, k_block), tl.int32)
    for j in tl.static_range(top_k):
        chosen = tl.sum(tl.where((bits != 0) & (place == j), expert[None, :], 0), axis=1)
        e = tl.where(column[None, :] == j, chosen[:, None], e)
    rank, p, present = _tile_slots(sorted_probs, flips, exceptions, count, token, valid, top_k, k_block, block,
                                   capacity, arena_block, tie_bits, inline_exceptions)
    target = token[:, None] * top_k + rank
    tl.store(slot_ids + target, e.to(slot_ids.dtype.element_ty), present)
    tl.store(slot_probs + target,
             tl.load(sorted_probs + token[:, None] * top_k + column[None, :], present, 0), present)


from experiments.compact_moe_route.prob_order_route import _tile_slots  # noqa: E402  (kernels above call it)


def _shape(base):
    experts = base.offsets.numel()
    return (experts, triton.next_power_of_2(experts), base.width, base.top_k,
            class_constants(experts, base.top_k), experts > 16)


def prepare(ids, probs, experts, exceptions, count, flips, capacity, *, window_tokens, tie_bits, in_place_probs):
    from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints
    from experiments.compact_moe_route.prob_order_route import in_place_launch
    tokens, top_k = ids.shape
    if experts > 32:
        raise ValueError("ranked masks hold at most 32 experts")
    width = rank_width(experts, top_k)
    decode, encode = shared_tables(ids.device)
    tables = codec(experts, top_k, ids.device)
    words = torch.empty(triton.cdiv(tokens * width, 32) + 1, dtype=torch.int32, device=ids.device)
    sorted_probs = probs if in_place_probs else torch.empty_like(probs)
    counts = prepare_checkpoints(ids, experts, window_tokens=window_tokens, clear=count)  # also zeroes count
    _prepare[(triton.cdiv(tokens, 32),)](ids, probs, words, sorted_probs, tables, encode, exceptions, count,
                                         count if flips is None else flips, tokens, capacity, top_k,
                                         triton.next_power_of_2(top_k), 32, width, triton.next_power_of_2(width),
                                         experts > 16, tie_bits, **in_place_launch(in_place_probs))
    return RankedMaskRoute(words, sorted_probs, counts.offsets, counts.checkpoints, window_tokens, top_k, width,
                           tables, decode)


def set_bytes(base, tokens):
    """Rank bits in use (rounded up to bytes), expert ends and checkpoints. The shared tables are reported apart."""
    return -(-tokens * base.width // 8) + base.offsets.nbytes + base.checkpoints.nbytes


def shared_bytes(base):
    return base.table.nbytes + base.codec.nbytes


def expand_fc1(base, tokens, destination):
    experts, expert_block, width, top_k, classes, two = _shape(base)
    tile = min(base.window_tokens, 64)
    _expand[(triton.cdiv(tokens, tile),)](base.words, base.table, base.checkpoints, base.offsets,
                                          destination, tokens, experts, base.window_tokens, tile, expert_block,
                                          base.window_tokens, width, top_k, classes, two)
    return destination


def rank_map(route, tokens, destination):
    base = route.base
    experts, expert_block, width, top_k, classes, two = _shape(base)
    tile = min(base.window_tokens, 64)
    capacity = route.exceptions.numel()
    tie_bits = route.flips is not None
    _rank_map[(triton.cdiv(tokens, tile),)](
        base.words, base.table, base.checkpoints, base.offsets, base.probs,
        route.flips if tie_bits else route.count, route.exceptions, route.count, destination, tokens, top_k,
        triton.next_power_of_2(top_k), experts, base.window_tokens, tile, expert_block, base.window_tokens, width,
        classes, two, tie_bits, capacity, min(64, triton.next_power_of_2(capacity)))
    return destination


def combine(source, route, tokens, *, tile_tokens=8, block=128, column_tiles=8):
    base = route.base
    experts, expert_block, width, top_k, classes, two = _shape(base)
    hidden = source.shape[1]
    capacity = route.exceptions.numel()
    tie_bits = route.flips is not None
    output = source.new_empty((tokens, hidden))
    column_tiles = min(column_tiles, triton.cdiv(hidden, block))
    _combine[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block * column_tiles))](
        source, base.words, base.table, base.checkpoints, base.offsets, base.probs,
        route.flips if tie_bits else route.count, route.exceptions, route.count, output, source.stride(0), tokens,
        top_k, triton.next_power_of_2(top_k), experts, base.window_tokens, tile_tokens, expert_block,
        base.window_tokens, width, classes, two, hidden, block, column_tiles, tie_bits, capacity,
        min(64, triton.next_power_of_2(capacity)))
    return output


def restore(route, tokens, space, *, block=32, inline=True):
    base = route.base
    experts, expert_block, width, top_k, classes, two = _shape(base)
    capacity = route.exceptions.numel()
    tie_bits = route.flips is not None
    _restore[(triton.cdiv(tokens, block),)](
        base.words, base.table, base.probs, space["slot_ids"], space["slot_probs"],
        route.flips if tie_bits else route.count, route.exceptions, route.count, tokens, experts, expert_block,
        top_k, triton.next_power_of_2(top_k), block, width, classes, two, tie_bits, capacity,
        min(64, triton.next_power_of_2(capacity)), inline)
    return space["slot_ids"], space["slot_probs"]
