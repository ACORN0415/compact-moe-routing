"""Address sparse lists and dense masks by their first expert-major row."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


class RankPayloadRoute(NamedTuple):
    tokens: None
    offsets: torch.Tensor
    payload: torch.Tensor
    bases: torch.Tensor
    tile_tokens: int


@triton.jit
def _select_bucket(bases, expert, rows, valid, buckets: tl.constexpr, first=None, limit=None):
    # upper_bound skips empty buckets with repeated prefixes.
    if first is None:
        lo = tl.full(rows.shape, 0, tl.int32)
        hi = tl.where(valid, buckets, 0)
    else:
        lo = tl.where(valid, first, 0)
        hi = tl.where(valid, limit, 0)
    while tl.sum((lo < hi).to(tl.int32)) > 0:
        active = lo < hi
        mid = lo + (hi - lo) // 2
        base = tl.load(bases + expert * buckets + mid, active, 0)
        lo = tl.where(active & (base <= rows), mid + 1, lo)
        hi = tl.where(active & (base > rows), mid, hi)
    return tl.maximum(lo - 1, 0)


@triton.jit
def _bounds(bases, ends, expert, bucket, valid, buckets: tl.constexpr):
    index = expert * buckets + bucket
    base = tl.load(bases + index, valid, 0).to(tl.int32)
    has_next = bucket + 1 < buckets
    next_base = tl.load(bases + index + 1, valid & has_next, 0).to(tl.int32)
    expert_end = tl.load(ends + expert + tl.zeros(bucket.shape, tl.int32), valid & ~has_next, 0)
    return base, tl.where(has_next, next_base, expert_end) - base


@triton.jit
def _payload_rank(payload, bases, ends, expert, token, valid, buckets: tl.constexpr,
                  tile_tokens: tl.constexpr):
    bucket = token // tile_tokens
    pos = token % tile_tokens
    base, count = _bounds(bases, ends, expert, bucket, valid, buckets)
    byte = tl.arange(0, tile_tokens // 8)
    dense = count >= tile_tokens // 8
    payload_byte = tl.load(payload + base[:, None] + byte[None, :],
                           valid[:, None] & (byte[None, :] < count[:, None]), 0)
    sparse_rank = tl.sum(((byte[None, :] < count[:, None])
                         & (payload_byte < pos[:, None])).to(tl.int32), 1)
    earlier = tl.minimum(tl.maximum(pos[:, None] - byte[None, :] * 8, 0), 8)
    dense_rank = tl.sum(libdevice.popc((payload_byte.to(tl.int32) & ((1 << earlier) - 1))), 1)
    return base + tl.where(dense, dense_rank, sparse_rank)


@triton.jit
def _payload_select(payload, bases, ends, expert, rows, valid, buckets: tl.constexpr,
                    tile_tokens: tl.constexpr):
    bucket = _select_bucket(bases, expert, rows, valid, buckets)
    base, count = _bounds(bases, ends, expert, bucket, valid, buckets)
    dense = count >= tile_tokens // 8
    sparse = tl.load(payload + rows, valid & ~dense, 0).to(tl.int32)
    byte = tl.arange(0, tile_tokens // 8)
    masks = tl.load(payload + base[:, None] + byte[None, :],
                    (valid & dense)[:, None], 0).to(tl.uint32)
    counts = libdevice.popc(masks.to(tl.int32))
    earlier = tl.cumsum(counts, 1) - counts
    ordinal = (rows - base)[:, None]
    hit = (earlier <= ordinal) & (ordinal < earlier + counts)
    byte_index = tl.sum(tl.where(hit, byte[None, :], 0), 1)
    mask = tl.reduce_or(tl.where(hit, masks, 0), 1)
    rank = tl.sum(tl.where(hit, ordinal - earlier + 1, 0), 1)
    bit = tl.inline_asm_elementwise(
        "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
        args=(mask, rank), dtype=tl.int32, is_pure=True, pack=1,
    )
    return bucket * tile_tokens + tl.where(dense, byte_index * 8 + bit, sparse)


@triton.jit
def _encode(words, bases, ends, payload, word_count: tl.constexpr,
            buckets: tl.constexpr, tile_tokens: tl.constexpr):
    bucket = tl.program_id(0)
    expert = tl.program_id(1)
    first_word = bucket * (tile_tokens // 32)
    byte = tl.arange(0, tile_tokens // 8)
    base, count = _bounds(bases, ends, expert, bucket, True, buckets)
    if count >= tile_tokens // 8:
        word = first_word + byte // 4
        bitmap = tl.load(words + expert * word_count + word, word < word_count, 0)
        tl.store(payload + base + byte, bitmap >> ((byte % 4) * 8))
    elif count > 0:
        local_word = tl.arange(0, tile_tokens // 32)
        word = first_word + local_word
        bitmap = tl.load(words + expert * word_count + word, word < word_count, 0)
        counts = libdevice.popc(bitmap.to(tl.int32))
        earlier = tl.cumsum(counts) - counts
        hit = (earlier[None, :] <= byte[:, None]) & (byte[:, None] < (earlier + counts)[None, :])
        word_index = tl.sum(tl.where(hit, local_word[None, :], 0), 1)
        mask = tl.reduce_or(tl.where(hit, bitmap[None, :], 0), 1)
        rank = tl.sum(tl.where(hit, byte[:, None] - earlier[None, :] + 1, 0), 1)
        bit = tl.inline_asm_elementwise(
            "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
            args=(mask, rank), dtype=tl.int32, is_pure=True, pack=1,
        )
        tl.store(payload + base + byte, word_index * 32 + bit, byte < count)


def encode_rank_payload(bitmap, count):
    """Reserve one byte per assignment. A bucket with n assignments owns n bytes."""
    tile_tokens = bitmap.sample_words * 32
    payload = torch.empty(count, dtype=torch.uint8, device=bitmap.words.device)
    with torch.cuda.device(payload.device):
        _encode[(bitmap.bases.shape[1], bitmap.bases.shape[0])](
            bitmap.words, bitmap.bases, bitmap.offsets, payload, bitmap.words.shape[1],
            bitmap.bases.shape[1], tile_tokens, num_warps=1,
        )
    return RankPayloadRoute(None, bitmap.offsets, payload, bitmap.bases, tile_tokens)
