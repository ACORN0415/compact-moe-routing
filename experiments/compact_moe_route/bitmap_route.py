"""Keep expert membership and rank prefixes live through ordered MoE combine."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG,
    _strides,
    grouped_gemm_direct_kernel,
    num_row_slots,
)
from experiments.compact_moe_route.bucket_list import BucketListRoute, _coded_rank, _list_rank
from experiments.compact_moe_route.packed_inverse import PackedInverseRoute, _unpack_row
from experiments.compact_moe_route.plane_route import PlaneRoute, _plane_row
from experiments.compact_moe_route.quotient_route import QuotientRoute, _quotient_row, quotient_router_ids
from experiments.compact_moe_route.rank_payload import RankPayloadRoute, _payload_rank, encode_rank_payload
from experiments.compact_moe_route.tile_ticket import TicketRoute, _ticket_rows
from moe_forward import Route, _combine_token_kernel, _route_index_dtype


class BitmapRoute(NamedTuple):
    tokens: torch.Tensor | None
    offsets: torch.Tensor
    words: torch.Tensor
    bases: torch.Tensor
    sample_words: int = 1


@triton.jit
def _pack(ids, words, tokens, word_count: tl.constexpr, experts: tl.constexpr,
          top_k: tl.constexpr, k_block: tl.constexpr):
    word = tl.program_id(0)
    plane = tl.program_id(1)
    lane = tl.arange(0, 32)
    slot = tl.arange(0, k_block)
    token = word * 32 + lane
    expert = tl.load(ids + token[:, None] * top_k + slot[None, :],
                     (token[:, None] < tokens) & (slot[None, :] < top_k), other=-1)
    relative = expert.to(tl.int32) - plane * 32
    hit = (relative >= 0) & (relative < 32)
    selected = tl.where(hit, tl.full((), 1, tl.uint32) << (relative & 31), 0)
    token_masks = tl.reduce_or(selected, 1)
    membership = (token_masks[None, :] >> lane[:, None]) & 1
    packed = tl.sum(membership << lane[None, :], 1)
    global_expert = plane * 32 + lane
    tl.store(words + global_expert * word_count + word, packed, global_expert < experts)


@triton.jit
def _word_totals(words, totals, size: tl.constexpr, block: tl.constexpr):
    chunk = tl.program_id(0)
    index = chunk * block + tl.arange(0, block)
    word = tl.load(words + index, index < size, 0).to(tl.int32)
    tl.store(totals + chunk, tl.sum(libdevice.popc(word)))


@triton.jit
def _prefix(words, bases, ends, word_count: tl.constexpr, experts: tl.constexpr,
            block: tl.constexpr, sample_words: tl.constexpr, totals=None, chunks: tl.constexpr = 0):
    chunk = tl.program_id(0)
    i = chunk * block + tl.arange(0, block)
    word = tl.load(words + i, i < experts * word_count, 0)
    count = libdevice.popc(word.to(tl.int32))
    end = tl.cumsum(count)
    if totals is not None:
        preceding = tl.arange(0, triton.next_power_of_2(chunks))
        end += tl.sum(tl.load(totals + preceding, preceding < chunk, 0))
    word = i % word_count
    sample = (i // word_count) * tl.cdiv(word_count, sample_words) + word // sample_words
    tl.store(bases + sample, end - count, (i < experts * word_count) & (word % sample_words == 0))
    tl.store(ends + i // word_count, end, (i < experts * word_count) & (i % word_count == word_count - 1))


@triton.jit
def _rank(words, bases, expert, token, word_count: tl.constexpr, valid, sample_words: tl.constexpr = 1):
    word = token // 32
    sample = word // sample_words
    base = tl.load(bases + expert * tl.cdiv(word_count, sample_words) + sample, valid, 0)
    if sample_words > 1:
        first = sample * sample_words
        for lane in tl.static_range(sample_words - 1):
            earlier_word = tl.load(words + expert * word_count + first + lane,
                                   valid & (first + lane < word), 0)
            base = base.to(tl.int32) + libdevice.popc(earlier_word.to(tl.int32))
    bitmap = tl.load(words + expert * word_count + word, valid, 0)
    earlier = (tl.full((), 1, tl.uint32) << (token & 31)) - 1
    return base + libdevice.popc((bitmap & earlier).to(tl.int32))


@triton.jit
def _emit(ids, words, bases, token_ids, inverse, assignments,
          count, word_count: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < count
    expert = tl.load(ids + i, valid, 0).to(tl.int32)
    token = i // top_k
    row = _rank(words, bases, expert, token, word_count, valid)
    if token_ids is not None:
        tl.store(token_ids + row, token, valid)
    if inverse is not None:
        tl.store(inverse + i, row, valid)
    if assignments is not None:
        tl.store(assignments + row, i, valid)


def prepare_bitmap(ids, experts, *, materialize=False, implicit_gather=False,
                   keep_assignments=False, index_layout="mixed", sample_words=1, scan_block=0, inverse_only=False):
    """Requires contiguous, valid, distinct top-k experts per token."""
    tokens, top_k = ids.shape
    word_count = triton.cdiv(tokens, 32)
    count = ids.numel()
    if (not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.int32, torch.int64)
            or not (1 <= top_k <= experts <= 1024) or not 1 <= word_count <= 512
            or word_count * experts > 131072 or scan_block not in (0, 128, 256, 512)):
        raise ValueError("Unsupported bitmap routing shape")
    if sample_words not in (1, 2, 4, 8) or (sample_words != 1 and not implicit_gather):
        raise ValueError("Sampled prefixes require implicit gather")
    if inverse_only and not materialize:
        raise ValueError("Inverse-only output requires materialization")
    if keep_assignments and not materialize:
        raise ValueError("Assignments require materialized routing")
    if materialize and implicit_gather:
        raise ValueError("Materialized routing requires explicit gather IDs")
    words = torch.empty((experts, word_count), dtype=torch.uint32, device=ids.device)
    # Allow the prefix of an empty trailing word to equal count.
    base_dtype = torch.uint16 if count < 65536 else torch.int32
    bases = torch.empty((experts, triton.cdiv(word_count, sample_words)),
                        dtype=base_dtype, device=ids.device)
    offsets = torch.empty(experts, dtype=torch.int32, device=ids.device)
    token_layout = "uint16" if index_layout == "mixed" else index_layout
    token_ids = (None if implicit_gather or inverse_only else
                 torch.empty(count, dtype=_route_index_dtype(tokens, token_layout), device=ids.device))
    inverse = (torch.empty(count, dtype=_route_index_dtype(count, index_layout), device=ids.device)
               if materialize else None)
    assignments = torch.empty_like(inverse) if keep_assignments else None
    with torch.cuda.device(ids.device):
        _pack[(word_count, triton.cdiv(experts, 32))](
            ids, words, tokens, word_count, experts, top_k, triton.next_power_of_2(top_k),
        )
        entries = word_count * experts
        parallel = scan_block or (512 if entries > 16384 else 0)
        if parallel:
            chunks = triton.cdiv(entries, parallel)
            totals = torch.empty(chunks, dtype=torch.int32, device=ids.device)
            _word_totals[(chunks,)](words, totals, entries, parallel)
            _prefix[(chunks,)](words, bases, offsets, word_count, experts, parallel, sample_words, totals, chunks)
        else:
            _prefix[(1,)](words, bases, offsets, word_count, experts,
                          max(16, triton.next_power_of_2(entries)), sample_words, num_warps=8)
        if not implicit_gather:
            _emit[(triton.cdiv(count, 256),)](
                ids, words, bases, token_ids, inverse, assignments, count, word_count, top_k, 256,
            )
    if materialize:
        return Route(token_ids, offsets, inverse, assignments)
    return BitmapRoute(token_ids, offsets, words, bases, sample_words)


@triton.jit
def _emit_packed_inverse(ids, words, bases, output, size: tl.constexpr, top_k: tl.constexpr,
                         word_count: tl.constexpr, bits: tl.constexpr, output_words: tl.constexpr,
                         block: tl.constexpr, candidates: tl.constexpr):
    word = tl.program_id(0) * block + tl.arange(0, block)
    assignment = word[:, None] * 32 // bits + tl.arange(0, candidates)[None, :]
    shift = assignment * bits - word[:, None] * 32
    valid = (word[:, None] < output_words) & (assignment < size) & (shift < 32)
    expert = tl.load(ids + assignment, valid, 0).to(tl.int32)
    row = _rank(words, bases, expert, assignment // top_k, word_count, valid).to(tl.uint32)
    contribution = tl.where(shift < 0, row >> ((-shift) & 31), row << (shift & 31))
    encoded = tl.reduce_or(tl.where(valid, contribution, 0), 1)
    tl.store(output + word, encoded, word < output_words)


def prepare_packed_inverse(ids, experts, *, scan_block=0):
    size = ids.numel()
    bits = max(1, (size - 1).bit_length())
    bitmap = prepare_bitmap(ids, experts, implicit_gather=True, scan_block=scan_block)
    output_words = triton.cdiv(size * bits, 32)
    packed = torch.empty(output_words, dtype=torch.uint32, device=ids.device)
    block = 64
    candidates = triton.next_power_of_2(triton.cdiv(32, bits) + 1)
    with torch.cuda.device(ids.device):
        _emit_packed_inverse[(triton.cdiv(output_words, block),)](
            ids, bitmap.words, bitmap.bases, packed, size, ids.shape[1], bitmap.words.shape[1], bits,
            output_words, block, candidates,
        )
    return PackedInverseRoute(None, bitmap.offsets, packed, bits)


def prepare_rank_payload(ids, experts, *, tile_tokens=64):
    if tile_tokens not in (32, 64, 128, 256):
        raise ValueError("Rank-addressed payloads require a 32-, 64-, 128- or 256-token bucket")
    bitmap = prepare_bitmap(ids, experts, implicit_gather=True, sample_words=tile_tokens // 32)
    return encode_rank_payload(bitmap, ids.numel())


def bitmap_up(a, up, route, assignments, *, swiglu=True):
    """Gather original tokens through rank-select inside the unchanged GEMM tile."""
    experts, hidden, columns = up.shape
    width = columns // 2 if swiglu else columns
    out = a.new_empty((assignments, width))
    cfg = DEFAULT_CONFIG
    slots = num_row_slots(assignments, experts, cfg["BLOCK_M"])
    bitmap_route = isinstance(route, BitmapRoute)
    list_route = isinstance(route, BucketListRoute)
    if bitmap_route:
        payload = None
    else:
        payload = route.positions if list_route else route.payload
    with torch.cuda.device(a.device):
        grouped_gemm_direct_kernel[(slots * triton.cdiv(width, cfg["BLOCK_N"]),)](
            a, up, out, route.offsets, assignments, width, hidden, experts, slots,
            *_strides(a, up, out), BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
            BLOCK_E=max(16, triton.next_power_of_2(experts)), GROUP_M=cfg["GROUP_M"],
            SWIGLU=swiglu, input_rows=a.shape[0], bitmap_bases=route.bases,
            bitmap_words=route.words if bitmap_route else None,
            BITMAP_WORDS=route.words.shape[1] if bitmap_route else 0,
            BITMAP_SAMPLE_WORDS=route.sample_words if bitmap_route else 1,
            route_payload=payload, PAYLOAD_BUCKETS=0 if bitmap_route else route.bases.shape[1],
            PAYLOAD_TOKENS=0 if bitmap_route else route.tile_tokens,
            route_anchors=route.select_buckets if list_route else None,
            LIST_SAMPLE_ROWS=route.sample_rows if list_route else -1,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
    return out


def bitmap_down_slot_order(activated, down, route, ids, *, slot_major=False):
    """Write each FP16 expert row directly into its original top-k slot."""
    experts, intermediate, hidden = down.shape
    assignments = activated.shape[0]
    out = activated.new_empty((assignments, hidden))
    cfg = DEFAULT_CONFIG
    slots = num_row_slots(assignments, experts, cfg["BLOCK_M"])
    with torch.cuda.device(activated.device):
        grouped_gemm_direct_kernel[(slots * triton.cdiv(hidden, cfg["BLOCK_N"]),)](
            activated, down, out, route.offsets, assignments, hidden, intermediate, experts, slots,
            *_strides(activated, down, out), BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
            BLOCK_K=cfg["BLOCK_K"], BLOCK_E=max(16, triton.next_power_of_2(experts)),
            GROUP_M=cfg["GROUP_M"], bitmap_words=route.words, bitmap_bases=route.bases,
            BITMAP_WORDS=route.words.shape[1], BITMAP_SAMPLE_WORDS=route.sample_words,
            output_route_ids=ids, TOP_K=ids.shape[1],
            OUTPUT_SLOT_MAJOR=slot_major, output_tokens=ids.shape[0],
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
    return out


def combine_slot_order(source, probs, *, slot_major=False, block=256):
    tokens, top_k = probs.shape
    hidden = source.shape[1]
    out = source.new_empty((tokens, hidden))
    with torch.cuda.device(source.device):
        _combine_token_kernel[(tokens, triton.cdiv(hidden, block))](
            source, None, probs, out, source.stride(0), out.stride(0), hidden, top_k, block,
            tokens if slot_major else 0,
        )
    return out


@triton.jit
def _combine(source, ids, probs, words, bases, out, source_stride,
             word_count: tl.constexpr, hidden: tl.constexpr, top_k: tl.constexpr,
             block: tl.constexpr, sample_words: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.full((block,), 0, tl.float32)
    for slot in tl.static_range(top_k):
        assignment = token * top_k + slot
        expert = tl.load(ids + assignment).to(tl.int32)
        row = _rank(words, bases, expert, token, word_count, True, sample_words)
        value = tl.load(source + row.to(tl.int64) * source_stride + cols, cols < hidden, 0)
        weight = tl.load(probs + assignment)
        acc += value.to(tl.float32) * weight.to(tl.float32)
    tl.store(out + token.to(tl.int64) * hidden + cols, acc, cols < hidden)


@triton.jit
def _combine_parallel(source, ids, inverse, probs, words, bases, out, source_stride,
                      word_count: tl.constexpr, hidden: tl.constexpr, top_k: tl.constexpr,
                      block: tl.constexpr, slot_block: tl.constexpr, preload_rows: tl.constexpr,
                      sample_words: tl.constexpr = 1, ends=None,
                      payload_tokens: tl.constexpr = 0, list_route: tl.constexpr = False,
                      code_mode: tl.constexpr = "", expert_bits: tl.constexpr = 0,
                      ticket_boundaries=None, ticket_active=None, ticket_words: tl.constexpr = 0,
                      ticket_expert_words: tl.constexpr = 0, ticket_experts: tl.constexpr = 0,
                      ticket_direct: tl.constexpr = False, ticket_high_cut=None, ticket_bands: tl.constexpr = 0,
                      ticket_cutoff_kind: tl.constexpr = "", tile_output: tl.constexpr = False,
                      packed_bits: tl.constexpr = 0, ticket_byte_ends: tl.constexpr = False,
                      plane_routes: tl.constexpr = 0, rank_bits: tl.constexpr = 0,
                      quotient_directory=None, quotient_group: tl.constexpr = 0,
                      quotient_stride: tl.constexpr = 0, quotient_leaf: tl.constexpr = 0,
                      quotient_max: tl.constexpr = 0, forecast_row_bits: tl.constexpr = 0,
                      slot_certificate: tl.constexpr = False, relative_forecast: tl.constexpr = False,
                      cutoff_bits: tl.constexpr = 0, cutoff_highs=None, cutoff_samples=None,
                      cutoff_bins: tl.constexpr = 0, cutoff_high_words: tl.constexpr = 0,
                      cutoff_interval: tl.constexpr = 32, column_tiles: tl.constexpr = 1):
    token = tl.program_id(0)
    slot = tl.arange(0, slot_block)
    assignments = token * top_k + slot
    if rank_bits:
        rows = _quotient_row(inverse, ids, ends, words, quotient_directory, cutoff_highs, cutoff_samples,
                             assignments, slot < top_k, top_k, packed_bits, rank_bits, quotient_group,
                             quotient_stride, quotient_leaf, quotient_max, forecast_row_bits, slot_certificate,
                             relative_forecast, cutoff_bits, cutoff_bins, cutoff_high_words, cutoff_interval)
    elif plane_routes:
        rows = _plane_row(words, bases, assignments, slot < top_k, expert_bits, plane_routes)
    elif inverse is None:
        expert = tl.load(ids + assignments, slot < top_k, 0).to(tl.int32)
        if tile_output:
            rows = (token // payload_tokens) * payload_tokens * top_k + expert
        elif ticket_boundaries is not None:
            rows = _ticket_rows(ticket_boundaries, ticket_active, bases, expert,
                                token + tl.zeros(slot.shape, tl.int32), slot < top_k,
                                word_count, payload_tokens, ticket_words, ticket_expert_words, ticket_experts, ticket_direct,
                                ticket_high_cut, ticket_bands, ticket_cutoff_kind, ticket_byte_ends)
        elif code_mode != "":
            rows = _coded_rank(words, bases, ends, expert, token + tl.zeros(slot.shape, tl.int32),
                               slot < top_k, word_count, payload_tokens, expert_bits, code_mode)
        elif list_route:
            rows = _list_rank(words, bases, ends, expert, token + tl.zeros(slot.shape, tl.int32),
                              slot < top_k, word_count, payload_tokens)
        elif payload_tokens:
            rows = _payload_rank(words, bases, ends, expert, token + tl.zeros(slot.shape, tl.int32),
                                 slot < top_k, word_count, payload_tokens)
        else:
            rows = _rank(words, bases, expert, token, word_count, slot < top_k, sample_words)
    elif packed_bits:
        rows = _unpack_row(inverse, assignments, slot < top_k, packed_bits)
    else:
        rows = tl.load(inverse + assignments, slot < top_k, 0).to(tl.int32)
    weights = tl.load(probs + assignments, slot < top_k, 0).to(tl.float32)
    for tile_offset in range(column_tiles):
        cols = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(0, block)
        if preload_rows:
            values = tl.load(source + rows[:, None].to(tl.int64) * source_stride + cols[None, :],
                             (slot[:, None] < top_k) & (cols[None, :] < hidden), 0)
        acc = tl.full((block,), 0, tl.float32)
        for i in tl.static_range(top_k):
            weight = tl.gather(weights, tl.full((1,), i, tl.int32), 0).reshape(())
            if preload_rows:
                value = tl.gather(values, tl.full((1, block), i, tl.int32), 0).reshape((block,))
            else:
                row = tl.gather(rows, tl.full((1,), i, tl.int32), 0).reshape(())
                value = tl.load(source + row.to(tl.int64) * source_stride + cols, cols < hidden, 0)
            acc = tl.fma(value.to(tl.float32), weight, acc)
        tl.store(out + token.to(tl.int64) * hidden + cols, acc, cols < hidden)


def combine_bitmap(source, ids, probs, route, *, block=256, num_warps=4, schedule="serial", column_tiles=1):
    """Combine expert rows, optionally sharing one quotient lookup across output tiles."""
    if column_tiles < 1 or (column_tiles != 1 and not isinstance(route, QuotientRoute)):
        raise ValueError("Multiple column tiles require a quotient route")
    codes = route.codes if isinstance(route, (BucketListRoute, TicketRoute)) else None
    # Encoded formats infer the shape without reading the original expert IDs.
    if isinstance(route, (PackedInverseRoute, PlaneRoute, QuotientRoute)):
        lookup = probs
    else:
        lookup = codes if codes is not None else ids
    if lookup is None:
        raise ValueError("Uncoded routing requires expert IDs")
    tokens, top_k = lookup.shape
    hidden = source.shape[1]
    out = source.new_empty((tokens, hidden))
    with torch.cuda.device(lookup.device):
        grid = (tokens, triton.cdiv(hidden, block * column_tiles))
        if isinstance(route, PackedInverseRoute):
            _combine_parallel[grid](
                source, None, route.words, probs, None, None, out, source.stride(0), 0, hidden, top_k,
                block, triton.next_power_of_2(top_k), schedule == "parallel_rows", packed_bits=route.bits,
                num_warps=num_warps,
            )
        elif isinstance(route, QuotientRoute):
            router_ids = quotient_router_ids(route, ids, probs.device, tokens, top_k)
            _combine_parallel[grid](
                source, router_ids, route.words, probs, route.cutoffs, None, out, source.stride(0), 0,
                hidden, top_k, block, triton.next_power_of_2(top_k), schedule == "parallel_rows",
                ends=route.offsets, packed_bits=route.bits, rank_bits=route.rank_bits,
                quotient_directory=route.directory, quotient_group=route.group_tokens,
                quotient_stride=route.directory.shape[-1] if route.directory is not None else 0,
                quotient_leaf=route.leaf_width,
                quotient_max=triton.cdiv(route.group_tokens or tokens, 1 << route.rank_bits),
                forecast_row_bits=route.forecast_row_bits, slot_certificate=route.slot_certificate, relative_forecast=route.relative_forecast,
                cutoff_bits=route.cutoff_bits, cutoff_highs=route.cutoff_highs, cutoff_samples=route.cutoff_samples,
                cutoff_bins=route.cutoff_bins, cutoff_interval=route.cutoff_interval,
                cutoff_high_words=route.cutoff_highs.numel() if route.cutoff_highs is not None else 0,
                column_tiles=column_tiles, num_warps=num_warps,
            )
        elif isinstance(route, PlaneRoute):
            _combine_parallel[grid](
                source, None, None, probs, route.planes, route.bases, out, source.stride(0), 0,
                hidden, top_k, block, triton.next_power_of_2(top_k), schedule == "parallel_rows",
                expert_bits=route.expert_bits, plane_routes=route.group_routes, num_warps=num_warps,
            )
        elif isinstance(route, TicketRoute):
            if schedule not in ("parallel_ranks", "parallel_rows"):
                raise ValueError("Tile tickets require parallel rank decoding")
            active = route.active_experts
            _combine_parallel[grid](
                source, route.codes, None, probs, None, route.bases, out, source.stride(0),
                route.bases.shape[1], hidden, top_k, block, triton.next_power_of_2(top_k),
                schedule == "parallel_rows", payload_tokens=route.tile_tokens,
                ticket_boundaries=route.boundaries, ticket_active=active, ticket_words=route.boundaries.shape[1],
                ticket_expert_words=0 if active is None else active.shape[1],
                ticket_experts=route.bases.shape[0], ticket_direct=route.direct, ticket_high_cut=route.high_cut,
                ticket_bands=0 if route.high_cut is None else route.high_cut.shape[1], ticket_cutoff_kind=route.cutoff_kind,
                ticket_byte_ends=route.byte_ends, num_warps=num_warps,
            )
        elif isinstance(route, (RankPayloadRoute, BucketListRoute)):
            list_route = isinstance(route, BucketListRoute)
            payload = route.positions if list_route else route.payload
            if schedule not in ("parallel_ranks", "parallel_rows"):
                raise ValueError("Rank-addressed payloads require parallel rank decoding")
            _combine_parallel[grid](
                source, lookup, None, probs, payload, route.bases, out, source.stride(0),
                route.bases.shape[1], hidden, top_k, block, triton.next_power_of_2(top_k),
                schedule == "parallel_rows", 1, route.offsets, route.tile_tokens, list_route,
                route.code_mode if list_route else "", (route.offsets.numel() - 1).bit_length(), num_warps=num_warps,
            )
        elif schedule == "serial":
            _combine[grid](source, ids, probs, route.words, route.bases, out, source.stride(0),
                           route.words.shape[1], hidden, top_k, block, route.sample_words, num_warps=num_warps)
        elif schedule in ("parallel_ranks", "parallel_rows"):
            _combine_parallel[grid](
                source, ids, None, probs, route.words, route.bases, out, source.stride(0),
                route.words.shape[1], hidden, top_k, block, triton.next_power_of_2(top_k),
                schedule == "parallel_rows", route.sample_words, num_warps=num_warps,
            )
        else:
            raise ValueError(f"Unknown combine schedule {schedule}")
    return out

def combine_ticket_output(source, probs, codes, tile_tokens):
    tokens, top_k = codes.shape
    hidden = source.shape[1]
    out = source.new_empty((tokens, hidden))
    block = 256
    with torch.cuda.device(codes.device):
        _combine_parallel[(tokens, triton.cdiv(hidden, block))](
            source, codes, None, probs, None, None, out, source.stride(0), 0, hidden, top_k,
            block, triton.next_power_of_2(top_k), False, payload_tokens=tile_tokens, tile_output=True,
        )
    return out
