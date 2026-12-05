"""One local permutation per token tile, translated to global expert rows."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from experiments.compact_moe_route.bucket_list import _encode_positions, _scan_counts


class TicketRoute(NamedTuple):
    offsets: torch.Tensor
    codes: torch.Tensor
    bases: torch.Tensor
    boundaries: torch.Tensor
    active_experts: torch.Tensor | None
    tile_tokens: int
    direct: bool
    high_cut: torch.Tensor | None
    cutoff_kind: str
    byte_ends: bool


@triton.jit
def _ticket_directory(ids, bases, starts, boundaries, active, codes, tokens: tl.constexpr,
                      experts: tl.constexpr, top_k: tl.constexpr, tile_tokens: tl.constexpr,
                      buckets: tl.constexpr, expert_block: tl.constexpr, route_block: tl.constexpr,
                      ticket_words: tl.constexpr, expert_words: tl.constexpr, packed: tl.constexpr, direct: tl.constexpr,
                      scan_active=None, base_stride: tl.constexpr = 0, scan_active_words: tl.constexpr = 0,
                      high_cut=None, bands: tl.constexpr = 0, byte_ends: tl.constexpr = False):
    bucket = tl.program_id(0)
    if high_cut is not None:
        band = tl.arange(0, triton.next_power_of_2(bands))
        tl.store(high_cut + bucket * bands + band, base_stride, band < bands)
    local = tl.arange(0, route_block)
    index = bucket * tile_tokens * top_k + local
    valid = (local < tile_tokens * top_k) & (index < tokens * top_k)
    selected = tl.load(ids + index, valid, 0).to(tl.int32)
    count = tl.histogram(selected, expert_block, mask=valid)
    expert = tl.arange(0, expert_block)
    start = tl.cumsum(count) - count
    is_active = count > 0
    directory_entry = expert * buckets + bucket
    if direct:
        # Inclusive endpoints fit in two bytes even for all 256 tickets.
        # Inverted endpoints encode an empty run. The scan overwrites this scratch.
        interval = tl.where(is_active, ((start + count - 1) << 8) | start, 255)
        if scan_active is None:
            tl.store(bases + directory_entry, interval, expert < experts)
        else:
            local_run = tl.cumsum(is_active.to(tl.int32)) - 1
            tl.store(bases + bucket * base_stride + local_run, interval, is_active & (expert < experts))
        key = tl.where(valid, ((selected << 8) | local).to(tl.uint32), 0xffffffff)
        sorted_keys = tl.sort(key, descending=False)
        original_slot = (sorted_keys & 255).to(tl.int32)
        tl.store(codes + bucket * tile_tokens * top_k + original_slot, local, sorted_keys != 0xffffffff)
    else:
        tl.store(bases + directory_entry, count, expert < experts)
        if packed:
            run = tl.cumsum(is_active.to(tl.int32)) - 1
            tl.store(starts + directory_entry, (run << 8) | start, is_active & (expert < experts))
        else:
            tl.store(starts + directory_entry, start, is_active & (expert < experts))

    if byte_ends:
        local_run = tl.cumsum(is_active.to(tl.int32)) - 1
        word = tl.arange(0, triton.next_power_of_2(ticket_words))
        complement = (255 - (start + count - 1)).to(tl.uint32) << ((local_run & 3) * 8)
        packed_ends = tl.where((word[:, None] == local_run[None, :] // 4) & is_active[None, :],
                               complement[None, :], 0)
        tl.store(boundaries + bucket * ticket_words + word, tl.reduce_or(packed_ends, 1), word < ticket_words)
    else:
        stride: tl.constexpr = 24 if direct else 32
        word = tl.arange(0, triton.next_power_of_2(ticket_words))
        if direct and (experts > 128 or scan_active is not None):
            previous = tl.gather(sorted_keys, tl.maximum(local - 1, 0), 0) >> 8
            head = (sorted_keys != 0xffffffff) & ((local == 0) | ((sorted_keys >> 8) != previous))
            mark = local
        else:
            head = is_active
            mark = start
        bit = tl.full((), 1, tl.uint32) << (mark % stride)
        marks = tl.where((word[:, None] == mark[None, :] // stride) & head[None, :], bit[None, :], 0)
        header = tl.reduce_or(marks, 1)
        if direct:
            earlier = (mark[None, :] < word[:, None] * stride) & head[None, :]
            header |= tl.sum(earlier.to(tl.uint32), 1) << stride
        tl.store(boundaries + bucket * ticket_words + word, header, word < ticket_words)

    if scan_active is not None:
        if byte_ends:
            live_expert, head = expert, is_active
        else:
            live_expert = (sorted_keys >> 8).to(tl.int32)
        word = tl.arange(0, triton.next_power_of_2(scan_active_words))
        bit = tl.full((), 1, tl.uint32) << (live_expert % 24)
        marks = tl.where((word[:, None] == live_expert[None, :] // 24) & head[None, :], bit[None, :], 0)
        prior = tl.sum(((live_expert[None, :] < word[:, None] * 24) & head[None, :]).to(tl.uint32), 1)
        header = tl.reduce_or(marks, 1) | (prior << 24)
        tl.store(scan_active + bucket * scan_active_words + word, header, word < scan_active_words)

    if active is not None:
        word = tl.arange(0, triton.next_power_of_2(expert_words))
        bit = tl.full((), 1, tl.uint32) << (expert & 31)
        marks = tl.where((word[:, None] == expert[None, :] // 32) & is_active[None, :], bit[None, :], 0)
        tl.store(active + bucket * expert_words + word, tl.reduce_or(marks, 1), word < expert_words)


@triton.jit
def _rank_byte_ends(boundaries, bucket, ticket, valid, words: tl.constexpr):
    word = tl.arange(0, triton.next_power_of_2(words))
    raw = tl.load(boundaries + bucket[:, None] * words + word[None, :],
                  valid[:, None] & (word[None, :] < words), 0)
    ends = ~raw
    limit = ticket[:, None].to(tl.uint32) * 0x01010101
    high = tl.full((), 0x80808080, tl.uint32)
    # The high sentinel prevents a borrow across bytes. Strict comparison
    # also excludes an unused lane's decoded end of 255 at the last ticket.
    low_less = (((limit & 0x7f7f7f7f) | high) - (ends & 0x7f7f7f7f) - 0x01010101) & high
    below = (~ends & limit & high) | (~(ends ^ limit) & low_less)
    return tl.sum(libdevice.popc(below.to(tl.int32)), 1)


@triton.jit
def _pack_ticket_bases(intervals, bases, starts, boundaries, ends, experts: tl.constexpr, buckets: tl.constexpr,
                       base_stride: tl.constexpr, words: tl.constexpr, block: tl.constexpr, direct: tl.constexpr,
                       byte_ends: tl.constexpr = False):
    index = tl.arange(0, block)
    bucket = index % buckets
    valid = index < experts * buckets
    raw = tl.load(intervals + index, valid, 0).to(tl.int32)
    if direct:
        start = raw & 255
        count = tl.maximum((raw >> 8) - start + 1, 0)
        if byte_ends:
            run = _rank_byte_ends(boundaries, bucket, start, valid & (count > 0), words)
        else:
            header = tl.load(boundaries + bucket * words + start // 24, valid & (count > 0), 0)
            earlier = (tl.full((), 1, tl.uint32) << (start % 24 + 1)) - 1
            run = (header >> 24).to(tl.int32) + libdevice.popc((header & earlier).to(tl.int32)) - 1
    else:
        count = raw
        start = tl.load(starts + index, valid & (count > 0), 0).to(tl.int32)
        run = start >> 8
    end = tl.cumsum(tl.where(valid, count, 0))
    # The destination permutes a subset of the input buffer. Finish every
    # load before allowing any thread to overwrite that buffer.
    tl.debug_barrier()
    base = end - count
    if direct:
        # Earlier experts contribute at least as many rows globally
        # as they contributed to this tile. The displacement is unsigned.
        base -= start
    tl.store(bases + bucket * base_stride + run, base, valid & (count > 0))
    tl.store(ends + index // buckets, end, valid & (bucket == buckets - 1))


@triton.jit
def _scan_interval_offsets(scan_active, index, valid, buckets: tl.constexpr, base_stride: tl.constexpr,
                           scan_active_words: tl.constexpr):
    if scan_active is None:
        return index, valid
    else:
        expert, bucket = index // buckets, index % buckets
        word = tl.load(scan_active + bucket * scan_active_words + expert // 24, valid, 0)
        bit = tl.full((), 1, tl.uint32) << (expert % 24)
        present = valid & ((word & bit) != 0)
        # A full 256-prefix can wrap only for a word with no active experts.
        run = (word >> 24).to(tl.int32) + libdevice.popc((word & (bit - 1)).to(tl.int32))
        return bucket * base_stride + run, present


@triton.jit
def _ticket_scan_totals(intervals, totals, scan_active, size: tl.constexpr, buckets: tl.constexpr,
                        base_stride: tl.constexpr, scan_active_words: tl.constexpr, block: tl.constexpr):
    chunk = tl.program_id(0)
    index = chunk * block + tl.arange(0, block)
    physical, valid = _scan_interval_offsets(scan_active, index, index < size, buckets,
                                             base_stride, scan_active_words)
    raw = tl.load(intervals + physical, valid, 0).to(tl.int32)
    count = tl.maximum((raw >> 8) - (raw & 255) + 1, 0)
    tl.store(totals + chunk, tl.sum(tl.where(valid, count, 0)))


@triton.jit
def _ticket_scan_chunks(intervals, totals, bases, boundaries, ends, scan_active,
                        experts: tl.constexpr, buckets: tl.constexpr, base_stride: tl.constexpr,
                        words: tl.constexpr, scan_active_words: tl.constexpr, block: tl.constexpr,
                        chunks: tl.constexpr, high_cut=None, bands: tl.constexpr = 0, byte_ends: tl.constexpr = False):
    chunk = tl.program_id(0)
    i = tl.arange(0, triton.next_power_of_2(chunks))
    prior = tl.sum(tl.load(totals + i, i < chunk, 0))
    index = chunk * block + tl.arange(0, block)
    valid = index < experts * buckets
    bucket = index % buckets
    physical, present = _scan_interval_offsets(scan_active, index, valid, buckets, base_stride, scan_active_words)
    raw = tl.load(intervals + physical, present, 0).to(tl.int32)
    start = raw & 255
    count = tl.maximum((raw >> 8) - start + 1, 0)
    active = present & (count > 0)
    end = prior + tl.cumsum(tl.where(present, count, 0))
    if scan_active is not None:
        # Each active interval is owned by one logical (expert, tile) pair;
        # a parallel chunk reads and writes the same physical interval.
        destination = physical
    else:
        if byte_ends:
            run = _rank_byte_ends(boundaries, bucket, start, active, words)
        else:
            header = tl.load(boundaries + bucket * words + start // 24, active, 0)
            earlier = (tl.full((), 1, tl.uint32) << (start % 24 + 1)) - 1
            run = (header >> 24).to(tl.int32) + libdevice.popc((header & earlier).to(tl.int32)) - 1
        destination = bucket * base_stride + run
    delta = end - count - start
    if high_cut is not None:
        run = destination - bucket * base_stride
        for band in tl.static_range(bands):
            tl.atomic_min(high_cut + bucket * bands + band, run,
                          active & (delta >= (band + 1) * 65536), sem="relaxed")
    tl.store(bases + destination, delta, active)
    tl.store(ends + index // buckets, end, valid & (bucket == buckets - 1))


@triton.jit
def _select_run_tip(headers, run, tile_routes, words: tl.constexpr):
    word = tl.arange(0, triton.next_power_of_2(words))
    header = tl.load(headers + word, word < words, 0)
    mask = header & 0xffffff
    base = (header >> 24).to(tl.int32)
    count = libdevice.popc(mask.to(tl.int32))
    hit = (base <= run) & (run < base + count)
    winner = tl.sum(tl.where(hit, word, 0))
    selected = tl.reduce_or(tl.where(hit, mask, 0), 0)
    rank = tl.sum(tl.where(hit, run - base + 1, 0))
    bit = tl.inline_asm_elementwise(
        "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
        args=(selected, rank), dtype=tl.int32, is_pure=True, pack=1,
    )
    return tl.where(selected != 0, winner * 24 + bit, tile_routes)


@triton.jit
def _ticket_band_cuts(bases, boundaries, ends, scan_active, high_cut, tokens: tl.constexpr,
                      experts: tl.constexpr, top_k: tl.constexpr, tile_tokens: tl.constexpr,
                      base_stride: tl.constexpr, words: tl.constexpr, active_words: tl.constexpr,
                      bands: tl.constexpr):
    tile = tl.program_id(0)
    band = tl.program_id(1)
    threshold = (band + 1) * 65536
    e = tl.arange(0, triton.next_power_of_2(experts))
    ends_vector = tl.load(ends + e, e < experts, 0)
    owner = tl.sum(((e < experts) & (ends_vector <= threshold)).to(tl.int32))
    owner_start = tl.load(ends + owner - 1, owner > 0, 0)
    activity = tl.load(scan_active + tile * active_words + owner // 24)
    bit = tl.full((), 1, tl.uint32) << (owner % 24)
    present = (activity & bit) != 0
    ordinal = (activity >> 24).to(tl.int32) + libdevice.popc((activity & (bit - 1)).to(tl.int32))
    if not present:
        # For an absent expert a prefix can be exactly 256, which wraps
        # in the eight-bit header. Sum earlier masks to resolve that case.
        i = tl.arange(0, triton.next_power_of_2(active_words))
        prior = tl.load(scan_active + tile * active_words + i, i < owner // 24, 0)
        ordinal = tl.sum(libdevice.popc((prior & 0xffffff).to(tl.int32)))
        ordinal += libdevice.popc((activity & (bit - 1)).to(tl.int32))
    tile_routes = tl.minimum(tile_tokens, tokens - tile * tile_tokens) * top_k
    start = _select_run_tip(boundaries + tile * words, ordinal, tile_routes, words)
    if present:
        finish = _select_run_tip(boundaries + tile * words, ordinal + 1, tile_routes, words)
        delta = tl.load(bases + tile * base_stride + ordinal).to(tl.int32)
        # Global rows of one expert span at most tokens (< 65,536).
        # Its start therefore lifts the low 16 bits to the only valid band.
        global_start = owner_start + ((delta + start - owner_start) & 65535)
        start += tl.minimum(tl.maximum(threshold - global_start, 0), finish - start)
    tl.store(high_cut + tile * bands + band, start)


@triton.jit
def _ticket_rows(boundaries, active, bases, ticket, token, valid, buckets: tl.constexpr,
                 tile_tokens: tl.constexpr, ticket_words: tl.constexpr, expert_words: tl.constexpr,
                 experts: tl.constexpr, direct: tl.constexpr, high_cut=None, bands: tl.constexpr = 0,
                 cutoff_kind: tl.constexpr = "", byte_ends: tl.constexpr = False):
    bucket = token // tile_tokens
    if direct:
        if byte_ends:
            run = _rank_byte_ends(boundaries, bucket, ticket, valid, ticket_words)
        else:
            word = ticket // 24
            header = tl.load(boundaries + bucket * ticket_words + word, valid, 0)
            earlier = (tl.full((), 1, tl.uint32) << (ticket % 24 + 1)) - 1
            run = (header >> 24).to(tl.int32) + libdevice.popc((header & earlier).to(tl.int32)) - 1
        delta = tl.load(bases + bucket * experts + run, valid, 0).to(tl.int32)
        row = ticket + delta
        if cutoff_kind == "ticket":
            row &= 65535
        if high_cut is not None:
            key = ticket if cutoff_kind == "ticket" else run
            for band in tl.static_range(bands):
                threshold = tl.load(high_cut + bucket * bands + band, valid, 0)
                row += (key >= threshold).to(tl.int32) * 65536
        return row
    else:
        word = tl.arange(0, triton.next_power_of_2(ticket_words))
        masks = tl.load(boundaries + bucket[:, None] * ticket_words + word[None, :],
                        valid[:, None] & (word[None, :] < ticket_words), 0)
        ticket_word = ticket // 32
        earlier_bits = tl.full((), 0xffffffff, tl.uint32) >> (31 - (ticket % 32))
        masks = tl.where(word[None, :] == ticket_word[:, None], masks & earlier_bits[:, None], masks)
        masks = tl.where(word[None, :] <= ticket_word[:, None], masks, 0)
        run = tl.sum(libdevice.popc(masks.to(tl.int32)), 1) - 1
        run_start = tl.max(tl.where(masks != 0, word[None, :] * 32 + 31 - libdevice.clz(masks.to(tl.int32)), 0), 1)

        if active is None:
            base = tl.load(bases + bucket * experts + run, valid, 0).to(tl.int32)
        else:
            word = tl.arange(0, triton.next_power_of_2(expert_words))
            masks = tl.load(active + bucket[:, None] * expert_words + word[None, :],
                            valid[:, None] & (word[None, :] < expert_words), 0)
            count = libdevice.popc(masks.to(tl.int32))
            end = tl.cumsum(count, 1)
            previous = end - count
            hit = (previous <= run[:, None]) & (run[:, None] < end)
            expert_word = tl.sum(tl.where(hit, word[None, :], 0), 1)
            expert_mask = tl.reduce_or(tl.where(hit, masks, 0), 1)
            local_rank = tl.sum(tl.where(hit, run[:, None] - previous + 1, 0), 1)
            expert_bit = tl.inline_asm_elementwise(
                "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
                args=(expert_mask, local_rank), dtype=tl.int32, is_pure=True, pack=1,
            )
            expert = expert_word * 32 + expert_bit
            base = tl.load(bases + expert * buckets + bucket, valid, 0).to(tl.int32)
        return base + ticket - run_start


@triton.jit
def _expand_tickets(codes, boundaries, active, bases, dest, size: tl.constexpr, top_k: tl.constexpr,
                    buckets: tl.constexpr, tile_tokens: tl.constexpr, ticket_words: tl.constexpr,
                    expert_words: tl.constexpr, experts: tl.constexpr, block: tl.constexpr,
                    expert_order: tl.constexpr, direct: tl.constexpr, high_cut=None, bands: tl.constexpr = 0,
                    cutoff_kind: tl.constexpr = "", output_map=None, byte_ends: tl.constexpr = False):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    token = index // top_k
    code = tl.load(codes + index, valid, 0).to(tl.int32)
    row = _ticket_rows(boundaries, active, bases, code, token, valid, buckets, tile_tokens,
                       ticket_words, expert_words, experts, direct, high_cut, bands, cutoff_kind, byte_ends)
    if expert_order:
        tl.store(dest + row, token, valid)
        if output_map is not None:
            physical = (token // tile_tokens) * tile_tokens * top_k + code
            tl.store(output_map + row, physical, valid)
    else:
        tl.store(dest + index, row, valid)


def prepare_tickets(ids, experts, *, tile_tokens, packed=False, direct=False, scan_block=0,
                    compact_scan=False, narrow_deltas=False, ticket_cutoff=False, byte_ends=False):
    tokens, top_k = ids.shape
    max_experts = 1024 if direct else 128
    if (tile_tokens not in (8, 16, 32, 64, 128, 256) or not ids.is_cuda or not ids.is_contiguous()
            or ids.dtype not in (torch.int32, torch.int64) or not 1 <= top_k <= experts <= max_experts
            or tile_tokens * top_k > 256 or not 1 <= tokens <= 16384):
        raise ValueError("Ticket format requires no more than 256 assignments per token tile")
    if byte_ends and (not direct or experts > 16 or ticket_cutoff):
        raise ValueError("Byte run ends require direct routing, up to 16 experts and no ticket cutoffs")
    if scan_block and (not direct or scan_block not in (128, 256, 512)):
        raise ValueError("Parallel scan requires the direct format and a block of 128, 256 or 512 intervals")
    if ticket_cutoff and (not compact_scan or not narrow_deltas):
        raise ValueError("Ticket cutoffs require a compact scan with narrow displacements")
    if compact_scan and not scan_block:
        raise ValueError("Compact scan requires a parallel scan block")
    buckets = triton.cdiv(tokens, tile_tokens)
    if experts * buckets > (131072 if scan_block else 16384):
        raise ValueError("Too many expert/tile intervals for the selected scan")
    packed = packed or direct
    ticket_words = (triton.cdiv(min(experts, tile_tokens * top_k), 4) if byte_ends else
                    triton.cdiv(tile_tokens * top_k, 24 if direct else 32))
    expert_words = triton.cdiv(experts, 32)
    size = ids.numel()
    bands = (size - 1) // 65536 if narrow_deltas else 0
    if narrow_deltas and (not scan_block or not 1 <= bands <= 3):
        raise ValueError("Narrow displacements require a parallel scan and 65,537 to 262,144 routes")
    narrow = narrow_deltas or size < 65536 or (direct and size == 65536)
    dtype = torch.uint16 if narrow else torch.int32
    cutoff_kind = ("ticket" if ticket_cutoff else "run") if narrow_deltas else ""
    cutoff_dtype = torch.uint16 if ticket_cutoff else torch.int32
    high_cut = torch.empty((buckets, bands), dtype=cutoff_dtype, device=ids.device) if bands else None
    atomic_cut = None if ticket_cutoff else high_cut
    base_stride = min(experts, tile_tokens * top_k) if direct else experts
    bases = torch.empty((base_stride, buckets), dtype=dtype, device=ids.device)
    intervals = (bases if compact_scan or (base_stride == experts and not scan_block) else
                 torch.empty((experts, buckets), dtype=dtype, device=ids.device))
    offsets = torch.empty(experts, dtype=torch.int32, device=ids.device)
    starts = None if direct else torch.empty_like(bases, dtype=torch.uint16 if packed else torch.uint8)
    boundaries = torch.empty((buckets, ticket_words), dtype=torch.uint32, device=ids.device)
    active = (None if packed else torch.empty((buckets, expert_words), dtype=torch.uint32, device=ids.device))
    codes = torch.empty_like(ids, dtype=torch.uint8)
    scan_active_words = triton.cdiv(experts, 24) if compact_scan else 0
    scan_active = (torch.empty((buckets, scan_active_words), dtype=torch.uint32, device=ids.device)
                   if compact_scan else None)
    plane_width = 8
    with torch.cuda.device(ids.device):
        _ticket_directory[(buckets,)](
            ids, intervals, starts, boundaries, active, codes, tokens, experts, top_k, tile_tokens, buckets,
            triton.next_power_of_2(experts), triton.next_power_of_2(tile_tokens * top_k),
            ticket_words, expert_words, packed, direct, scan_active, base_stride, scan_active_words,
            atomic_cut, bands, byte_ends,
        )
        block = max(16, triton.next_power_of_2(experts * buckets))
        if scan_block:
            chunks = triton.cdiv(experts * buckets, scan_block)
            totals = torch.empty(chunks, dtype=torch.int32, device=ids.device)
            _ticket_scan_totals[(chunks,)](
                intervals, totals, scan_active, experts * buckets, buckets, base_stride, scan_active_words, scan_block,
            )
            _ticket_scan_chunks[(chunks,)](
                intervals, totals, bases, boundaries, offsets, scan_active, experts, buckets,
                base_stride, ticket_words, scan_active_words, scan_block, chunks, atomic_cut, bands, byte_ends,
            )
        elif packed:
            _pack_ticket_bases[(1,)](
                intervals, bases, starts, boundaries, offsets, experts, buckets,
                base_stride, ticket_words, block, direct, byte_ends, num_warps=8,
            )
        else:
            _scan_counts[(1,)](bases, offsets, experts, buckets, block, num_warps=8)
        if ticket_cutoff:
            _ticket_band_cuts[(buckets, bands)](
                bases, boundaries, offsets, scan_active, high_cut, tokens, experts, top_k, tile_tokens,
                base_stride, ticket_words, scan_active_words, bands, num_warps=4,
            )
        if not direct:
            _encode_positions[(buckets, triton.cdiv(experts, plane_width))](
                ids, None, None, None, codes, tokens, experts, top_k, tile_tokens, buckets,
                0, plane_width, triton.next_power_of_2(top_k), 0, "ticket", starts,
            )
    return TicketRoute(offsets, codes, bases, boundaries, active, tile_tokens, direct, high_cut, cutoff_kind, byte_ends)


def expand_tickets(route, out, *, expert_order, output_map=None):
    size = route.codes.numel()
    block = 64
    with torch.cuda.device(out.device):
        _expand_tickets[(triton.cdiv(size, block),)](
            route.codes, route.boundaries, route.active_experts, route.bases, out, size, route.codes.shape[1],
            route.bases.shape[1], route.tile_tokens, route.boundaries.shape[1],
            0 if route.active_experts is None else route.active_experts.shape[1],
            route.bases.shape[0], block, expert_order, route.direct, route.high_cut,
            0 if route.high_cut is None else route.high_cut.shape[1], route.cutoff_kind, output_map, route.byte_ends,
        )
    return out


def ticket_output_maps(route):
    size = route.codes.numel()
    tokens = torch.empty(size, dtype=torch.uint16, device=route.codes.device)
    output_map = torch.empty_like(tokens, dtype=torch.uint16 if size <= 65536 else torch.int32)
    expand_tickets(route, tokens, expert_order=True, output_map=output_map)
    return tokens, output_map
