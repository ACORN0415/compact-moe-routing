"""Build a bit-packed inverse with expert checkpoints and tile-local recounts."""

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.cutoff_bitmap import (
    bitmap_group_counts, compact_bitmap_words, pack_bitmap_prefixes, pack_local_cutoffs,
    sparse_group_counts, write_bitmap_point,
)
from experiments.compact_moe_route.ef_cutoffs import pack_sample_groups, write_point, write_zero_samples
from experiments.compact_moe_route.packed_inverse import PackedInverseRoute
from experiments.compact_moe_route.quotient_route import QuotientRoute


@triton.jit
def _max_pair(left, right):
    return tl.maximum(left, right)


@triton.jit
def _stable_tile_order(ids, start, size: tl.constexpr, experts: tl.constexpr,
                       tile_routes: tl.constexpr, tile_block: tl.constexpr):
    local = tl.arange(0, tile_block)
    index = start + local
    selected = tl.load(ids + index, (local < tile_routes) & (index < size), experts).to(tl.int32)
    order = tl.sort(selected * tile_block + local, descending=False)
    expert = order // tile_block
    slot = order % tile_block
    previous = tl.gather(expert, tl.maximum(local - 1, 0), 0)
    run_start = tl.where((local == 0) | (previous != expert), local, 0)
    before = tl.associative_scan(run_start, 0, _max_pair)
    return expert, slot, local - before


@triton.jit
def _checkpoint_counts(ids, checkpoints, size: tl.constexpr, experts: tl.constexpr,
                       window_routes: tl.constexpr, windows: tl.constexpr,
                       expert_block: tl.constexpr, window_block: tl.constexpr):
    group = tl.program_id(0)
    local = tl.arange(0, window_block)
    index = group * window_routes + local
    valid = (local < window_routes) & (index < size)
    expert = tl.load(ids + index, valid, 0).to(tl.int32)
    count = tl.histogram(expert, expert_block, mask=valid)
    e = tl.arange(0, expert_block)
    tl.store(checkpoints + e * windows + group, count, e < experts)


@triton.jit
def _checkpoint_scan(checkpoints, totals, windows: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(0)
    i = tl.arange(0, block)
    count = tl.load(checkpoints + expert * windows + i, i < windows, 0).to(tl.int32)
    tl.store(checkpoints + expert * windows + i, tl.cumsum(count) - count, i < windows)
    tl.store(totals + expert, tl.sum(count))


@triton.jit
def _quotient_directory(checkpoints, ends, directory, windows: tl.constexpr, groups: tl.constexpr,
                        stride: tl.constexpr, rank_bits: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(0)
    first = tl.load(ends + expert - 1, expert > 0, 0)
    end = tl.load(ends + expert)
    group = tl.arange(0, block)
    position = group * stride
    before = tl.load(checkpoints + expert * windows + position, position < windows, 0).to(tl.int32)
    previous = tl.where(position < windows, first + tl.maximum(before - 1, 0), tl.maximum(end - 1, first))
    tl.store(directory + expert * (groups + 1) + group, previous >> rank_bits, group <= groups)


@triton.jit
def _write_rank_forecasts(checkpoints, totals, descriptors, experts: tl.constexpr, windows: tl.constexpr,
                          groups: tl.constexpr, windows_per_group: tl.constexpr,
                          row_bits: tl.constexpr, block: tl.constexpr):
    group = tl.program_id(0)
    expert = tl.arange(0, block)
    count = tl.load(totals + expert, expert < experts, 0)
    global_start = tl.cumsum(count) - count
    window = group * windows_per_group
    before = tl.load(checkpoints + expert * windows + window, expert < experts, 0).to(tl.int32)
    after = tl.load(checkpoints + expert * windows + window + windows_per_group,
                    (expert < experts) & (window + windows_per_group < windows), 0).to(tl.int32)
    after = tl.where(window + windows_per_group < windows, after, count)
    in_group = after - before
    first = tl.where(in_group > 0, global_start + before, 0)
    limit = tl.maximum(in_group - 1, 0)
    entry = first.to(tl.uint32) | (limit.to(tl.uint32) << row_bits)
    tl.store(descriptors + expert * groups + group, entry, expert < experts)


@triton.jit
def _encode_inverse_tiles(ids, checkpoints, totals, ends, packed, cutoffs, cutoff_highs, descriptors, size: tl.constexpr,
                          experts: tl.constexpr, expert_block: tl.constexpr,
                          tile_routes: tl.constexpr, tile_block: tl.constexpr,
                          tiles_per_window: tl.constexpr, windows: tl.constexpr,
                          window_block: tl.constexpr, bits: tl.constexpr, words: tl.constexpr,
                          output_block: tl.constexpr, candidates: tl.constexpr, top_k: tl.constexpr,
                          rank_bits: tl.constexpr, forecast_windows: tl.constexpr, groups: tl.constexpr,
                          group_tokens: tl.constexpr, slot_certificate: tl.constexpr,
                          cutoff_bits: tl.constexpr, cutoff_bins: tl.constexpr, residue_only: tl.constexpr):
    tile = tl.program_id(0)
    window = tile // tiles_per_window
    window_routes: tl.constexpr = tile_routes * tiles_per_window
    earlier = tl.arange(0, window_block)
    prior = earlier < (tile % tiles_per_window) * tile_routes
    prior_expert = tl.load(ids + window * window_routes + earlier, prior, 0).to(tl.int32)
    extra = tl.histogram(prior_expert, expert_block, mask=prior)
    e = tl.arange(0, expert_block)
    counts = tl.load(totals + e, e < experts, 0)
    checkpoint = tl.load(checkpoints + e * windows + window, e < experts, 0).to(tl.int32)
    final = tl.cumsum(counts)
    base = final - counts + checkpoint + extra
    if tile == 0:
        tl.store(ends + e, final, e < experts)

    expert, slot, occurrence = _stable_tile_order(ids, tile * tile_routes, size, experts, tile_routes, tile_block)
    row = tl.gather(base, tl.minimum(expert, experts - 1), 0) + occurrence
    if rank_bits:
        boundary = (expert < experts) & (row > 0) & ((row & ((1 << rank_bits) - 1)) == 0)
        cutoff_index = (row >> rank_bits) - 1
        token = (tile * tile_routes + slot) // top_k
        if cutoff_highs is not None:
            key = expert * cutoff_bins + (token >> rank_bits)
            if cutoffs is None:
                write_bitmap_point(cutoff_highs, key, boundary)
            else:
                write_point(cutoffs, cutoff_highs, cutoff_index, key, boundary, cutoff_bits)
        elif cutoff_bits:
            token_group = (token >> rank_bits).to(tl.uint32)
            if cutoff_bits == 8 or cutoff_bits == 16:
                tl.store(cutoffs + cutoff_index, token_group, boundary)
            else:
                position = cutoff_index * cutoff_bits
                word_offset = position // 32
                shift = position % 32
                tl.atomic_or(cutoffs + word_offset, token_group << (shift & 31), boundary, sem="relaxed")
                tl.atomic_or(cutoffs + word_offset + 1, token_group >> ((32 - shift) & 31),
                             boundary & (shift + cutoff_bits > 32), sem="relaxed")
        else:
            tl.store(cutoffs + cutoff_index, token, boundary)
        code = row & ((1 << rank_bits) - 1)
        if not residue_only:
            code |= expert << rank_bits
        if forecast_windows:
            group = window // forecast_windows
            first_window = group * forecast_windows
            next_window = first_window + forecast_windows
            before = tl.load(checkpoints + expert * windows + first_window,
                             expert < experts, 0).to(tl.int32)
            after = tl.load(checkpoints + expert * windows + next_window,
                            (expert < experts) & (next_window < windows), 0).to(tl.int32)
            total = tl.gather(counts, tl.minimum(expert, experts - 1), 0)
            after = tl.where(next_window < windows, after, total)
            local_rank = row - tl.gather(final - counts, tl.minimum(expert, experts - 1), 0) - before
            estimate = ((token % group_tokens) * (after - before)) // group_tokens
            diff = local_rank - estimate
            radius: tl.constexpr = 1 << (rank_bits - 1)
            uncertified = (expert < experts) & ((diff < -radius) | (diff >= radius))
            if slot_certificate:
                code |= uncertified.to(tl.int32) << (bits - 1)
            else:
                tl.atomic_or(descriptors + expert * groups + group, 0x80000000,
                             uncertified, sem="relaxed")
    else:
        code = row
    slot_key = tl.where(expert < experts, ((slot << bits) | code).to(tl.uint32), 0xffffffff)
    ordered = tl.sort(slot_key, descending=False)

    local_word = tl.arange(0, output_block)
    code_index = local_word[:, None] * 32 // bits + tl.arange(0, candidates)[None, :]
    offset = code_index * bits - local_word[:, None] * 32
    candidates_mask = (offset < 32) & (tile * tile_routes + code_index < size) & (code_index < tile_routes)
    fetched = tl.gather(ordered, tl.minimum(code_index, tile_block - 1).reshape((output_block * candidates,)), 0)
    value = fetched.reshape((output_block, candidates)) & ((1 << bits) - 1)
    shifted = tl.where(offset < 0, value >> ((-offset) & 31), value << (offset & 31))
    result = tl.reduce_or(tl.where(candidates_mask, shifted, 0), 1)
    tile_words: tl.constexpr = tile_routes * bits // 32
    output_word = tile * tile_words + local_word
    tl.store(packed + output_word, result, (local_word < tile_words) & (output_word < words))


def _ef_cutoff_layout(universe, count, interval, low_adjustment, sample_counts):
    low = max(0, (universe // count).bit_length() - 1 + low_adjustment)
    buckets = triton.cdiv(universe, 1 << low)
    high_bits = count + buckets
    count_samples = sample_counts and (count <= 255 or count <= 65535 < high_bits)
    if count_samples and count <= 255:
        dtype = torch.uint8
    elif count_samples or high_bits <= 65535:
        dtype = torch.uint16
    else:
        dtype = torch.int32
    return low, high_bits, triton.cdiv(buckets, interval), dtype, count_samples


def prepare_windowed_inverse(ids, experts, *, tiles_per_window=4, rank_bits=0, directory_stride=0,
                             forecast_stride=0, slot_certificate=False, relative_forecast=False,
                             rounded_cutoffs=False, ef_cutoffs=False, bitmap_cutoffs=0,
                             sparse_bitmap_cutoffs=False, sparse_capacity_words=None,
                             local_bitmap_cutoffs=False, compact_local_directory=False, wide_local_groups=False, paired_local_directory=False,
                             interleaved_local_directory=False, ef_bidirectional=False, ef_low_probes=0,
                             ef_count_samples=False, ef_grouped_samples=False, ef_fused_samples=False,
                             ef_low_adjustment=0, _residue_only=False):
    """Pack stable rows directly, optionally splitting their quotient and remainder.

    Sparse cutoffs size the payload with a host length read unless given a
    fixed capacity. A fixed-capacity route falls back to packed token bins
    on the device when the sparse payload would exceed that capacity.
    Local bitmaps and key lists share a fixed capacity of one byte per cutoff.
    """
    tokens, top_k = ids.shape
    if ef_low_probes not in (0, 4, 8):
        raise ValueError("Elias–Fano packed probe count must be 0, 4, or 8")
    if not isinstance(ef_low_adjustment, int) or ef_low_adjustment not in (-1, 0, 1):
        raise ValueError("Elias–Fano low-width adjustment must be -1, 0, or 1")
    if (ef_bidirectional or ef_low_probes or ef_count_samples or ef_grouped_samples or ef_low_adjustment) and not ef_cutoffs:
        raise ValueError("Scan, sample and low-width options require Elias–Fano cutoffs")
    if ef_fused_samples and not ef_grouped_samples:
        raise ValueError("Fused sample construction requires grouped samples")
    if _residue_only and not (ef_cutoffs or bitmap_cutoffs == 4):
        raise ValueError("The internal residue stream requires Elias–Fano or four-word cutoff bitmaps")
    if interleaved_local_directory and not paired_local_directory:
        raise ValueError("Interleaving requires paired local directories")
    if paired_local_directory and (not compact_local_directory or wide_local_groups):
        raise ValueError("Paired local directories require compact 128-key groups")
    if wide_local_groups and not compact_local_directory:
        raise ValueError("256-key local groups require a compact directory")
    if compact_local_directory and not local_bitmap_cutoffs:
        raise ValueError("A compact local directory requires local cutoff groups")
    if local_bitmap_cutoffs:
        if sparse_bitmap_cutoffs or sparse_capacity_words is not None:
            raise ValueError("Local cutoffs use their own fixed capacity")
        sparse_bitmap_cutoffs = True
    if sparse_capacity_words is not None:
        if not sparse_bitmap_cutoffs or not 1 <= rank_bits <= 8:
            raise ValueError("A fixed capacity requires sparse cutoff bitmaps")
        minimum = triton.cdiv((ids.numel() - 1) >> rank_bits, 2)
        if sparse_capacity_words < minimum:
            raise ValueError("Sparse capacity must hold packed 16-bit fallback cutoffs")
    if sparse_bitmap_cutoffs:
        if bitmap_cutoffs or not 1 <= rank_bits <= 8 or ((ids.numel() - 1) >> rank_bits) > 65535:
            raise ValueError("Sparse cutoff bitmaps require at most 65,535 cutoffs")
        bitmap_cutoffs = 4
    if (not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.int32, torch.int64)
            or not 1 <= top_k <= min(32, experts) or not 1 <= experts <= 1024
            or not 1 <= tokens <= 16384 or tiles_per_window not in (2, 4, 8, 16)
            or rank_bits not in range(9) or directory_stride not in (0, 1, 2, 4)
            or forecast_stride not in (0, 1, 2, 4, 8)
            or (directory_stride or forecast_stride) and not rank_bits
            or directory_stride and forecast_stride
            or slot_certificate and not forecast_stride
            or relative_forecast and (not slot_certificate or forecast_stride != 1)
            or (rounded_cutoffs or ef_cutoffs or bitmap_cutoffs) and not rank_bits
            or bitmap_cutoffs and (bitmap_cutoffs not in (1, 2, 4, 7, 8, 9) or ef_cutoffs or rounded_cutoffs
                                   or directory_stride or forecast_stride)
            or ef_cutoffs and (forecast_stride or directory_stride or rounded_cutoffs or ids.numel() <= (1 << rank_bits))):
        raise ValueError("Unsupported packed inverse checkpoint shape")
    size = ids.numel()
    if rank_bits:
        bits = max(1, (experts - 1).bit_length()) + rank_bits + int(slot_certificate)
    else:
        bits = max(1, (size - 1).bit_length())
    stored_bits = rank_bits if _residue_only else bits
    tile_tokens = 1 << ((256 // top_k).bit_length() - 1)
    tile_routes = tile_tokens * top_k
    if tile_routes * bits % 32 or tile_routes * stored_bits % 32:
        raise ValueError("Packed route tiles must start on word boundaries")
    window_routes = tile_routes * tiles_per_window
    windows = triton.cdiv(size, window_routes)
    words = triton.cdiv(size * stored_bits, 32)
    expert_block = triton.next_power_of_2(experts)
    window_block = triton.next_power_of_2(window_routes)
    checkpoints = torch.empty((experts, windows), dtype=torch.uint16, device=ids.device)
    totals = torch.empty(experts, dtype=torch.int32, device=ids.device)
    ends = torch.empty_like(totals)
    packed = torch.empty(words, dtype=torch.uint32, device=ids.device)
    cutoff_count = (size - 1) >> rank_bits
    compact_local = compact_local_directory and cutoff_count <= 8191
    paired_local = compact_local and paired_local_directory
    interleaved_local = paired_local and interleaved_local_directory
    local_group_words = 8 if compact_local and wide_local_groups else 4
    local_bitmap_bytes = (5 * local_group_words - 1 if compact_local else 16) if local_bitmap_cutoffs else 0
    cutoff_bits = max(1, ((tokens - 1) >> rank_bits).bit_length()) if rounded_cutoffs else 0
    cutoff_highs, cutoff_samples, cutoff_bins = None, None, 0
    cutoff_interval = 32 if isinstance(ef_cutoffs, bool) else ef_cutoffs
    count_samples = False
    grouped_words = 0
    fused_scratch_items = 0
    if bitmap_cutoffs:
        cutoff_interval = bitmap_cutoffs
        if cutoff_count > 65535:
            cutoff_interval = {7: 5, 9: 6}.get(bitmap_cutoffs, bitmap_cutoffs)
        cutoff_bins = triton.cdiv(tokens, 1 << rank_bits)
        high_words = triton.cdiv(experts * cutoff_bins, 32)
        cutoffs = None
        cutoff_highs = torch.zeros(high_words, dtype=torch.uint32, device=ids.device)
    elif ef_cutoffs:
        if cutoff_interval not in (8, 16, 32):
            raise ValueError("Elias–Fano sampling interval must be 8, 16, or 32")
        cutoff_bins = triton.cdiv(tokens, 1 << rank_bits)
        universe = experts * cutoff_bins
        cutoff_bits, high_bits, ef_sample_count, sample_dtype, count_samples = _ef_cutoff_layout(
            universe, cutoff_count, cutoff_interval, ef_low_adjustment, ef_count_samples or ef_grouped_samples,
        )
        cutoffs = torch.zeros(triton.cdiv(cutoff_count * cutoff_bits, 32), dtype=torch.uint32, device=ids.device)
        cutoff_highs = torch.zeros(triton.cdiv(high_bits, 32), dtype=torch.uint32, device=ids.device)
        if ef_grouped_samples and sample_dtype == torch.uint16 and 7 * cutoff_interval * (1 << cutoff_bits) < 4096:
            groups = triton.cdiv(ef_sample_count, 8)
            # Every patched group spans at least 256 distinct cutoffs.
            capacity = groups + triton.cdiv(6 * groups, 4) + min(groups, cutoff_count // 256)
            if 4 * capacity < 2 * ef_sample_count:
                grouped_words = capacity
                count_samples = True
        if ef_fused_samples and grouped_words:
            word_block = triton.next_power_of_2(cutoff_highs.numel())
            scratch_items = triton.next_power_of_2(ef_sample_count + word_block)
            # Larger adjusted splits fall back to the two-stage pack above 64 KiB of count scratch.
            if scratch_items <= 32768:
                fused_scratch_items = scratch_items
        if fused_scratch_items:
            cutoff_samples = torch.empty(grouped_words, dtype=torch.uint32, device=ids.device)
        else:
            cutoff_samples = torch.empty(ef_sample_count, dtype=sample_dtype, device=ids.device)
    elif not rank_bits:
        cutoffs = None
    elif cutoff_bits == 8:
        cutoffs = torch.empty(cutoff_count, dtype=torch.uint8, device=ids.device)
    elif cutoff_bits and cutoff_bits != 16:
        cutoffs = torch.zeros(triton.cdiv(cutoff_count * cutoff_bits, 32), dtype=torch.uint32, device=ids.device)
    else:
        cutoffs = torch.empty(cutoff_count, dtype=torch.uint16, device=ids.device)
    group_stride = directory_stride or forecast_stride
    groups = triton.cdiv(windows, group_stride) if group_stride else 0
    group_tokens = tile_tokens * tiles_per_window * group_stride
    row_bits = max(1, (size - 1).bit_length())
    if relative_forecast:
        directory = checkpoints
    elif forecast_stride:
        if row_bits + (group_tokens - 1).bit_length() > 31:
            raise ValueError("Rank forecast does not fit its 32-bit descriptor")
        directory = torch.empty((experts, groups), dtype=torch.uint32, device=ids.device)
    elif directory_stride:
        directory_dtype = torch.uint16 if ((size - 1) >> rank_bits) < 65536 else torch.int32
        directory = torch.empty((experts, groups + 1), dtype=directory_dtype, device=ids.device)
    else:
        directory = None
    with torch.cuda.device(ids.device):
        _checkpoint_counts[(windows,)](ids, checkpoints, size, experts, window_routes, windows,
                                      expert_block, window_block)
        _checkpoint_scan[(experts,)](checkpoints, totals, windows, triton.next_power_of_2(windows))
        if forecast_stride and not relative_forecast:
            _write_rank_forecasts[(groups,)](checkpoints, totals, directory, experts, windows, groups,
                                             forecast_stride, row_bits, expert_block)
        _encode_inverse_tiles[(triton.cdiv(size, tile_routes),)](
            ids, checkpoints, totals, ends, packed, cutoffs, cutoff_highs, directory, size, experts, expert_block, tile_routes,
            triton.next_power_of_2(tile_routes), tiles_per_window, windows, window_block, stored_bits, words,
            triton.next_power_of_2(tile_routes * stored_bits // 32),
            triton.next_power_of_2(triton.cdiv(32, stored_bits) + 1), top_k, rank_bits,
            forecast_stride, groups, group_tokens, slot_certificate, cutoff_bits, cutoff_bins, _residue_only,
        )
        if bitmap_cutoffs:
            bitmap_groups = triton.cdiv(high_words, local_group_words if local_bitmap_cutoffs else cutoff_interval)
            prefix_dtype = torch.uint16 if cutoff_count <= 65535 else torch.int32
            if sparse_bitmap_cutoffs:
                grid = (triton.cdiv(bitmap_groups, 128),)
                if bitmap_groups <= 2048:
                    prefix = torch.empty(bitmap_groups, dtype=torch.uint32, device=ids.device)
                    sparse_group_counts[(1,)](cutoff_highs, prefix, high_words, bitmap_groups,
                                              triton.next_power_of_2(bitmap_groups), True, local_bitmap_bytes, local_group_words)
                else:
                    counts = torch.empty(bitmap_groups, dtype=torch.int64, device=ids.device)
                    sparse_group_counts[grid](cutoff_highs, counts, high_words, bitmap_groups, 128,
                                              False, local_bitmap_bytes, local_group_words)
                    prefix = counts.cumsum(0)
                directory_dtype = torch.uint32 if compact_local else torch.uint64
                directory_groups = triton.cdiv(bitmap_groups, 2) if paired_local else bitmap_groups
                if interleaved_local:
                    directory_bytes = 6 * (bitmap_groups // 2) + 4 * (bitmap_groups % 2)
                    directory_groups = triton.cdiv(directory_bytes, 4)
                cutoff_samples = torch.empty(directory_groups, dtype=directory_dtype, device=ids.device)
                if local_bitmap_cutoffs:
                    if paired_local and not interleaved_local:
                        directory = torch.empty(bitmap_groups // 2, dtype=torch.uint16, device=ids.device)
                    payload = torch.empty(4 * triton.cdiv(cutoff_count, 4), dtype=torch.uint8, device=ids.device)
                    pack_local_cutoffs[grid](cutoff_highs, prefix, payload, cutoff_samples, directory,
                                             high_words, bitmap_groups, 128, compact_local, local_group_words,
                                             interleaved_local)
                elif sparse_capacity_words is None:
                    payload_words = prefix[-1].item() >> 16
                    payload = torch.empty(payload_words, dtype=torch.uint32, device=ids.device)
                    compact_bitmap_words[grid](cutoff_highs, prefix, payload, cutoff_samples,
                                               high_words, bitmap_groups, 128)
                else:
                    payload = torch.zeros(sparse_capacity_words, dtype=torch.uint32, device=ids.device)
                    compact_bitmap_words[grid](cutoff_highs, prefix, payload, cutoff_samples,
                                               high_words, bitmap_groups, 128, sparse_capacity_words, cutoff_bins)
                cutoff_highs = payload
            elif bitmap_cutoffs in (7, 9):
                cutoff_samples = torch.empty(bitmap_groups, dtype=torch.uint64, device=ids.device)
                absolute = None
                block = triton.next_power_of_2(bitmap_groups)
                if bitmap_groups > 1024:
                    block = 128
                    counts = torch.empty(bitmap_groups, dtype=torch.int32, device=ids.device)
                    bitmap_group_counts[(triton.cdiv(bitmap_groups, block),)](
                        cutoff_highs, counts, high_words, bitmap_groups, cutoff_interval, block, False, triton.next_power_of_2(cutoff_interval),
                    )
                    absolute = counts.cumsum(0, dtype=torch.int32)
                pack_lanes = 8 if cutoff_interval == 9 else triton.next_power_of_2(cutoff_interval)
                pack_bitmap_prefixes[(triton.cdiv(bitmap_groups, block),)](
                    cutoff_highs, absolute, cutoff_samples, high_words, bitmap_groups, cutoff_interval,
                    block, pack_lanes,
                )
            elif bitmap_groups <= 1024:
                cutoff_samples = torch.empty(bitmap_groups, dtype=prefix_dtype, device=ids.device)
                bitmap_group_counts[(1,)](
                    cutoff_highs, cutoff_samples, high_words, bitmap_groups, cutoff_interval,
                    triton.next_power_of_2(bitmap_groups), True,
                )
            else:
                counts = torch.empty(bitmap_groups, dtype=torch.int32, device=ids.device)
                bitmap_group_counts[(triton.cdiv(bitmap_groups, 128),)](
                    cutoff_highs, counts, high_words, bitmap_groups, cutoff_interval, 128, False,
                )
                cutoff_samples = counts.cumsum(0, dtype=torch.int32).to(prefix_dtype)
        elif ef_cutoffs:
            # The tile encoder is their last consumer on the Elias–Fano path.
            del checkpoints, totals
            high_words = cutoff_highs.numel()
            word_block = triton.next_power_of_2(high_words)
            if fused_scratch_items:
                from experiments.compact_moe_route.ef_grouped_samples_gluon import write_grouped_samples

                write_grouped_samples[(1,)](
                    cutoff_highs, cutoff_samples, high_words, ef_sample_count, word_block,
                    triton.next_power_of_2(triton.cdiv(ef_sample_count, 8)),
                    fused_scratch_items, cutoff_interval, num_warps=8,
                )
            else:
                write_zero_samples[(1,)](cutoff_highs, cutoff_samples, high_words, ef_sample_count,
                                        word_block, cutoff_interval, count_samples, num_warps=8)
                if grouped_words:
                    grouped = torch.empty(grouped_words, dtype=torch.uint32, device=ids.device)
                    pack_sample_groups[(1,)](cutoff_samples, grouped, ef_sample_count,
                                             triton.next_power_of_2(triton.cdiv(ef_sample_count, 8)), num_warps=8)
                    cutoff_samples = grouped
        if directory_stride:
            _quotient_directory[(experts,)](
                checkpoints, ends, directory, windows, groups, directory_stride,
                rank_bits, triton.next_power_of_2(groups + 1), num_warps=1,
            )
    # Preserve the zero-sample interval in the low six bits.
    cutoff_interval += (int(count_samples) << 8) + 64 * (ef_low_probes // 4)
    if grouped_words:
        cutoff_interval += 512
        group_tokens = ef_sample_count
    if ef_bidirectional:
        # The negative interval selects the bidirectional EF decoder.
        # EF has no quotient directory, so its group field holds the sample count.
        cutoff_interval = -cutoff_interval
        group_tokens = ef_sample_count
    if local_bitmap_cutoffs:
        if interleaved_local:
            cutoff_interval = -5
        else:
            cutoff_interval = (-4 if wide_local_groups else -3) if compact_local else -2
    elif sparse_bitmap_cutoffs:
        cutoff_interval = 0 if sparse_capacity_words is None else -1
    if rank_bits:
        route = QuotientRoute(None, ends, None if _residue_only else packed, cutoffs, directory,
                              bits, rank_bits, group_tokens,
                              forecast_row_bits=row_bits if forecast_stride else 0,
                              slot_certificate=slot_certificate, relative_forecast=relative_forecast,
                              cutoff_bits=cutoff_bits, cutoff_highs=cutoff_highs, cutoff_samples=cutoff_samples,
                              cutoff_bins=cutoff_bins, cutoff_interval=cutoff_interval)
        return (route, packed) if _residue_only else route
    return PackedInverseRoute(None, ends, packed, bits)


def ef_adjacent_split_options(interval):
    """Pair neighboring low widths with sample intervals for comparison."""
    for stride, adjustment in ((interval, 0), (2 * interval, -1), (interval, 1)):
        yield f"ef{stride}_low{adjustment:+d}", dict(
            ef_cutoffs=stride, ef_low_adjustment=adjustment, ef_bidirectional=True,
            ef_count_samples=True, ef_low_probes=8,
        )


def quotient_preparations(ids, experts, rank_choices, directory_choices, leaf_choices,
                          forecast_choices=(), slot_choices=(), relative_choices=(),
                          rounded_cutoffs=False, ef_cutoffs=False, bitmap_cutoffs=(), local_cutoffs=(),
                          *, ef_bidirectional=False, ef_low_split=False):
    """Name configurations consistently across routing and layer benchmarks."""
    if not rank_choices:
        return
    top_k = ids.shape[1]
    tile_routes = top_k << ((256 // top_k).bit_length() - 1)
    expert_bits = max(1, (experts - 1).bit_length())
    modes = [(stride, 0, False, 0) for stride in directory_choices]
    modes += [(0, stride, False, 0) for stride in forecast_choices]
    modes += [(0, stride, True, 0) for stride in slot_choices]
    modes += [(0, 1, True, window) for window in relative_choices]
    for rank_bits in rank_choices:
        for stride, forecast, slot, relative in modes:
            if tile_routes * (expert_bits + rank_bits + int(slot)) % 32:
                continue
            for leaf in leaf_choices:
                directory_suffix = f"_dir_{stride}" if stride else ""
                forecast_suffix = f"_forecast_{forecast}" if forecast else ""
                slot_suffix = "_slot" if slot else ""
                leaf_suffix = f"_leaf_{leaf}" if leaf else ""
                if relative:
                    name = f"quotient_{rank_bits}_relative_{relative}{leaf_suffix}"
                else:
                    name = f"quotient_{rank_bits}{directory_suffix}{forecast_suffix}{slot_suffix}{leaf_suffix}"

                for rounded in (False, True) if rounded_cutoffs else (False,):
                    def prepare(rank_bits=rank_bits, stride=stride, forecast=forecast, leaf=leaf,
                                slot=slot, relative=relative, rounded=rounded):
                        route = prepare_windowed_inverse(
                            ids, experts, tiles_per_window=relative or 8,
                            rank_bits=rank_bits, directory_stride=stride, forecast_stride=forecast,
                            slot_certificate=slot, relative_forecast=bool(relative), rounded_cutoffs=rounded,
                        )
                        return route._replace(leaf_width=leaf)

                    yield name + ("_rounded" if rounded else ""), prepare
        if ef_cutoffs and ids.numel() > (1 << rank_bits) and tile_routes * (expert_bits + rank_bits) % 32 == 0:
            suffix = "" if ef_cutoffs in (True, 32) else f"_{ef_cutoffs}"
            for bidirectional in (False, True) if ef_bidirectional else (False,):
                def prepare_ef(rank_bits=rank_bits, bidirectional=bidirectional):
                    return prepare_windowed_inverse(ids, experts, tiles_per_window=8, rank_bits=rank_bits,
                                                    ef_cutoffs=ef_cutoffs, ef_bidirectional=bidirectional)

                suffix_mode = "_bidirectional" if bidirectional else ""
                yield f"quotient_{rank_bits}_ef{suffix}{suffix_mode}", prepare_ef
            if ef_low_split:
                for name, options in ef_adjacent_split_options(ef_cutoffs):
                    def prepare_split(rank_bits=rank_bits, options=options):
                        return prepare_windowed_inverse(ids, experts, tiles_per_window=8, rank_bits=rank_bits, **options)

                    yield f"quotient_{rank_bits}_{name}", prepare_split

        for interval in bitmap_cutoffs:
            if tile_routes * (expert_bits + rank_bits) % 32:
                continue

            def prepare_bitmap(rank_bits=rank_bits, interval=interval):
                return prepare_windowed_inverse(ids, experts, tiles_per_window=8,
                                                rank_bits=rank_bits, bitmap_cutoffs=interval)

            yield f"quotient_{rank_bits}_bitmap_{interval}", prepare_bitmap

        if tile_routes * (expert_bits + rank_bits) % 32 == 0 and ((ids.numel() - 1) >> rank_bits) <= 8191:
            for group_keys in local_cutoffs:
                def prepare_local(rank_bits=rank_bits, group_keys=group_keys):
                    return prepare_windowed_inverse(
                        ids, experts, tiles_per_window=8, rank_bits=rank_bits,
                        local_bitmap_cutoffs=True, compact_local_directory=True,
                        wide_local_groups=group_keys == 256,
                    )

                yield f"quotient_{rank_bits}_local_{group_keys}", prepare_local
