"""Build locally recoded assignments on CUDA with exact eager allocation."""

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.packed_inverse import _unpack_row
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse


@triton.jit
def _width(last):
    return 32 - tl.inline_asm_elementwise(
        "clz.b32 $0, $1;", "=r,r", (last,), dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _plan_windows(ids, plans, labels, inverse, size: tl.constexpr, window: tl.constexpr,
                  expert_bits: tl.constexpr, rank_bits: tl.constexpr):
    group = tl.program_id(0)
    alphabet: tl.constexpr = 1 << expert_bits
    local = tl.arange(0, window)
    index = group * window + local
    valid = index < size
    expert = tl.load(ids + index, valid, 0).to(tl.int32)
    count = tl.minimum(size - group * window, window)
    histogram = tl.histogram(expert, alphabet, mask=valid)
    symbol = tl.arange(0, alphabet)
    # Sorting by decreasing count and then increasing ID matches the CPU planner.
    records = tl.sort((window - histogram) * alphabet + symbol, descending=False)
    sorted_expert = records % alphabet
    populations = window - records // alphabet
    active = tl.sum(populations > 0, 0)
    prefix = tl.cumsum(populations)
    tl.store(labels + group * alphabet + symbol, sorted_expert, symbol < active)
    tl.store(inverse + group * alphabet + sorted_expert, symbol, symbol < active)

    full_width = _width(active - 1)
    dictionary = tl.cdiv(active, 4)
    raw = tl.cdiv(count * (expert_bits + rank_bits), 32)
    single = tl.cdiv(count * (full_width + rank_bits), 32)
    use_single = single + dictionary < raw

    hot_bits = tl.arange(0, 8)
    hot_symbols = 1 << hot_bits
    hot_count = tl.gather(prefix, tl.minimum(hot_symbols - 1, alphabet - 1), 0)
    cold_width = _width(tl.maximum(active - hot_symbols - 1, 0))
    split_words = tl.cdiv(hot_count * (hot_bits + rank_bits), 32) + tl.cdiv(
        (count - hot_count) * (cold_width + rank_bits), 32,
    )
    split_data = dictionary + window // 32 + window // 128
    split_cost = tl.where(hot_symbols < active, split_words + split_data, 0x7fffffff)
    best_split = tl.min(split_cost, 0)
    chosen = tl.min(tl.where(split_cost == best_split, hot_bits, 8), 0)
    use_split = best_split < tl.minimum(raw, single + dictionary)
    mode = tl.where(use_split, 2, use_single.to(tl.int32))
    short_width = tl.where(use_split, chosen, tl.where(use_single, full_width, expert_bits))
    long_width = tl.sum(tl.where(hot_bits == chosen, cold_width, 0), 0)
    long_width = tl.where(use_split, long_width, 0)
    first_count = tl.sum(tl.where(hot_bits == chosen, hot_count, 0), 0)
    first_count = tl.where(use_split, first_count, count)
    payload_words = tl.where(use_split, best_split - split_data, tl.where(use_single, single, raw))
    data_words = tl.where(use_split, split_data, tl.where(use_single, dictionary, 0))
    meta = short_width | (long_width << 4) | (first_count << 8) | (mode << 24)
    plan = plans + 4 * group
    tl.store(plan, payload_words)
    tl.store(plan + 1, data_words)
    tl.store(plan + 2, meta)
    tl.store(plan + 3, active)


@triton.jit
def _allocate_windows(plans, positions, totals, groups: tl.constexpr, block: tl.constexpr):
    group = tl.arange(0, block)
    payload = tl.load(plans + 4 * group, group < groups, 0)
    directory = tl.load(plans + 4 * group + 1, group < groups, 0)
    tl.store(positions + 2 * group, tl.cumsum(payload) - payload, group < groups)
    tl.store(positions + 2 * group + 1, 4 * groups + tl.cumsum(directory) - directory, group < groups)
    tl.store(totals, tl.sum(payload, 0))
    tl.store(totals + 1, 4 * groups + tl.sum(directory, 0))


@triton.jit
def _encode_windows(source, ids, words, directory, plans, positions, labels, inverse, totals,
                    size: tl.constexpr, window: tl.constexpr, expert_bits: tl.constexpr, rank_bits: tl.constexpr,
                    bounded: tl.constexpr):
    group = tl.program_id(0)
    alphabet: tl.constexpr = 1 << expert_bits
    local = tl.arange(0, window)
    index = group * window + local
    valid = index < size
    if bounded:
        payload_words = tl.load(totals)
        directory_words = tl.load(totals + 1)
        compressed = payload_words + directory_words < tl.cdiv(size * (expert_bits + rank_bits), 32)
        directory_start = tl.where(compressed, 1 + payload_words, 0)
        tl.store(words, directory_start, group == 0)
        directory = words + directory_start
        words += 1
    else:
        compressed = True

    if compressed:
        payload = tl.load(positions + 2 * group)
        dictionary = tl.load(positions + 2 * group + 1)
        meta = tl.load(plans + 4 * group + 2)
        active = tl.load(plans + 4 * group + 3)
        short_width = meta & 15
        long_width = (meta >> 4) & 15
        short_count = (meta >> 8) & 65535
        mode = (meta >> 24) & 3
        bitmap = dictionary + tl.cdiv(active, 4)
        header = directory + 4 * group
        tl.store(header, payload)
        tl.store(header + 1, tl.where(mode == 2, bitmap, 0))
        tl.store(header + 2, tl.where(mode != 0, 4 * dictionary, 0))
        tl.store(header + 3, meta)
    else:
        payload = group * (window * (expert_bits + rank_bits) // 32)
        short_width = expert_bits
        mode = 0
        dictionary = 0
        bitmap = 0
        active = 0
        short_count = 0
        long_width = 0

    if ids is not None:
        expert = tl.load(ids + index, valid, 0).to(tl.int32)
        remainder = _unpack_row(source, index, valid, rank_bits)
    else:
        source_code = _unpack_row(source, index, valid, expert_bits + rank_bits)
        expert = source_code >> rank_bits
        remainder = source_code & ((1 << rank_bits) - 1)
    label = expert
    if mode != 0:
        label = tl.load(inverse + alphabet * group + expert, valid, 0).to(tl.int32)
        symbol = tl.arange(0, alphabet)
        sorted_expert = tl.load(labels + alphabet * group + symbol, symbol < active, 0)
        dictionary_bytes = directory.to(tl.pointer_type(tl.uint8))
        tl.store(dictionary_bytes + 4 * dictionary + symbol, sorted_expert, symbol < active)
    if mode == 2:
        hot_symbols = 1 << short_width
        cold = valid & (label >= hot_symbols)
        before = tl.cumsum(cold.to(tl.int32)) - cold.to(tl.int32)
        ordinal = tl.where(cold, before, local - before)
        width = rank_bits + tl.where(cold, long_width, short_width)
        start = payload + tl.where(cold, tl.cdiv(short_count * (short_width + rank_bits), 32), 0)
        label -= tl.where(cold, hot_symbols, 0)
        lane = tl.arange(0, 64)
        group_word = tl.arange(0, window // 64)
        by_word = tl.reshape(cold, (window // 64, 64))
        mask = tl.reduce_or(by_word.to(tl.uint64) << lane[None, :], 1)
        tl.store(directory + bitmap + 2 * group_word, mask.to(tl.uint32))
        tl.store(directory + bitmap + 2 * group_word + 1, (mask >> 32).to(tl.uint32))
        counts = tl.sum(by_word.to(tl.int32), 1)
        prefix = tl.cumsum(counts) - counts
        directory_halves = directory.to(tl.pointer_type(tl.uint16))
        tl.store(directory_halves + 2 * (bitmap + window // 32) + group_word, prefix)
    else:
        ordinal = local
        width = tl.broadcast_to(rank_bits + short_width, (window,))
        start = tl.broadcast_to(payload, (window,))
    combined = ((label << rank_bits) | remainder).to(tl.uint32)
    position = ordinal * width
    word = start + position // 32
    shift = position % 32
    tl.atomic_or(words + word, combined << shift, valid, sem="relaxed")
    tl.atomic_or(words + word + 1, combined >> ((32 - shift) & 31),
                 valid & (shift + width > 32), sem="relaxed")


def prepare_alphabet_cutoffs(ids, experts, *, rank_bits, window, separate_residues=False, bounded=False):
    """Use exact eager allocation or a graph-safe buffer sized for plain codes."""
    if not 2 <= experts <= 256 or window not in (2048, 16384):
        raise ValueError("Local expert alphabets require 2–256 experts and windows of 2,048 or 16,384 slots")
    if (not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.int32, torch.int64)
            or ids.ndim != 2 or not 1 <= ids.shape[0] <= 16384 or not 1 <= ids.shape[1] <= min(32, experts)
            or rank_bits not in range(1, 9) or ids.numel() <= (1 << rank_bits)):
        raise ValueError("Unsupported local expert alphabet route shape")
    top_k = ids.shape[1]
    tile_routes = top_k << ((256 // top_k).bit_length() - 1)
    separate_residues = separate_residues and tile_routes * rank_bits % 32 == 0
    opts = dict(tiles_per_window=8, rank_bits=rank_bits, ef_cutoffs=16, ef_bidirectional=True,
                ef_count_samples=True, ef_low_probes=8)
    if not separate_residues:
        base = prepare_windowed_inverse(ids, experts, **opts)
    size = ids.numel()
    expert_bits = (experts - 1).bit_length()
    plain_words = triton.cdiv(size * (expert_bits + rank_bits), 32)
    groups = triton.cdiv(size, window)
    alphabet = 1 << expert_bits
    plans = torch.empty((groups, 4), device=ids.device, dtype=torch.int32)
    positions = torch.empty((groups, 2), device=ids.device, dtype=torch.int32)
    labels = torch.empty((2, groups, alphabet), device=ids.device, dtype=torch.uint8)
    totals = torch.empty((2,), device=ids.device, dtype=torch.int32)
    warps = 4 if window == 2048 else 8
    with torch.cuda.device(ids.device):
        _plan_windows[(groups,)](ids, plans, labels[0], labels[1], size, window,
                                 expert_bits, rank_bits, num_warps=warps)
        _allocate_windows[(1,)](plans, positions, totals, groups, triton.next_power_of_2(groups))
        if not bounded:
            packed_words, directory_words = totals.tolist()
            if packed_words + directory_words >= plain_words:
                if separate_residues:
                    del plans, positions, labels, totals
                    return prepare_windowed_inverse(ids, experts, **opts)
                return base
        if separate_residues:
            base, source = prepare_windowed_inverse(ids, experts, **opts, _residue_only=True)
        else:
            source = base.words
        if bounded:
            words = torch.zeros(plain_words + 1, device=ids.device, dtype=torch.uint32)
            directory = None
        else:
            words = torch.zeros(packed_words, device=ids.device, dtype=torch.uint32)
            directory = torch.empty(directory_words, device=ids.device, dtype=torch.uint32)
        _encode_windows[(groups,)](source, ids if separate_residues else None, words, directory,
                                   plans, positions, labels[0], labels[1], totals,
                                   size, window, expert_bits, rank_bits, bounded, num_warps=warps)
    # Keep the Elias–Fano flags below the alphabet marker and window exponent.
    variant = abs(base.cutoff_interval) | 1024 | ((window.bit_length() - 1) << 11) | (int(bounded) << 16)
    return base._replace(words=words, directory=directory, cutoff_interval=-variant)
