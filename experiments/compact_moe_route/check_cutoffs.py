"""Check cutoff decoding and resident bytes, optionally against CUDA routing maps."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def cutoff_inputs(ids, experts, rank_bits):
    tokens, top_k = ids.shape
    expert = ids.ravel()
    token = np.arange(expert.size) // top_k
    permutation = np.argsort(expert, kind="stable")
    row = np.argsort(permutation)
    stride = 1 << rank_bits
    bins = (tokens + stride - 1) // stride
    cutoffs = permutation[stride::stride]
    keys = expert[cutoffs] * bins + token[cutoffs] // stride
    residue = row % stride
    query = expert * bins + (token - residue) // stride
    return keys, query, experts * bins, residue, row, permutation


def check(ids, experts, rank_bits):
    top_k = ids.shape[1]
    ordered = np.sort(ids, axis=1)
    assert np.all(ordered[:, 1:] > ordered[:, :-1])
    assert ordered.min() >= 0 and ordered.max() < experts
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, rank_bits)
    stride = 1 << rank_bits
    bins = universe // experts
    token = np.arange(ids.size) // top_k
    assert np.all(keys[1:] > keys[:-1])
    assert np.array_equal(np.searchsorted(keys, query, side="right") * stride + residue, row)

    # Elias–Fano sets one bit at (upper key + ordinal). Selecting consecutive
    # zeros gives the slice of stored lows that share the query's upper key.
    count = len(keys)
    low_bits = (universe // count).bit_length() - 1
    bucket_count = (universe + (1 << low_bits) - 1) >> low_bits
    highs = np.zeros(bucket_count + count, dtype=bool)
    highs[(keys >> low_bits) + np.arange(count)] = True
    zeros = np.flatnonzero(~highs)
    lows = keys % (1 << low_bits)
    bucket = np.maximum(query, 0) >> low_bits
    start = np.r_[0, zeros[:-1] + 1 - np.arange(1, bucket_count)][bucket]
    end = zeros[bucket] - bucket
    lower = np.maximum(query, 0) % (1 << low_bits)
    while np.any(start < end):
        active = start < end
        mid = (start[active] + end[active]) // 2
        right = lows[mid] <= lower[active]
        start[active] = np.where(right, mid + 1, start[active])
        end[active] = np.where(right, end[active], mid)
    decoded = np.where(query >= 0, start, 0) * stride + residue
    assert np.array_equal(decoded, row)
    assert np.array_equal(token[np.argsort(decoded)], token[permutation])

    def packed(bits):
        return 4 * ((bits + 31) // 32)

    common = packed(ids.size * (max(1, (experts - 1).bit_length()) + rank_bits)) + 4 * experts
    rounded_bits = max(1, (bins - 1).bit_length())
    rounded = count * (rounded_bits // 8) if rounded_bits in (8, 16) else packed(count * rounded_bits)
    sample_bytes = (2 if highs.size <= 65535 else 4) * ((bucket_count + 31) // 32)
    ef = packed(count * low_bits) + packed(highs.size) + sample_bytes
    return common + 2 * count, common + rounded, common + ef


def qwen_cases(path):
    topics = defaultdict(list)
    layers = (0, 19, 39)
    with path.open() as trace:
        for line in trace:
            sample = json.loads(line)
            topics[sample["topic"]].append([sample["layers"][layer] for layer in layers])
    topics = {topic: np.asarray(rows) for topic, rows in sorted(topics.items())}
    for topic, rows in topics.items():
        for length in (2048, 4096):
            for i, layer in enumerate(layers):
                yield "qwen", topic, 64, layer, rows[64:64 + length, i], 256
    for offset in (64, 256):
        rows = np.concatenate([rows[offset:offset + 4096] for rows in topics.values()])
        for i, layer in enumerate(layers):
            yield "qwen", "combined", offset, layer, rows[:, i], 256


def granite_cases(model_path, corpus, device):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().to(device)
    layers = model.model.layers
    captured = {}

    def record(layer):
        def hook(_module, args):
            captured[layer] = args[1].detach().cpu().numpy()
        return hook

    hooks = [layers[i].block_sparse_moe.experts.register_forward_pre_hook(record(i))
             for i in (0, len(layers) // 2, len(layers) - 1)]
    text = "\n\n".join(pq.read_table(corpus, columns=["text"])["text"].to_pylist())
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=6144).input_ids.to(device)
    cases = []
    with torch.inference_mode():
        for split, offset in (("development", 0), ("validation", 3072)):
            window = tokens[:, offset:offset + 2048]
            assert window.shape[1] == 2048
            model(window, use_cache=False, logits_to_keep=1)
            cases.extend((f"granite_{device}", split, offset, layer, ids, model.config.num_local_experts)
                         for layer, ids in captured.items())
            captured.clear()
    for hook in hooks:
        hook.remove()
    return cases


def check_cuda(ids, experts, sizes_by_bits, *, intervals=(32,), bitmap=False):
    import torch

    from experiments.compact_moe_route.bench import bytes_used
    from experiments.compact_moe_route.bench_routing_storage import maps
    from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse

    gpu_ids = torch.as_tensor(ids.copy(), dtype=torch.int32, device="cuda")
    with torch.inference_mode():
        order = torch.argsort(gpu_ids.flatten(), stable=True)
        tokens = (order // gpu_ids.shape[1]).to(torch.int32)
        inverse = torch.argsort(order).to(torch.int32)
        ends = torch.bincount(gpu_ids.flatten(), minlength=experts).cumsum(0).to(torch.int32)
        for bits, sizes in sizes_by_bits.items():
            variants = [(sizes[0], {}), (sizes[1], {"rounded_cutoffs": True})]
            stats = bucket_stats(ids, experts, bits)
            directory_bytes = dict(zip((32, 16, 8), stats[5::3], strict=True))
            variants.extend((sizes[2] + directory_bytes[interval] - directory_bytes[32],
                             {"ef_cutoffs": interval}) for interval in intervals)
            if bitmap:
                common = sizes[0] - 2 * ((ids.size - 1) >> bits)
                variants.extend((common + metadata, {"bitmap_cutoffs": interval})
                                for interval, metadata in zip((1, 2, 4, 8), bitmap_stats(ids, experts, bits)[::2],
                                                              strict=True))
                bins = (ids.shape[0] + (1 << bits) - 1) >> bits
                words = (experts * bins + 31) // 32
                packed_intervals = ((7, 7), (9, 9)) if ((ids.size - 1) >> bits) <= 65535 else ((7, 5), (9, 6))
                for option, packed_interval in packed_intervals:
                    packed_groups = (words + packed_interval - 1) // packed_interval
                    variants.append((common + 4 * words + 8 * packed_groups, {"bitmap_cutoffs": option}))
            for expected, options in variants:
                route = prepare_windowed_inverse(gpu_ids, experts, rank_bits=bits, **options)
                select, rank = maps(gpu_ids, route)
                torch.testing.assert_close(route.offsets, ends, rtol=0, atol=0)
                torch.testing.assert_close(select(), tokens, rtol=0, atol=0)
                torch.testing.assert_close(rank(), inverse, rtol=0, atol=0)
                assert bytes_used(route) == expected, (bits, options, bytes_used(route), expected)


def bucket_stats(ids, experts, rank_bits):
    """Count lookup work on actual queries, including the zero sample index."""
    keys, query, universe, _, _, _ = cutoff_inputs(ids, experts, rank_bits)
    low_bits = (universe // len(keys)).bit_length() - 1
    bucket_count = (universe + (1 << low_bits) - 1) >> low_bits
    occupancy = np.bincount(keys >> low_bits, minlength=bucket_count)
    delimiter = np.cumsum(occupancy) + np.arange(bucket_count)
    bucket = query[query >= 0] >> low_bits
    capacity = occupancy[bucket]
    stats = [float(np.mean(capacity <= 2)), float(np.mean(capacity <= 4)), int(capacity.max())]
    for interval in (32, 16, 8):
        base = np.r_[0, delimiter[interval - 1::interval] + 1][bucket // interval]
        word_reads = delimiter[bucket] // 32 - base // 32 + 1
        sample_bytes = (2 if len(keys) + bucket_count <= 65535 else 4)
        stats.extend((float(word_reads.mean()), int(word_reads.max()),
                      sample_bytes * ((bucket_count + interval - 1) // interval)))
    return tuple(stats)


def bidirectional_sample_stats(ids, experts, rank_bits):
    """Compare both zero-sample scan directions without changing the directory."""
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, rank_bits)
    low_bits = (universe // len(keys)).bit_length() - 1
    bucket_count = (universe + (1 << low_bits) - 1) >> low_bits
    highs = np.zeros(len(keys) + bucket_count, dtype=bool)
    highs[(keys >> low_bits) + np.arange(len(keys))] = True
    zeros = np.flatnonzero(~highs)
    active = query >= 0
    safe_query = np.maximum(query, 0)
    bucket = safe_query >> low_bits
    target = safe_query & ((1 << low_bits) - 1)
    lows = keys & ((1 << low_bits) - 1)
    stats = []
    for interval in (32, 16, 8):
        samples = np.r_[0, zeros[interval - 1::interval] + 1]
        sample = bucket // interval
        next_sample = sample + 1
        # The directory used by CUDA omits a sample at the end of the universe.
        sample_count = (bucket_count + interval - 1) // interval
        use_right = active & (next_sample < sample_count) & (bucket % interval >= interval // 2)
        forward_word = samples[sample] // 32
        forward_reads = zeros[bucket] // 32 - forward_word + 1
        reverse_index = next_sample[use_right] * interval
        # Count zeros from the right sample inclusively. The preceding
        # delimiter is one farther from the sample than the final delimiter.
        end_distance = reverse_index - bucket[use_right]
        reverse_zeros = zeros[::-1]
        reverse_origin = bucket_count - reverse_index
        right_end = reverse_zeros[reverse_origin + end_distance - 1]
        right_previous = reverse_zeros[reverse_origin + end_distance]
        assert np.array_equal(right_end, zeros[bucket[use_right]])
        end = zeros[bucket] - bucket
        start = np.r_[-1, zeros][bucket] - bucket + 1
        start[use_right] = right_previous - bucket[use_right] + 1
        end[use_right] = right_end - bucket[use_right]
        source_words = samples[next_sample[use_right]] - 1
        paired_reads = forward_reads.copy()
        paired_reads[use_right] = source_words // 32 - right_previous // 32 + 1
        while np.any(start < end):
            opened = start < end
            mid = (start[opened] + end[opened]) // 2
            right = lows[mid] <= target[opened]
            start[opened] = np.where(right, mid + 1, start[opened])
            end[opened] = np.where(right, end[opened], mid)
        decoded = (np.where(active, start, 0) << rank_bits) + residue
        assert np.array_equal(decoded, row)
        assert np.array_equal(np.argsort(decoded), permutation)
        stats.extend((float(forward_reads[active].mean()), int(forward_reads[active].max()),
                      float(paired_reads[active].mean()), int(paired_reads[active].max()),
                      float(use_right[active].mean())))
    return tuple(stats)


def bitmap_stats(ids, experts, rank_bits):
    """Verify a packed cutoff bitmap with a sampled prefix popcount."""
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, rank_bits)
    words = np.zeros((universe + 31) // 32, dtype=np.uint32)
    np.bitwise_or.at(words, keys // 32, np.uint32(1) << (keys % 32).astype(np.uint32))

    def popcount(values):
        return np.unpackbits(values.view(np.uint8).reshape(-1, 4), axis=1).sum(axis=1, dtype=np.int64)

    prefix = np.r_[0, np.cumsum(popcount(words), dtype=np.int64)]
    assert prefix[-1] == len(keys)
    tokens = np.arange(ids.size) // ids.shape[1]
    word, bit = np.divmod(np.maximum(query, 0), 32)
    mask = ((np.uint64(1) << (bit + 1).astype(np.uint64)) - 1).astype(np.uint32)
    stats = []
    for interval in (1, 2, 4, 8):
        directory = prefix[:-1:interval].astype(np.uint16 if len(keys) <= 65535 else np.uint32)
        start = (word // interval) * interval
        rank = directory[word // interval].astype(np.int64) + popcount(words[word] & mask)
        for offset in range(interval - 1):
            previous = start + offset
            needed = previous < word
            rank[needed] += popcount(words[previous[needed]])
        decoded = (np.where(query >= 0, rank, 0) << rank_bits) + residue
        assert np.array_equal(decoded, row)
        assert np.array_equal(tokens[np.argsort(decoded)], tokens[permutation])
        stats.extend((words.nbytes + directory.nbytes, float((word - start + 1)[query >= 0].mean())))
    return tuple(stats)


def sparse_bitmap_stats(ids, experts, rank_bits):
    """Verify rank with only nonzero bitmap words stored."""
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, rank_bits)
    words = np.zeros((universe + 31) // 32, dtype=np.uint32)
    np.bitwise_or.at(words, keys // 32, np.uint32(1) << (keys % 32).astype(np.uint32))
    nonempty = words != 0
    payload = words[nonempty]

    def popcount(values):
        return np.unpackbits(values.view(np.uint8).reshape(-1, 4), axis=1).sum(axis=1, dtype=np.int64)

    bit_prefix = np.r_[0, np.cumsum(popcount(words))]
    word_prefix = np.r_[0, np.cumsum(nonempty)]
    active = query >= 0
    query_word, query_bit = np.divmod(np.maximum(query, 0), 32)
    query_mask = ((np.uint64(1) << (query_bit + 1).astype(np.uint64)) - 1).astype(np.uint32)
    prefix_dtype = np.uint16 if max(len(keys), len(payload)) <= 65535 else np.uint32

    stats = [len(words), len(payload)]
    for interval in (8, 16, 32):
        group_mask = np.zeros((len(words) + interval - 1) // interval, dtype=np.uint32)
        occupied = np.flatnonzero(nonempty)
        np.bitwise_or.at(group_mask, occupied // interval,
                         np.uint32(1) << (occupied % interval).astype(np.uint32))
        bits_before = bit_prefix[:-1:interval].astype(prefix_dtype)
        words_before = word_prefix[:-1:interval].astype(prefix_dtype)
        group, lane = np.divmod(query_word, interval)
        descriptor = group_mask[group]
        preceding = (np.uint32(1) << lane.astype(np.uint32)) - 1
        read_count = popcount(descriptor & preceding)
        has_query_word = ((descriptor >> lane.astype(np.uint32)) & 1).astype(bool)
        rank = bits_before[group].astype(np.int64)
        offset = words_before[group].astype(np.int64)
        for i in range(interval - 1):
            needed = active & (i < read_count)
            rank[needed] += popcount(payload[offset[needed] + i])
        needed = active & has_query_word
        rank[needed] += popcount(payload[offset[needed] + read_count[needed]] & query_mask[needed])
        decoded = (np.where(active, rank, 0) << rank_bits) + residue
        assert np.array_equal(decoded, row)
        assert np.array_equal(np.argsort(decoded), permutation)
        directory_bytes = group_mask.nbytes + bits_before.nbytes + words_before.nbytes
        stats.extend((payload.nbytes + directory_bytes,
                      float((read_count + has_query_word)[active].mean())))
    if prefix_dtype == np.uint16:
        # Two 16-bit offsets, four occupancy bits, and three 8-bit
        # relative prefixes fit in one 64-bit entry.
        interval = 4
        entries = bit_prefix[:-1:interval].astype(np.uint64)
        entries |= word_prefix[:-1:interval].astype(np.uint64) << np.uint64(16)
        for i in range(interval):
            occupied = nonempty[i::interval].astype(np.uint64)
            entries[:len(occupied)] |= occupied << np.uint64(32 + i)
            if i:
                rank_before_word = bit_prefix[i:len(words):interval]
                group_starts = bit_prefix[:-1:interval][:len(rank_before_word)]
                local_prefix = (rank_before_word - group_starts).astype(np.uint64)
                entries[:len(local_prefix)] |= local_prefix << np.uint64(36 + 8 * (i - 1))
        group, lane = np.divmod(query_word, interval)
        entry = entries[group]
        descriptor = ((entry >> np.uint64(32)) & 15).astype(np.uint32)
        lane_u = lane.astype(np.uint32)
        read_count = popcount(descriptor & ((np.uint32(1) << lane_u) - 1))
        offset = ((entry >> np.uint64(16)) & 65535).astype(np.int64)
        shift = (36 + 8 * np.maximum(lane - 1, 0)).astype(np.uint64)
        local = np.where(lane > 0, (entry >> shift) & 255, 0).astype(np.int64)
        rank = (entry & 65535).astype(np.int64) + local
        needed = active & (((descriptor >> lane_u) & 1) != 0)
        rank[needed] += popcount(payload[(offset + read_count)[needed]] & query_mask[needed])
        decoded = (np.where(active, rank, 0) << rank_bits) + residue
        assert np.array_equal(decoded, row)
        assert np.array_equal(np.argsort(decoded), permutation)
        stats.extend((payload.nbytes + entries.nbytes, float(needed[active].mean())))
    else:
        stats.extend(("", ""))
    return tuple(stats)


def partitioned_stats(ids, experts, rank_bits):
    """Model an expert-local choice of fixed-width keys, Elias–Fano, or bitmap."""
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, rank_bits)
    bins = universe // experts
    expert = ids.ravel()
    ends = np.bincount(expert, minlength=experts).cumsum()
    directory = np.r_[0, np.maximum(ends - 1, 0) >> rank_bits]
    assert np.array_equal(directory, np.searchsorted(keys, np.arange(experts + 1) * bins))
    local_query = query - expert * bins
    decoded = np.empty_like(row)
    modes = {"empty": 0, "fixed": 0, "ef": 0, "bitmap": 0}
    payload = 0

    def packed(bits):
        return ((bits + 31) // 32) * 4

    for e, (start, end) in enumerate(zip(directory[:-1], directory[1:], strict=True)):
        local = keys[start:end] - e * bins
        count = len(local)
        mask = expert == e
        target = local_query[mask]
        if count == 0:
            modes["empty"] += 1
            decoded[mask] = start
            continue
        low_bits = (bins // count).bit_length() - 1
        buckets = (bins + (1 << low_bits) - 1) >> low_bits
        high_size = count + buckets
        sample_width = 2 if high_size <= 65535 else 4
        bitmap_words = (bins + 31) // 32
        fixed_bits = max(1, (bins - 1).bit_length())
        sizes = {
            "fixed": packed(count * fixed_bits),
            "ef": packed(count * low_bits) + packed(high_size) + packed(
                sample_width * 8 * ((buckets + 31) // 32)),
            "bitmap": 4 * bitmap_words + packed((2 if count <= 65535 else 4) * 8
                                               * ((bitmap_words + 3) // 4)),
        }
        mode = min(sizes, key=sizes.get)
        modes[mode] += 1
        payload += sizes[mode]
        if mode == "ef":
            highs = np.zeros(high_size, dtype=bool)
            highs[(local >> low_bits) + np.arange(count)] = True
            upper = np.flatnonzero(highs) - np.arange(count)
            local = (upper << low_bits) | (local & ((1 << low_bits) - 1))
        if mode == "bitmap":
            positions = np.zeros(bins, dtype=bool)
            positions[local] = True
            prefix = np.cumsum(positions)
            rank = np.where(target >= 0, prefix[np.maximum(target, 0)], 0)
        else:
            rank = np.searchsorted(local, target, side="right")
        decoded[mask] = start + rank

    decoded = (decoded << rank_bits) + residue
    assert np.array_equal(decoded, row)
    assert np.array_equal(np.argsort(decoded), permutation)
    # A tagged byte offset locates each word-aligned payload. Expert ends
    # already present in the common representation imply the local count.
    tag_bytes = 2 if payload // 4 < (1 << 14) else 4
    return (payload + tag_bytes * experts, *modes.values())


def encode_cutoff_frame(local, expert, bins, block, *, minimum_step=1, slope=None):
    """Pack one frame format, returning the actual payload and metadata."""
    width = max(1, (bins - 1).bit_length())
    expert_counts = np.bincount(expert)
    base_bits = 14 if slope else 13
    base_mask = (1 << base_bits) - 1
    mode_shift = base_bits
    offset_shift = base_bits + 4
    offset_limit = 1 << (32 - offset_shift)
    offsets, modes, bases, spans = [], [], [], []
    payload = bytearray()
    compressed = 0
    for start in range(0, len(local), block):
        stop = min(start + block, len(local))
        values = local[start:stop]
        length = len(values)
        raw_words = (length * width + 31) // 32
        base, mode, nwords, span = 0, 15, raw_words, 0
        if expert[start] == expert[stop - 1]:
            if slope == "expert":
                step = np.arange(length) * bins // expert_counts[expert[start]]
            elif slope == "endpoints":
                span = int(values[-1] - values[0])
                step = np.arange(length) * span // max(1, length - 1)
            else:
                step = minimum_step * np.arange(length)
            shifted = values - step
            reference = int(shifted.min())
            residual = shifted - reference
            residual_bits = int(residual.max()).bit_length()
            residual_words = (length * residual_bits + 31) // 32
            if residual_words < raw_words:
                base, mode, nwords = reference, residual_bits, residual_words
                values = residual
                compressed += 1
        offsets.append(len(payload) // 4)
        modes.append(mode)
        bases.append(base & base_mask)
        spans.append(span)
        bits = width if mode == 15 else mode
        packed = 0
        for i, value in enumerate(values):
            packed |= int(value) << (i * bits)
        payload.extend(packed.to_bytes(nwords * 4, "little"))

    # Linear predictors may need a signed base. The remaining fields
    # hold a four-bit width (15 for raw keys) and an aligned word offset.
    header_dtype = np.uint32 if len(payload) // 4 < offset_limit else np.uint64
    header = ((np.array(offsets, dtype=np.uint64) << offset_shift)
              | (np.array(modes, dtype=np.uint64) << mode_shift)
              | np.array(bases, dtype=np.uint64)).astype(header_dtype)
    endpoint_spans = np.array(spans, dtype=np.uint16) if slope == "endpoints" else None

    return np.frombuffer(payload, dtype="<u4"), header, endpoint_spans, compressed


def frame_cutoff_stats(ids, experts, rank_bits, *, minimum_step=1, slope=None):
    """Verify fixed blocks of rounded cutoffs with frame-of-reference residuals."""
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, rank_bits)
    bins = universe // experts
    expert, local = np.divmod(keys, bins)
    width = max(1, (bins - 1).bit_length())
    ends = np.bincount(ids.ravel(), minlength=experts).cumsum()
    expert_counts = np.diff(np.r_[0, np.maximum(ends - 1, 0) >> rank_bits])
    assert np.array_equal(expert_counts, np.bincount(expert, minlength=experts))
    base_bits = 14 if slope else 13
    base_mask = (1 << base_bits) - 1
    mode_shift = base_bits
    offset_shift = base_bits + 4
    stats = []
    for block in (8, 16, 32, 64):
        payload_words, header, endpoint_spans, compressed = encode_cutoff_frame(
            local, expert, bins, block, minimum_step=minimum_step, slope=slope,
        )
        payload = payload_words.tobytes()
        decoded = np.empty_like(local)
        for j, entry in enumerate(header):
            entry = int(entry)
            start = j * block
            stop = min(start + block, len(keys))
            base = entry & base_mask
            if slope and base >= (1 << (base_bits - 1)):
                base -= 1 << base_bits
            mode, offset = (entry >> mode_shift) & 15, (entry >> offset_shift) * 4
            if slope == "expert":
                numerator, denominator = bins, expert_counts[expert[start]]
            elif slope == "endpoints":
                numerator, denominator = int(endpoint_spans[j]), max(1, stop - start - 1)
            else:
                numerator, denominator = minimum_step, 1
            bits = width if mode == 15 else mode
            nwords = ((stop - start) * bits + 31) // 32
            packed = int.from_bytes(payload[offset:offset + 4 * nwords], "little")
            mask = (1 << bits) - 1
            for i in range(stop - start):
                value = (packed >> (i * bits)) & mask
                decoded[start + i] = value if mode == 15 else value + base + i * numerator // denominator
        assert np.array_equal(decoded, local)
        quotient = np.searchsorted(expert * bins + decoded, query, side="right")
        reconstructed = (quotient << rank_bits) + residue
        assert np.array_equal(reconstructed, row)
        assert np.array_equal(np.argsort(reconstructed), permutation)
        span_bytes = endpoint_spans.nbytes if endpoint_spans is not None else 0
        stats.extend((len(payload) + header.nbytes + span_bytes, compressed))
    return tuple(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--cuda", action="store_true", help="Check CUDA maps without timing")
    parser.add_argument("--bucket-stats", action="store_true", help="Report Elias–Fano lookup work")
    parser.add_argument("--ef-intervals", type=int, choices=(8, 16, 32), nargs="+", default=(32,))
    parser.add_argument("--bitmap-stats", action="store_true", help="Verify and model a sampled cutoff bitmap")
    parser.add_argument("--partitioned-stats", action="store_true", help="Model expert-local cutoff formats")
    parser.add_argument("--sparse-bitmap-stats", action="store_true", help="Verify bitmap rank with empty words omitted")
    parser.add_argument("--frame-stats", action="store_true", help="Verify block residual cutoff packing")
    parser.add_argument("--affine-stats", action="store_true", help="Verify affine cutoff predictors")
    parser.add_argument("--bidirectional-stats", action="store_true", help="Compare forward and bidirectional zero scans")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits",
              "plain_bytes", "rounded_bytes", "elias_fano_bytes", "cpu_maps_equal", "cuda_maps_equal")
    if args.bucket_stats:
        fields += ("fraction_at_most_2_lows", "fraction_at_most_4_lows", "max_bucket_lows")
        fields += tuple(f"{metric}_{interval}" for interval in (32, 16, 8)
                        for metric in ("mean_high_word_reads", "max_high_word_reads", "sample_bytes"))
    if args.bitmap_stats:
        fields += tuple(f"{metric}_{interval}" for interval in (1, 2, 4, 8)
                        for metric in ("bitmap_metadata_bytes", "bitmap_mean_word_reads"))
    if args.partitioned_stats:
        fields += ("partitioned_metadata_bytes", "empty_experts", "fixed_experts", "ef_experts", "bitmap_experts")
    if args.sparse_bitmap_stats:
        fields += ("dense_words", "nonempty_words")
        fields += tuple(f"{metric}_{interval}" for interval in (8, 16, 32)
                        for metric in ("sparse_bitmap_metadata_bytes", "sparse_bitmap_mean_word_reads"))
        fields += ("sparse_packed_metadata_bytes", "sparse_packed_mean_word_reads")
    if args.frame_stats:
        fields += tuple(f"{metric}_{block}" for block in (8, 16, 32, 64)
                        for metric in ("frame_metadata_bytes", "compressed_blocks"))
        fields += tuple(f"frame_without_step_bytes_{block}" for block in (8, 16, 32, 64))
    if args.affine_stats:
        fields += tuple(f"{slope}_{metric}_{block}" for slope in ("expert", "endpoints")
                        for block in (8, 16, 32, 64) for metric in ("metadata_bytes", "compressed_blocks"))
    if args.bidirectional_stats:
        fields += tuple(f"{metric}_{interval}" for interval in (32, 16, 8) for metric in (
            "forward_mean_reads", "forward_max_reads", "bidirectional_mean_reads", "bidirectional_max_reads",
            "reverse_fraction",
        ))
    writer.writerow(fields)

    def write(model, sample, offset, layer, ids, experts):
        sizes_by_bits = {bits: check(ids, experts, bits) for bits in range(1, 6)}
        if args.cuda:
            check_cuda(ids, experts, sizes_by_bits, intervals=args.ef_intervals, bitmap=args.bitmap_stats)
        for bits, sizes in sizes_by_bits.items():
            result = (model, sample, offset, layer, *ids.shape, experts, bits, *sizes, True,
                      True if args.cuda else "")
            if args.bucket_stats:
                result += bucket_stats(ids, experts, bits)
            if args.bitmap_stats:
                result += bitmap_stats(ids, experts, bits)
            if args.partitioned_stats:
                result += partitioned_stats(ids, experts, bits)
            if args.sparse_bitmap_stats:
                result += sparse_bitmap_stats(ids, experts, bits)
            if args.frame_stats:
                result += frame_cutoff_stats(ids, experts, bits)
                result += frame_cutoff_stats(ids, experts, bits, minimum_step=0)[::2]
            if args.affine_stats:
                result += frame_cutoff_stats(ids, experts, bits, slope="expert")
                result += frame_cutoff_stats(ids, experts, bits, slope="endpoints")
            if args.bidirectional_stats:
                result += bidirectional_sample_stats(ids, experts, bits)
            writer.writerow(result)
        sys.stdout.flush()

    if args.granite:
        for case in granite_cases(*args.granite, device="cuda" if args.cuda else "cpu"):
            write(*case)
    for case in qwen_cases(args.qwen_trace):
        write(*case)


if __name__ == "__main__":
    main()
