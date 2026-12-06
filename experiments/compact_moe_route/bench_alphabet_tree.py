"""Compare two-level frequency partitions for slot-ordered routing codes."""

import argparse
import csv
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.bench_cutoff_alphabet import check as check_flat
from experiments.compact_moe_route.bench_cutoff_alphabet import unpack, words_for
from experiments.compact_moe_route.bench_key_partition_cutoffs import pack_values
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.check_cutoffs import cutoff_inputs, granite_cases, qwen_cases


ENTRY = struct.Struct("<4I")


def tree_plan(frequencies, bits, depth, rank_spacing=64):
    prefix = [0, *map(int, frequencies.cumsum())]

    @lru_cache(None)
    def best(first, last, remaining):
        count, symbols = prefix[last] - prefix[first], last - first
        result = (16 + 4 * words_for(count, (symbols - 1).bit_length() + bits), 0, None, None)
        if not remaining or symbols == 1:
            return result
        blocks = (count + 63) // 64
        samples = (count + rank_spacing - 1) // rank_spacing
        overhead = 16 + 8 * blocks + 4 * words_for(samples, 16)
        splits = {1 << bit for bit in range((symbols - 1).bit_length())}
        for split in sorted(splits | {symbols - cut for cut in splits}):
            middle = first + split
            left = best(first, middle, remaining - 1)
            right = best(middle, last, remaining - 1)
            cost = overhead + left[0] + right[0]
            if cost < result[0]:
                result = (cost, middle, left, right)
        return result

    return best(0, len(frequencies), depth)


def estimate_rank_spacing(ids, experts, bits, window, spacings):
    width = (experts - 1).bit_length() + bits
    original = ids.ravel()
    totals = [0] * len(spacings)
    for start in range(0, original.size, window):
        local = original[start:start + window]
        frequencies = np.bincount(local, minlength=experts)
        active = np.sort(frequencies[frequencies != 0])[::-1]
        raw = 4 * words_for(local.size, width)
        dictionary = 4 * words_for(len(active), 8)
        for i, spacing in enumerate(spacings):
            node_bytes, *_ = tree_plan(active, bits, 2, spacing)
            totals[i] += ENTRY.size + min(raw, dictionary + node_bytes)
    raw = 4 * words_for(original.size, width)
    return [min(raw, total) for total in totals]


def pack_codes(code, remainder, bits, width):
    return pack_values((code.astype(np.int64) << bits) | remainder, width, words_for(len(code), width))


def write_node(output, labels, remainder, bits, first, last, plan):
    size, middle, left, right = plan
    start = len(output)
    if not middle:
        width = (last - first - 1).bit_length()
        output.extend(ENTRY.pack(0, width, first, len(labels)))
        output.extend(pack_codes(labels - first, remainder, bits, width + bits).tobytes())
        depth = 0
    else:
        output.extend(bytes(ENTRY.size))
        high = labels >= middle
        blocks = (len(high) + 63) // 64
        flags = np.zeros(64 * blocks, dtype=np.uint8)
        flags[:len(high)] = high
        output.extend(np.packbits(flags, bitorder="little").tobytes())
        populations = flags.reshape(-1, 64).sum(1)
        output.extend((populations.cumsum() - populations).astype("<u2").tobytes())
        output.extend(bytes((-len(output)) % 4))
        low_offset, low_depth = write_node(output, labels[~high], remainder[~high], bits, first, middle, left)
        high_offset, high_depth = write_node(output, labels[high], remainder[high], bits, middle, last, right)
        ENTRY.pack_into(output, start, 1, low_offset // 4, high_offset // 4, len(labels))
        depth = 1 + max(low_depth, high_depth)
    assert len(output) - start == size
    return start, depth


def encode_tree(ids, experts, remainder, bits, window, depth):
    if not 1 <= experts <= 256 or not 0 <= depth <= 2 or not 1 <= window <= 65536:
        raise ValueError("tree format supports at most 256 experts, two branch levels and 65536 slots per window")
    original = ids.ravel()
    width = (experts - 1).bit_length()
    groups = (len(original) + window - 1) // window
    output = bytearray(ENTRY.size * groups)
    modes = [0, 0, 0, 0]
    for group in range(groups):
        begin = group * window
        local = original[begin:begin + window]
        local_remainder = remainder[begin:begin + window]
        frequencies = np.bincount(local, minlength=experts)
        labels = np.flatnonzero(frequencies)
        labels = labels[np.argsort(-frequencies[labels], kind="stable")]
        dictionary_size = 4 * words_for(len(labels), 8)
        plan = tree_plan(frequencies[labels], bits, depth)
        if dictionary_size + plan[0] < 4 * words_for(len(local), width + bits):
            dictionary = len(output)
            output.extend(labels.astype(np.uint8).tobytes())
            output.extend(bytes((-len(output)) % 4))
            inverse = np.empty(experts, dtype=np.int32)
            inverse[labels] = np.arange(len(labels))
            start, used_depth = write_node(output, inverse[local], local_remainder, bits, 0, len(labels), plan)
            modes[1 + used_depth] += 1
        else:
            start, dictionary = len(output), 0
            output.extend(pack_codes(local, local_remainder, bits, width + bits).tobytes())
            modes[0] += 1
        ENTRY.pack_into(output, ENTRY.size * group, start // 4, dictionary, width, 0)
    raw_size = 4 * words_for(len(original), width + bits)
    if len(output) >= raw_size:
        return pack_codes(original, remainder, bits, width + bits), (groups, 0, 0, 0)
    return np.frombuffer(output, dtype="<u4"), tuple(modes)


def decode_node(data, padded, offset, slots, bits):
    node, left, right, count = map(int, data[offset:offset + 4])
    assert np.all(slots < count)
    if node == 0:
        width = left + bits
        codes = unpack(padded, offset + 4, slots * width, width)
        return codes + (right << bits)
    blocks = (count + 63) // 64
    bitmap = data[offset + 4:offset + 4 + 2 * blocks].view("<u8")
    prefixes = data[offset + 4 + 2 * blocks:offset + 4 + 2 * blocks + (blocks + 1) // 2].view("<u2")
    word, lane = np.divmod(slots, 64)
    lane = lane.astype(np.uint64)
    flags = bitmap[word]
    high = ((flags >> lane) & 1).astype(bool)
    before = prefixes[word] + np.bitwise_count(flags & ((np.uint64(1) << lane) - 1)).astype(np.int64)
    codes = np.empty(len(slots), dtype=np.int64)
    for take_high, child in ((False, left), (True, right)):
        take = high == take_high
        indices = before[take] if take_high else slots[take] - before[take]
        if len(indices):
            codes[take] = decode_node(data, padded, child, indices, bits)
    return codes


def decode_tree(data, count, experts, bits, window, recoded):
    padded = np.r_[data, np.uint32(0)].astype(np.uint64)
    if not recoded:
        width = (experts - 1).bit_length() + bits
        codes = unpack(padded, 0, np.arange(count) * width, width)
        return codes >> bits, codes & ((1 << bits) - 1)
    experts_out = np.empty(count, dtype=np.int64)
    residues = np.empty_like(experts_out)
    for group, begin in enumerate(range(0, count, window)):
        end = min(begin + window, count)
        start, dictionary, width, _ = map(int, data[4 * group:4 * group + 4])
        slots = np.arange(end - begin)
        if dictionary:
            codes = decode_node(data, padded, start, slots, bits)
            experts_out[begin:end] = data.view(np.uint8)[dictionary + (codes >> bits)]
        else:
            width += bits
            codes = unpack(padded, start, slots * width, width)
            experts_out[begin:end] = codes >> bits
        residues[begin:end] = codes & ((1 << bits) - 1)
    return experts_out, residues


def check_tree(ids, experts, bits, window, depth):
    keys, _, universe, remainder, rows, order = cutoff_inputs(ids, experts, bits)
    data, modes = encode_tree(ids, experts, remainder, bits, window, depth)
    expert, residue = decode_tree(data, ids.size, experts, bits, window, any(modes[1:]))
    np.testing.assert_array_equal(expert, ids.ravel())
    np.testing.assert_array_equal(residue, remainder)
    token = np.arange(ids.size) // ids.shape[1]
    query = expert * (universe // experts) + ((token - residue) >> bits)
    decoded = (np.searchsorted(keys, query, side="right") << bits) | residue
    np.testing.assert_array_equal(decoded, rows)
    np.testing.assert_array_equal(np.argsort(decoded), order)
    return data, modes


def check_cuda(ids, experts, bits, windows):
    import torch

    from experiments.compact_moe_route.bench import bytes_used
    from experiments.compact_moe_route.bench_routing_storage import maps
    from experiments.compact_moe_route.bitmap_route import combine_bitmap
    from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
    from moe_forward import combine

    x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
    base = prepare_windowed_inverse(x, experts, rank_bits=bits, tiles_per_window=8, ef_cutoffs=16,
                                    ef_bidirectional=True, ef_count_samples=True, ef_low_probes=8)
    order = torch.argsort(x.flatten(), stable=True)
    rank = torch.argsort(order).int()
    tokens = (order // x.shape[1]).int()
    source = torch.empty((x.numel(), 128), device=x.device, dtype=torch.float16)
    source.normal_(generator=torch.Generator(device=x.device).manual_seed(47))
    probs = torch.full_like(x, 1 / x.shape[1], dtype=torch.float16)
    expected = combine(source, rank, probs, token_tiles=True)
    for window in windows:
        flat, directory, _ = check_flat(ids, experts, bits, window)
        for depth in (1, 2):
            tree, modes = check_tree(ids, experts, bits, window, depth)
            route = base
            if any(modes[1:]):
                flags = abs(base.cutoff_interval) | (1 << 17) | ((window.bit_length() - 1) << 11)
                route = base._replace(words=torch.as_tensor(tree, device=x.device), cutoff_interval=-flags)
            else:
                torch.testing.assert_close(base.words.cpu(), torch.from_numpy(tree), rtol=0, atol=0)
            select, lookup = maps(x, route)
            torch.testing.assert_close(select(), tokens, rtol=0, atol=0)
            torch.testing.assert_close(lookup(), rank, rtol=0, atol=0)
            merged = combine_bitmap(source, None, probs, route, block=128, schedule="parallel_ranks")
            torch.testing.assert_close(merged, expected, rtol=0, atol=0)
            shared = bytes_used(base) - base.words.nbytes
            assert bytes_used(route) == shared + tree.nbytes
            yield window, depth, shared + flat.nbytes + directory.nbytes, bytes_used(route), *modes, True, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--density-sweep", action="store_true")
    parser.add_argument("--mixed-tail", action="store_true", help="Include a partial raw window in a mixed Qwen route")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", action="store_true", help="Check CUDA decoding and fused combine without timing")
    mode.add_argument("--estimate-rank-spacing", action="store_true", help="Compare modeled bitmap rank-sample storage")
    args = parser.parse_args()
    cases = [row for row in qwen_cases(args.qwen_trace) if len(row[-2]) == 12288]
    if args.mixed_tail:
        layers = {layer: ids for _, _, offset, layer, ids, _ in cases if offset == 64}
        uniform, skewed = layers[0], layers[19]
        mixed = np.concatenate((uniform[:2048], skewed[:4096], uniform[2048:2061]))
        cases.append(("qwen", "mixed_tail", 64, -1, mixed, 256))
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda" if args.cuda else "cpu"))
    if args.density_sweep:
        cases.extend(count_sample_density_cases())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    common = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits", "window")
    spacings = (64, 128, 256, 512, 1024)
    if args.estimate_rank_spacing:
        writer.writerow((*common, "flat_bytes", *(f"spacing_{n}_bytes" for n in spacings)))
    else:
        fields = (*common, "max_depth", "flat_bytes", "tree_bytes", "raw_windows", "leaf_windows",
                  "one_split_windows", "two_split_windows", "maps_equal")
        writer.writerow((*fields, "fused_equal") if args.cuda else fields)
    for model, sample, offset, layer, ids, experts in cases:
        for bits in (2, 3) if model == "qwen" else (2,):
            if args.cuda:
                for result in check_cuda(ids, experts, bits, (2048, 16384)):
                    writer.writerow((model, sample, offset, layer, *ids.shape, experts, bits, *result))
                continue
            for window in (2048, 16384):
                words, directory, _ = check_flat(ids, experts, bits, window)
                prefix = (model, sample, offset, layer, *ids.shape, experts, bits, window)
                flat_bytes = words.nbytes + directory.nbytes
                if args.estimate_rank_spacing:
                    tree, _ = check_tree(ids, experts, bits, window, 2)
                    sizes = estimate_rank_spacing(ids, experts, bits, window, spacings)
                    assert sizes[0] == tree.nbytes
                    writer.writerow((*prefix, flat_bytes, *sizes))
                    continue
                for depth in (1, 2):
                    tree, modes = check_tree(ids, experts, bits, window, depth)
                    writer.writerow((*prefix, depth, flat_bytes, tree.nbytes, *modes, True))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
