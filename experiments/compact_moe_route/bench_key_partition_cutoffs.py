"""Compare equal-key-range Elias–Fano cutoff partitions with global encoding."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.check_cutoffs import check, cutoff_inputs, granite_cases, qwen_cases


def measures(count, span, low):
    buckets = ((span - 1) >> low) + 1
    high_size = count + buckets
    samples = (buckets + 31) // 32
    sample_words = (samples + 1) // 2 if high_size <= 65535 else samples
    low_words = (count * low + 31) // 32
    high_words = (high_size + 31) // 32
    return low_words, high_words, sample_words, high_size


def pack_values(values, bits, words):
    output = np.zeros(words, dtype="<u4")
    if bits == 0:
        return output
    values = values.astype(np.uint32)
    positions = np.arange(len(values)) * bits
    index, shift = np.divmod(positions, 32)
    np.bitwise_or.at(output, index, values << shift.astype(np.uint32))
    crossing = shift + bits > 32
    np.bitwise_or.at(output, index[crossing] + 1, values[crossing] >> (32 - shift[crossing]).astype(np.uint32))
    return output


def encode(keys, universe, width, trim):
    groups = (universe + width - 1) // width
    indices = np.searchsorted(keys, np.arange(groups + 1) * width)
    directory = np.zeros((groups + 1, 4), dtype="<u4")
    directory[:, 1] = indices
    output = []
    offset = 0
    for group, (start, end) in enumerate(zip(indices[:-1], indices[1:])):
        directory[group, 0] = offset
        count = end - start
        if not count:
            continue
        base = group * width
        first = int(keys[start]) - base if trim else 0
        last = int(keys[end - 1]) - base if trim else min(width, universe - base) - 1
        span = last - first + 1
        low = min(range(span.bit_length()), key=lambda b: sum(measures(count, span, b)[:3]))
        directory[group, 2] = first | (last << 16)
        directory[group, 3] = low
        low_words, high_words, sample_words, high_size = measures(count, span, low)
        local = keys[start:end] - (base + first)
        lows = pack_values(local & ((1 << low) - 1), low, low_words)
        highs = np.zeros(high_words, dtype="<u4")
        positions = (local >> low) + np.arange(count)
        np.bitwise_or.at(highs, positions // 32, np.uint32(1) << (positions % 32).astype(np.uint32))
        marked = np.unpackbits(highs.view(np.uint8), bitorder="little")[:high_size]
        zeros = np.flatnonzero(marked == 0)
        samples = np.r_[0, zeros[31:len(zeros) - 1:32] + 1]
        samples = pack_values(samples, 16 if high_size <= 65535 else 32, sample_words)
        output.extend((lows, highs, samples))
        offset += low_words + high_words + sample_words
    directory[-1, 0] = offset
    return directory, np.concatenate(output) if output else np.empty(0, dtype="<u4")


def lookup(query, width, directory, payload):
    groups = np.maximum(query, 0) // width
    order = np.argsort(groups, kind="stable")
    edges = np.searchsorted(groups[order], np.arange(len(directory)))
    ranks = np.zeros_like(query)
    for group, (begin, finish) in enumerate(zip(edges[:-1], edges[1:])):
        lanes = order[begin:finish]
        offset, prefix, encoded_edges, low = map(int, directory[group])
        count = int(directory[group + 1, 1]) - prefix
        if not count:
            ranks[lanes] = prefix
            continue
        first, last = encoded_edges & 65535, encoded_edges >> 16
        low_words, high_words, sample_words, high_size = measures(count, last - first + 1, low)
        highs = payload[offset + low_words:offset + low_words + high_words]
        marked = np.unpackbits(highs.view(np.uint8), bitorder="little")[:high_size]
        upper = np.flatnonzero(marked) - np.arange(count)
        zeros = np.flatnonzero(marked == 0)
        samples = payload[offset + low_words + high_words:offset + low_words + high_words + sample_words]
        stored_samples = samples.view("<u2" if high_size <= 65535 else "<u4")
        expected_samples = np.r_[0, zeros[31:len(zeros) - 1:32] + 1]
        np.testing.assert_array_equal(stored_samples[:len(expected_samples)], expected_samples)
        if low:
            lows = payload[offset:offset + low_words]
            positions = np.arange(count) * low
            index, shift = np.divmod(positions, 32)
            padded = np.r_[lows, np.uint32(0)].astype(np.uint64)
            combined = padded[index] | (padded[index + 1] << np.uint64(32))
            local = ((combined >> shift.astype(np.uint64)) & ((1 << low) - 1)).astype(np.int64)
        else:
            local = 0
        keys = (upper << low) + local + first
        ranks[lanes] = prefix + np.searchsorted(keys, query[lanes] % width, side="right")
    return np.where(query >= 0, ranks, 0)


def synthetic_cases():
    for experts, top_k in ((256, 8), (128, 8), (64, 8), (32, 8), (32, 16), (32, 28), (32, 32)):
        tokens = 2048
        rng = np.random.default_rng(47)
        scores = rng.random((tokens, experts))
        yield "synthetic", "uniform", 47, 0, np.argpartition(scores, -top_k, axis=1)[:, -top_k:], experts
        scores += 2 * np.repeat(rng.random((tokens // 128, experts)), 128, axis=0)
        yield "synthetic", "clustered", 47, 0, np.argpartition(scores, -top_k, axis=1)[:, -top_k:], experts
    yield "synthetic", "partial", 0, 0, np.tile(np.arange(8), (101, 1)), 19


def compare_cpu(ids, experts, bits, width):
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, bits)
    plain, rounded, ef32 = check(ids, experts, bits)
    common = plain - 2 * len(keys)
    for trim in (False, True):
        directory, payload = encode(keys, universe, width, trim)
        decoded = (lookup(query, width, directory, payload) << bits) + residue
        np.testing.assert_array_equal(decoded, row)
        np.testing.assert_array_equal(np.argsort(decoded), permutation)
        yield ("trimmed" if trim else "partition", rounded, ef32, directory.nbytes, payload.nbytes,
               common + directory.nbytes + payload.nbytes, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    args = parser.parse_args()
    cases = [*qwen_cases(args.qwen_trace), *synthetic_cases()]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cpu"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits", "group_width")
    writer.writerow((*fields, "method", "rounded_bytes", "ef32_bytes", "directory_bytes",
                     "payload_bytes", "resident_bytes", "maps_equal"))
    for model, sample, offset, layer, ids, experts in cases:
        for bits in (1, 2, 3, 4, 5):
            for width in (4096, 16384, 65536):
                for result in compare_cpu(ids, experts, bits, width):
                    writer.writerow((model, sample, offset, layer, *ids.shape, experts, bits, width, *result))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
