"""Round-trip a per-expert absolute-or-predicted checkpoint anchor encoding on CPU."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases


WIDTHS = (0, 4, 8, 16)


def anchor_prediction(tokens, totals):
    starts = np.arange(0, tokens, 512, dtype=np.int64)
    return (starts[:, None] * totals) // tokens


def anchor_modes(anchors, prediction):
    error = anchors - prediction
    signed = np.where(error < 0, -2 * error - 1, 2 * error)
    limits = 1 << np.array(WIDTHS)
    absolute = np.searchsorted(limits, anchors[-1], side="right")
    residual = np.searchsorted(limits, signed.max(axis=0), side="right")
    return np.minimum(absolute, residual), residual < absolute, signed


def encode_anchors(anchors, prediction):
    codes, predicts, signed = anchor_modes(anchors, prediction)
    directory = np.empty(anchors.shape[1], dtype=np.uint16)
    words = []
    for expert, (size_class, predicted) in enumerate(zip(codes, predicts, strict=True)):
        if len(words) > 8192 or (len(words) == 8192 and size_class):
            raise ValueError("anchor word offset exceeds the 13-bit directory field")
        directory[expert] = ((len(words) & 8191) << 3) | (size_class << 1) | predicted
        width = WIDTHS[size_class]
        if width:
            values = signed[:, expert] if predicted else anchors[:, expert]
            per_word = 32 // width
            for start in range(1, len(values), per_word):
                tile = values[start:start + per_word]
                words.append(sum(int(value) << (index * width) for index, value in enumerate(tile)))
    return directory, np.asarray(words, dtype=np.uint32)


def decode_anchors(directory, words, prediction):
    anchors = np.zeros_like(prediction)
    for expert, descriptor in enumerate(directory.astype(int)):
        width = WIDTHS[(descriptor >> 1) & 3]
        offset = descriptor >> 3
        for row in range(1, len(anchors)):
            bit = (row - 1) * width
            value = (int(words[offset + bit // 32]) >> (bit % 32)) & ((1 << width) - 1) if width else 0
            if descriptor & 1:
                error = -(value // 2) - 1 if value & 1 else value // 2
                value = prediction[row, expert] + error
            anchors[row, expert] = value
    return anchors


def compare(ids, experts):
    from experiments.compact_moe_route.bench_checkpoint_route import checkpoint_segment_counts

    counts = checkpoint_segment_counts(ids, experts).astype(np.int64).sum(axis=1)
    anchors = np.cumsum(counts, axis=0) - counts
    totals = counts.sum(axis=0)
    prediction = anchor_prediction(len(ids), totals)
    directory, words = encode_anchors(anchors, prediction)
    ends = np.cumsum(totals)
    decoded_prediction = anchor_prediction(len(ids), np.diff(ends, prepend=0))
    np.testing.assert_array_equal(anchors, decode_anchors(directory, words, decoded_prediction))
    return anchors.size * 2, directory.nbytes, words.nbytes, directory.nbytes + words.nbytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"), help="Capture Granite routes on CUDA")
    args = parser.parse_args()
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    cases.extend(count_sample_density_cases())
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "sample", "offset", "layer", "tokens", "experts", "uint16_anchor_bytes",
                     "directory_bytes", "payload_bytes", "predictive_anchor_bytes"))
    for model, sample, offset, layer, ids, experts in cases:
        writer.writerow((model, sample, offset, layer, len(ids), experts, *compare(ids, experts)))


if __name__ == "__main__":
    main()
