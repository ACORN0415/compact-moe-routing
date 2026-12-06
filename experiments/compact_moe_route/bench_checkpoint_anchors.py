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


def anchor_storage_plan(anchors, prediction, *, shifted=False, unit_bytes=4):
    codes, predicts, signed = anchor_modes(anchors, prediction)
    widths = np.asarray(WIDTHS)[codes]
    unit_bits = 8 * unit_bytes
    lengths = ((len(anchors) - 1) * widths + unit_bits - 1) // unit_bits
    tags = 2 * codes + predicts
    biases = np.zeros(anchors.shape[1], dtype=np.int64)
    if shifted and len(anchors) > 1:
        error = anchors[1:] - prediction[1:]
        biases = error.min(axis=0)
        span = error.max(axis=0) - biases
        shifted_codes = np.searchsorted(1 << np.asarray(WIDTHS), span, side="right")
        shifted_widths = np.asarray((*WIDTHS, 32))[shifted_codes]
        header_bytes = 3 if unit_bytes == 1 else 4
        shifted_lengths = ((len(anchors) - 1) * shifted_widths + 8 * header_bytes + unit_bits - 1) // unit_bits
        use_shift = shifted_lengths < lengths
        tags = np.where(use_shift, 7, tags)
        widths = np.where(use_shift, shifted_widths, widths)
        lengths = np.minimum(lengths, shifted_lengths)
    return tags, widths, lengths, signed, biases


def encode_anchors(anchors, prediction, *, shifted=False, unit_bytes=4):
    tags, widths, lengths, signed, biases = anchor_storage_plan(anchors, prediction, shifted=shifted, unit_bytes=unit_bytes)
    directory = np.empty(anchors.shape[1], dtype=np.uint16)
    stream = bytearray()
    header_bytes = 3 if unit_bytes == 1 else 4
    for expert, (tag, width, length) in enumerate(zip(tags, widths, lengths, strict=True)):
        offset = len(stream) // unit_bytes
        if offset > 8192 or (offset == 8192 and length):
            raise ValueError("anchor offset exceeds the 13-bit directory field")
        directory[expert] = ((offset & 8191) << 3) | tag
        payload_bytes = int(length) * unit_bytes
        width = int(width)
        if tag == 7:
            bias = int(biases[expert])
            zigzag = -2 * bias - 1 if bias < 0 else 2 * bias
            header = (WIDTHS.index(width) << 17) | zigzag
            stream.extend(header.to_bytes(header_bytes, "little"))
            payload_bytes -= header_bytes
            values = anchors[:, expert] - prediction[:, expert] - bias
        else:
            values = signed[:, expert] if tag & 1 else anchors[:, expert]
        if width:
            payload = sum(int(value) << (index * width) for index, value in enumerate(values[1:]))
            stream.extend(payload.to_bytes(payload_bytes, "little"))
    return directory, np.frombuffer(stream, dtype="<u4" if unit_bytes == 4 else np.uint8)


def decode_anchors(directory, payload, prediction, *, unit_bytes=4):
    anchors = np.zeros_like(prediction)
    stream = payload.tobytes()
    header_bytes = 3 if unit_bytes == 1 else 4
    for expert, descriptor in enumerate(directory.astype(int)):
        offset = (descriptor >> 3) * unit_bytes
        tag = descriptor & 7
        if tag == 7:
            header = int.from_bytes(stream[offset:offset + header_bytes], "little")
            offset += header_bytes
            width = WIDTHS[(header >> 17) & 3]
            signed_bias = header & 131071
            bias = -(signed_bias // 2) - 1 if signed_bias & 1 else signed_bias // 2
        else:
            width = WIDTHS[tag >> 1]
        payload_bytes = ((len(anchors) - 1) * width + 7) // 8
        bits = int.from_bytes(stream[offset:offset + payload_bytes], "little")
        for row in range(1, len(anchors)):
            bit = (row - 1) * width
            value = (bits >> bit) & ((1 << width) - 1)
            if tag == 7:
                value += prediction[row, expert] + bias
            elif tag & 1:
                error = -(value // 2) - 1 if value & 1 else value // 2
                value = prediction[row, expert] + error
            anchors[row, expert] = value
    return anchors


def compare(ids, experts, *, shifted=False):
    from experiments.compact_moe_route.bench_checkpoint_route import checkpoint_segment_counts

    counts = checkpoint_segment_counts(ids, experts).astype(np.int64).sum(axis=1)
    anchors = np.cumsum(counts, axis=0) - counts
    totals = counts.sum(axis=0)
    prediction = anchor_prediction(len(ids), totals)
    directory, words = encode_anchors(anchors, prediction, shifted=shifted)
    ends = np.cumsum(totals)
    decoded_prediction = anchor_prediction(len(ids), np.diff(ends, prepend=0))
    np.testing.assert_array_equal(anchors, decode_anchors(directory, words, decoded_prediction))
    return anchors.size * 2, directory.nbytes, words.nbytes, directory.nbytes + words.nbytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"), help="Capture Granite routes on CUDA")
    parser.add_argument("--shifted", action="store_true", help="Allow a minimum-error header per expert")
    args = parser.parse_args()
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    cases.extend(count_sample_density_cases())
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "sample", "offset", "layer", "tokens", "experts", "uint16_anchor_bytes",
                     "directory_bytes", "payload_bytes", "predictive_anchor_bytes"))
    for model, sample, offset, layer, ids, experts in cases:
        writer.writerow((model, sample, offset, layer, len(ids), experts, *compare(ids, experts, shifted=args.shifted)))


if __name__ == "__main__":
    main()
