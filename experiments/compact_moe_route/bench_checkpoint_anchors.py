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


def encode_grouped_anchors(anchors, prediction, *, inline=False):
    tags, widths, _, signed, biases = anchor_storage_plan(anchors, prediction, shifted=True, unit_bytes=1)
    shifted = tags == 7
    groups = np.where(shifted, 7 + np.searchsorted(WIDTHS, widths), tags)
    directory = groups.astype(np.uint16)
    if len(anchors) == 1:
        directory[:] = np.arange(len(groups), dtype=np.uint16) << 4
        return directory, np.empty(0, dtype=np.uint8)
    descriptors = bytearray()
    stream = bytearray()
    for group in range(10):
        members = np.flatnonzero(groups == group)
        if not inline:
            start = 40 + len(stream)
            descriptors.extend((start | (len(members) << 16)).to_bytes(4, "little"))
        if not len(members):
            continue
        directory[members] |= np.arange(len(members), dtype=np.uint16) << 4
        if group >= 7:
            for bias in biases[members]:
                header = int(-2 * bias - 1 if bias < 0 else 2 * bias)
                stream.extend(header.to_bytes(3, "little"))
            values = anchors[1:, members] - prediction[1:, members] - biases[members]
        else:
            values = (signed if group & 1 else anchors)[1:, members]
        width = int(widths[members[0]])
        if width > 0:
            row_bytes = (len(members) * width + 7) // 8
            for row in values:
                bits = sum(int(value) << (rank * width) for rank, value in enumerate(row))
                stream.extend(bits.to_bytes(row_bytes, "little"))
    if inline:
        directory[:10] |= np.bincount(groups, minlength=10).astype(np.uint16) << 10
    return directory, np.frombuffer(descriptors + stream, dtype=np.uint8)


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


def sector_visits(widths, fixed_bytes, starts, strides_bits, rows):
    """Count distinct sectors per window across all experts, ignoring cache reuse."""
    fixed = set(np.asarray(fixed_bytes, dtype=np.int64) // 32)
    total = 0
    for row in range(rows):
        addresses = starts + row * strides_bits // 8
        first = set(addresses[widths > 0] // 32)
        second = set((addresses[widths == 16] + 1) // 32)
        total += len(fixed | first | second)
    return total


def compare_grouped_sectors(ids, experts, budget, *, inline=False):
    from experiments.compact_moe_route.bench_checkpoint_route import checkpoint_segment_counts
    from experiments.compact_moe_route.bench_routing_storage import checkpoint_layouts
    from experiments.compact_moe_route.checkpoint_route import anchor_address_unit

    counts = checkpoint_segment_counts(ids, experts).astype(np.int64).sum(axis=1)
    anchors = np.cumsum(counts, axis=0) - counts
    prediction = anchor_prediction(len(ids), counts.sum(axis=0))
    rows = len(anchors) - 1
    layouts = dict(checkpoint_layouts(experts, (), tail_anchor_budget_eighths=(budget,), tokens=len(ids)))
    capacity_words = layouts[f"tail_{budget}of8"]["anchor_budget_words"]
    capacity = 4 * capacity_words
    baseline_unit = anchor_address_unit(capacity_words)
    tags, widths, lengths, _, _ = anchor_storage_plan(anchors, prediction, shifted=True, unit_bytes=baseline_unit)
    lengths *= baseline_unit
    baseline_bytes = int(lengths.sum())
    baseline_sectors = None
    if baseline_bytes <= capacity:
        offsets = np.cumsum(lengths) - lengths
        shifted = tags == 7
        header_bytes = 3 if baseline_unit == 1 else 4
        fixed_bytes = (offsets[shifted, None] + np.arange(header_bytes)).ravel()
        baseline_sectors = sector_visits(widths, fixed_bytes, offsets + header_bytes * shifted, widths, rows)

    if inline and not 10 <= experts <= 63:
        return capacity, baseline_bytes, None, baseline_sectors, None
    directory, packed = encode_grouped_anchors(anchors, prediction, inline=inline)
    grouped_bytes = len(packed)
    grouped_sectors = None
    if rows and grouped_bytes <= capacity:
        groups, ranks = directory & 15, directory >> 4
        shifted = groups >= 7
        width_codes = np.where(shifted, groups - 7, groups >> 1)
        widths = np.asarray(WIDTHS)[width_codes]
        if inline:
            ranks &= 63
            counts = (directory[:10] >> 10).astype(np.int64)
            group_widths = np.asarray((0, 0, 4, 4, 8, 8, 16, 0, 4, 8))
            row_sizes = (counts * group_widths + 7) // 8
            lengths = rows * row_sizes
            lengths[7:] += 3 * counts[7:]
            offsets = (np.cumsum(lengths) - lengths)[groups]
            sizes = counts[groups]
            group_loads = np.empty(0, dtype=np.int64)
        else:
            descriptors = packed[:40].view('<u4')[groups].astype(np.int64)
            offsets, sizes = descriptors & 65535, descriptors >> 16
            group_loads = (4 * groups[shifted | (widths > 0), None] + np.arange(4)).ravel()
        headers = offsets + 3 * ranks
        header_loads = (headers[shifted, None] + np.arange(3)).ravel()
        fixed_bytes = np.concatenate((group_loads, header_loads))
        starts = offsets + 3 * sizes * shifted + ranks * widths // 8
        strides_bits = ((sizes * widths + 7) // 8) * 8
        grouped_sectors = sector_visits(widths, fixed_bytes, starts, strides_bits, rows)
    return capacity, baseline_bytes, grouped_bytes, baseline_sectors, grouped_sectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"), help="Capture Granite routes on CUDA")
    parser.add_argument("--shifted", action="store_true", help="Allow a minimum-error header per expert")
    parser.add_argument("--grouped-sectors", type=int, choices=(5, 6, 7), metavar="BUDGET_EIGHTHS")
    parser.add_argument("--inline-anchor-groups", action="store_true", help="Store group counts in the existing expert directory")
    args = parser.parse_args()
    if args.inline_anchor_groups and not args.grouped_sectors:
        parser.error("--inline-anchor-groups requires --grouped-sectors")
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    cases.extend(count_sample_density_cases())
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    header = ("model", "sample", "offset", "layer", "tokens", "experts")
    if args.grouped_sectors:
        layout = "inline" if args.inline_anchor_groups else "grouped"
        writer.writerow((*header, "arena_bytes", "tail_required_bytes", f"{layout}_required_bytes",
                         "tail_logical_sectors", f"{layout}_logical_sectors"))
    else:
        writer.writerow((*header, "uint16_anchor_bytes", "directory_bytes", "payload_bytes", "predictive_anchor_bytes"))
    for model, sample, offset, layer, ids, experts in cases:
        if args.grouped_sectors:
            metrics = compare_grouped_sectors(ids, experts, args.grouped_sectors, inline=args.inline_anchor_groups)
        else:
            metrics = compare(ids, experts, shifted=args.shifted)
        writer.writerow((model, sample, offset, layer, len(ids), experts, *metrics))


if __name__ == "__main__":
    main()
