"""Replay Qwen3.6 routing IDs from a pinned, publicly shared decode trace."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_routing_storage import measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(128, 512, 2048))
    parser.add_argument("--layers", type=int, nargs="+", default=(0, 19, 39))
    parser.add_argument("--offsets", type=int, nargs="+", default=(64, 2112))
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--ticket-scan-blocks", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--ticket-compact-scans", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--bitmap-scan-block", type=int, choices=(128, 256, 512), default=0)
    parser.add_argument("--ticket-narrow-scans", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--ticket-cutoff-scans", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--combine-topics", action="store_true", help="Concatenate an equal window from each topic")
    parser.add_argument("--inverse-only", action="store_true")
    parser.add_argument("--packed-inverse", action="store_true")
    parser.add_argument("--windowed-inverse", type=int, choices=(2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-bits", type=int, choices=range(1, 9), nargs="+", default=())
    parser.add_argument("--quotient-directory", type=int, choices=(0, 1, 2, 4), nargs="+", default=(0,))
    parser.add_argument("--quotient-leaf", type=int, choices=(0, 2, 4, 8, 16), nargs="+", default=(0,))
    parser.add_argument("--quotient-forecast", type=int, choices=(1, 2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-slot", type=int, choices=(1, 2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-relative", type=int, choices=(2, 4, 8, 16), nargs="+", default=())
    parser.add_argument("--vllm-scatter", action="store_true")
    parser.add_argument("--rounded-cutoffs", action="store_true")
    parser.add_argument("--ef-cutoffs", nargs="?", type=int, choices=(8, 16, 32), const=32, default=False)
    parser.add_argument("--bitmap-cutoffs", type=int, choices=(1, 2, 4, 7, 8, 9), nargs="+", default=())
    args = parser.parse_args()
    if any(i < 0 or i >= 40 for i in args.layers):
        parser.error("Expected Qwen layers in [0, 39]")
    if any(size < 1 or size > 4096 for size in args.tokens) or any(offset < 0 for offset in args.offsets):
        parser.error("Use positive lengths through 4096 and nonnegative offsets")

    digest = hashlib.sha256()
    samples = defaultdict(list)
    with args.trace.open("rb") as raw:
        for line in raw:
            digest.update(line)
            row = json.loads(line)
            samples[row["topic"]].append([row["layers"][layer] for layer in args.layers])
    sha = digest.hexdigest()
    topic_sets = [("combined", tuple(sorted(samples)))] if args.combine_topics else [
        (topic, (topic,)) for topic in sorted(samples)
    ]
    with args.output.open("w", newline="") as output:
        writer = None
        for label, topics in topic_sets:
            for offset in args.offsets:
                for length in args.tokens:
                    windows = [samples[topic][offset:offset + length] for topic in topics]
                    if any(len(window) != length for window in windows):
                        raise ValueError(f"{label} has insufficient tokens at {offset}")
                    segment = torch.tensor([row for window in windows for row in window], dtype=torch.int32)
                    tokens = len(topics) * length
                    if segment.shape != (tokens, len(args.layers), 8):
                        raise ValueError("Unexpected number of Qwen layers or routing slots")
                    ordered = segment.sort(dim=-1).values
                    if (ordered[..., 0] < 0).any() or (ordered[..., -1] >= 256).any():
                        raise ValueError("Expert ID outside Qwen's 256 routed experts")
                    if (ordered[..., 1:] == ordered[..., :-1]).any():
                        raise ValueError("Each token must select eight distinct experts")
                    for i, layer in enumerate(args.layers):
                        ids = segment[:, i, :].contiguous().cuda()
                        for row in measure(ids, 256, (8,), args.seed, (), batched_timing=True,
                                           materialized_bitmap=True, ticket_tiles=(32,),
                                           ticket_scan_blocks=args.ticket_scan_blocks,
                                           ticket_compact_scans=args.ticket_compact_scans,
                                           bitmap_scan_block=args.bitmap_scan_block,
                                           ticket_narrow_scans=args.ticket_narrow_scans,
                                           ticket_cutoff_scans=args.ticket_cutoff_scans,
                                           inverse_only=args.inverse_only, packed_inverse=args.packed_inverse,
                                           windowed_inverse=args.windowed_inverse, quotient_bits=args.quotient_bits,
                                           quotient_directory=args.quotient_directory, quotient_leaf=args.quotient_leaf,
                                           quotient_forecast=args.quotient_forecast, quotient_slot=args.quotient_slot,
                                           quotient_relative=args.quotient_relative, rounded_cutoffs=args.rounded_cutoffs, ef_cutoffs=args.ef_cutoffs, bitmap_cutoffs=args.bitmap_cutoffs,
                                           vllm_scatter=args.vllm_scatter):
                            result = dict(trace_sha256=sha, topic=label, offset=offset, tokens=tokens, layer=layer,
                                          experts=256, top_k=8, seed=args.seed, **row)
                            if writer is None:
                                writer = csv.DictWriter(output, fieldnames=result, lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(result)
                    output.flush()


if __name__ == "__main__":
    main()
