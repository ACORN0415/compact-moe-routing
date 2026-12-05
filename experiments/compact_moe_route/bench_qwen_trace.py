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
    with args.output.open("w", newline="") as output:
        writer = None
        for topic, rows in sorted(samples.items()):
            for offset in args.offsets:
                for tokens in args.tokens:
                    segment = torch.tensor(rows[offset:offset + tokens], dtype=torch.int32)
                    if segment.shape != (tokens, len(args.layers), 8):
                        raise ValueError(f"{topic} has insufficient tokens at {offset}")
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
                                           bitmap_scan_block=args.bitmap_scan_block):
                            result = dict(trace_sha256=sha, topic=topic, offset=offset, tokens=tokens, layer=layer,
                                          experts=256, top_k=8, seed=args.seed, **row)
                            if writer is None:
                                writer = csv.DictWriter(output, fieldnames=result, lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(result)
                    output.flush()


if __name__ == "__main__":
    main()
