"""Check the single-launch checkpoint scan against the two-launch scan and a CPU count.

For every case and window the fused scan must give the same checkpoints and
expert ends as the separate scans, and both must equal counts computed with
torch.bincount on the CPU.
"""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route.check_prob_order import cases
from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints


def reference(ids, experts, window):
    tokens = ids.shape[0]
    ends = torch.bincount(ids.flatten().long(), minlength=experts).cumsum(0).int()
    rows = [torch.bincount(ids[:stop].flatten().long(), minlength=experts) for stop in range(window, tokens, window)]
    checkpoints = torch.stack(rows).to(torch.uint16) if rows else torch.empty((0, experts), dtype=torch.uint16)
    return ends, checkpoints


def extra_cases():
    g = torch.Generator().manual_seed(3)
    for tokens, experts, top_k in ((1, 5, 4), (511, 32, 8), (513, 32, 8), (4097, 64, 8), (65536, 16, 4), (65536, 256, 8),
                                   (33000, 128, 8), (2048, 8, 8)):
        ids = torch.stack([torch.randperm(experts, generator=g)[:top_k] for _ in range(min(tokens, 4096))])
        ids = ids.repeat(-(-tokens // len(ids)), 1)[:tokens].int().contiguous()
        yield "random", f"{tokens}x{experts}", ids, experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    args = parser.parse_args()
    seen, rows = set(), []
    inputs = [(m, s, ids, e) for m, s, _, ids, _, e, _ in cases(args.qwen, args.granite)] + list(extra_cases())
    for model, sample, ids, experts in inputs:
        key = (model, sample, tuple(ids.shape))
        if key in seen:
            continue
        seen.add(key)
        for dtype in (torch.uint8, torch.int32):
            device_ids = ids.cuda().to(dtype).contiguous()
            for window in (32, 128, 512):
                fused = prepare_checkpoints(device_ids, experts, window_tokens=window)
                separate = prepare_checkpoints(device_ids, experts, window_tokens=window, fused_scan=False)
                ends, checkpoints = reference(ids, experts, window)
                windows = -(-ids.shape[0] // window)
                block = 1 << max(0, (max(1, windows - 1) - 1).bit_length())
                checks = dict(ends_equal=torch.equal(fused.offsets.cpu(), ends),
                              checkpoints_equal=torch.equal(fused.checkpoints.cpu(), checkpoints),
                              matches_separate=torch.equal(fused.offsets, separate.offsets)
                              and torch.equal(fused.checkpoints, separate.checkpoints))
                rows.append(dict(model=model, sample=sample, tokens=ids.shape[0], experts=experts, top_k=ids.shape[1],
                                 id_dtype=str(dtype).split(".")[1], window=window,
                                 single_launch=block * (1 << (experts - 1).bit_length()) <= 4096,
                                 **checks, all_equal=all(checks.values())))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(not r["all_equal"] for r in rows),
          "single-launch rows:", sum(r["single_launch"] for r in rows))


if __name__ == "__main__":
    main()
