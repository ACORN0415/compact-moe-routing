"""Map lookups and preparation of segmented checkpoints by window size (top-2, 131,072 tokens).

Paired per round against mixed arrays; companion of bench_segmented_window_sweep (combine).
"""

import argparse
import csv
import random
import statistics
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route import segmented_checkpoint_route as seg
from experiments.compact_moe_route.bench_checkpoint_route import stable_maps
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing, maps
from moe_forward import prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--experts", type=int, nargs="+", default=[8, 64])
    parser.add_argument("--windows", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    rows = []
    for experts in args.experts:
        g = torch.Generator().manual_seed(experts * 100 + args.top_k)
        ids = torch.rand(args.tokens, experts, generator=g).topk(args.top_k, 1).indices.int().contiguous().cuda()
        expected = stable_maps(ids, experts)
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        select, rank = maps(ids, prepare_route(ids, experts, index_layout="mixed", kernel_sort=True))
        calls = {"fc1|mixed": select, "rank|mixed": rank,
                 "prepare|mixed": partial(prepare_route, ids, experts, index_layout="mixed", kernel_sort=True)}
        exact = {}
        for window in args.windows:
            route = seg.prepare(ids, experts, window_tokens=window)
            calls[f"fc1|w{window}"] = partial(seg.expand, ids, route, out, expert_order=True)
            calls[f"rank|w{window}"] = partial(seg.expand, ids, route, out, expert_order=False)
            calls[f"prepare|w{window}"] = partial(seg.prepare, ids, experts, window_tokens=window)
            exact[f"w{window}"] = bool(torch.equal(calls[f"fc1|w{window}"](), expected[1])
                                       and torch.equal(calls[f"rank|w{window}"](), expected[2]))
        timers = {name: capture_batched_timing(call, 4) for name, call in calls.items()}
        samples = {name: [] for name in timers}
        rng = random.Random(0)
        for _ in range(args.rounds):
            order = list(timers)
            rng.shuffle(order)
            for name in order:
                samples[name].append(timers[name]())
        for name, values in samples.items():
            stage, route_name = name.split("|")
            ratios = sorted(v / b for v, b in zip(values, samples[stage + "|mixed"]))
            rows.append([args.tokens, experts, args.top_k, name, exact.get(route_name, True), statistics.median(values),
                         statistics.median(ratios), ratios[len(ratios) // 4], ratios[3 * len(ratios) // 4]])
            print(*rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens", "experts", "top_k", "stage|route", "exact", "us", "ratio_to_mixed", "q1", "q3"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
