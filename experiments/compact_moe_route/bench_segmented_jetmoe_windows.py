"""Checkpoint window size on the real JetMoE routes (8 experts, top-2, bfloat16 probabilities).

Each captured batch is prepared with 512-, 1,024- and 2,048-token windows
and compared with mixed arrays in the same paired rounds: bytes, prepare,
FC1 map, rank map and combine. Every variant must be exact.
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
from moe_forward import combine, prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jetmoe", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--windows", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    rows = []
    for item in torch.load(args.jetmoe, map_location="cpu"):
        if item["tokens"] < 2048:
            continue
        ids, probs, experts = item["ids"].cuda().contiguous(), item["probabilities"].cuda().contiguous(), item["experts"]
        g = torch.Generator(device="cuda").manual_seed(17)
        source = torch.randn(ids.numel(), args.hidden, device="cuda", dtype=probs.dtype, generator=g)
        expected = stable_maps(ids, experts)
        mixed = prepare_route(ids, experts, index_layout="mixed", kernel_sort=True)
        reference = combine(source, mixed.inverse, probs, token_tiles=True)
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        select, rank = maps(ids, mixed)
        stages = {"prepare": {"mixed_arrays": partial(prepare_route, ids, experts, index_layout="mixed", kernel_sort=True)},
                  "fc1": {"mixed_arrays": select}, "rank": {"mixed_arrays": rank},
                  "combine": {"mixed_arrays": partial(combine, source, mixed.inverse, probs, token_tiles=True)}}
        info = {"mixed_arrays": (sum(t.nbytes for t in mixed if isinstance(t, torch.Tensor)), True)}
        for window in args.windows:
            name = f"checkpoint_w{window}"
            route = seg.prepare(ids, experts, window_tokens=window)
            stages["prepare"][name] = partial(seg.prepare, ids, experts, window_tokens=window)
            stages["fc1"][name] = partial(seg.expand, ids, route, out, expert_order=True)
            stages["rank"][name] = partial(seg.expand, ids, route, out, expert_order=False)
            stages["combine"][name] = partial(seg.combine, source, ids, probs, route)
            info[name] = (seg.resident_bytes(route), bool(
                torch.equal(route.offsets, expected[0]) and torch.equal(stages["fc1"][name](), expected[1])
                and torch.equal(stages["rank"][name](), expected[2])
                and torch.equal(stages["combine"][name]().view(torch.int16), reference.view(torch.int16))))
        for calls in stages.values():
            calls["mixed_arrays#control"] = calls["mixed_arrays"]
        info["mixed_arrays#control"] = info["mixed_arrays"]
        timing = {}
        for seed, (stage, calls) in enumerate(stages.items()):
            timers = {name: capture_batched_timing(call, 16) for name, call in calls.items()}
            samples = {name: [] for name in timers}
            rng = random.Random(seed)
            for _ in range(args.rounds):
                order = list(timers)
                rng.shuffle(order)
                for name in order:
                    samples[name].append(timers[name]())
            for name, values in samples.items():
                ratios = [v / b for v, b in zip(values, samples["mixed_arrays"])]
                timing[stage, name] = (statistics.median(values), statistics.median(ratios))
        for name, (size, exact) in info.items():
            row = dict(split=item["split"], tokens=item["tokens"], experts=experts, top_k=ids.shape[1], method=name,
                       resident_bytes=size, exact=exact)
            for stage in stages:
                row[f"{stage}_us"], row[f"{stage}_ratio"] = timing[stage, name]
            rows.append(row)
            print(row, flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(not r["exact"] for r in rows))


if __name__ == "__main__":
    main()
