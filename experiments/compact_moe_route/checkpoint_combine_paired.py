"""Paired ordered-combine timing of the checkpoint route against the controls.

Section 23 could not resolve Qwen combine differences under external load.
This run shuffles all methods inside each round, uses many rounds, and
reports each method's per-round ratio to mixed arrays, so slow drift cancels.
A second copy of mixed arrays is the same-code control. Outputs are checked
bitwise against the stable-sort combine before timing.
"""

import argparse
import csv
import json
import random
import statistics
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.compact_moe_route.bench_checkpoint_route import preparations, stable_maps
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints
from experiments.compact_moe_route.id_entropy import load_granite
from moe_forward import combine


def cases(qwen, granite, qwen_tokens):
    layers = np.asarray([json.loads(line)["layers"] for line in qwen.read_text().splitlines()])
    for tokens in qwen_tokens:
        for layer in (0, 19, 39):
            yield "qwen", f"layer{layer}", layers[64:64 + tokens, layer], 256, 2048
    for model, layer, split, ids, experts in load_granite(granite):
        if layer in (0, 11, 23):
            yield "granite", f"{split}{layer}", ids.numpy(), experts, 1024


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("granite_route", type=Path)
    parser.add_argument("--qwen-tokens", type=int, nargs="+", default=(2048, 4096, 12288))
    parser.add_argument("--rounds", type=int, default=41)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    writer = None
    for model, sample, array, experts, hidden in cases(args.qwen_trace, args.granite_route, args.qwen_tokens):
        ids = torch.as_tensor(np.ascontiguousarray(array), device="cuda", dtype=torch.int32)
        rng = torch.Generator(device="cuda").manual_seed(17)
        values = torch.randn((ids.numel(), hidden), device="cuda", dtype=torch.float16, generator=rng)
        probs = torch.rand(ids.shape, device="cuda", dtype=torch.float16, generator=rng)
        expected = combine(values, stable_maps(ids, experts)[2], probs, token_tiles=True)
        prepared = {name: prepare() for name, prepare in preparations(ids, experts, (128, 512)).items()}
        calls = {}
        for label in ("mixed_arrays", "mixed_arrays#control"):
            calls[label] = partial(combine, values, prepared["mixed_arrays"].inverse, probs, token_tiles=True)
        for name in ("cutoff_rounded", "cutoff_ef16"):
            route = prepared[name]
            calls[name] = partial(combine_bitmap, values, ids if route.uses_router_ids else None, probs, route,
                                  schedule="parallel_ranks")
        for window in (128, 512):
            route = prepared[f"checkpoint_{window}"]
            calls[f"checkpoint_fused_{window}"] = partial(combine_checkpoints, values, ids, probs, route)
            ranks = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")

            def staged(route=route, ranks=ranks):
                expand_checkpoints(ids, route, ranks, expert_order=False, tile_tokens="auto")
                return combine(values, ranks, probs, token_tiles=True)

            calls[f"checkpoint_staged_auto_{window}"] = staged
        for call in calls.values():
            torch.testing.assert_close(call().view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
        timers = {name: capture_batched_timing(call, args.repeats) for name, call in calls.items()}
        samples = {name: [] for name in timers}
        order_rng = random.Random(59)
        for _ in range(args.rounds):
            order = list(timers)
            order_rng.shuffle(order)
            for name in order:
                samples[name].append(timers[name]())
        base = samples["mixed_arrays"]
        for name, values_us in samples.items():
            ratios = sorted(v / b for v, b in zip(values_us, base))
            row = dict(model=model, sample=sample, tokens=ids.shape[0], experts=experts, hidden=hidden, method=name,
                       bitwise_equal=True, rounds=args.rounds, median_us=statistics.median(values_us),
                       ratio_median=statistics.median(ratios), ratio_q1=ratios[len(ratios) // 4],
                       ratio_q3=ratios[3 * len(ratios) // 4])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
