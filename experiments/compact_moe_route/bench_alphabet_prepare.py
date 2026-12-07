"""Paired preparation time of the alphabet probability-order route: separate passes against the fused pass.

Methods are shuffled inside each round. The ratio is per round against the
separate passes; a second copy of the separate passes is the control. The
checkpoint route with UInt8 IDs is the floor (it stores no sets).
"""

import argparse
import csv
import random
import statistics
import sys
from pathlib import Path

import torch

from experiments.compact_moe_route import prob_order_route
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing
from experiments.compact_moe_route.check_prob_order import cases
from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--jetmoe", type=Path)
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    writer = None
    seen = set()
    for model, sample, kind, ids, probs, experts, _ in cases(args.qwen, args.granite, args.jetmoe):
        key = (model, len(ids), experts)
        if key in seen or kind not in ("real", "softmax") or len(ids) < 512:
            continue
        seen.add(key)
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        narrow = ids.to(torch.uint8)

        def prepare(fused, tie_bits):
            return lambda: prob_order_route.prepare_prob_order_route(ids, probs, experts, tie_bits=tie_bits,
                                                                     fused_alphabet=fused)

        calls = {"separate": prepare(False, True), "separate#control": prepare(False, True),
                 "fused": prepare(True, True), "fused_no_tie_bits": prepare(True, False),
                 "checkpoint_uint8": lambda: prepare_checkpoints(narrow, experts, window_tokens=512)}
        timers = {name: capture_batched_timing(call, 8) for name, call in calls.items()}
        samples = {name: [] for name in timers}
        rng = random.Random(5)
        for _ in range(args.rounds):
            order = list(timers)
            rng.shuffle(order)
            for name in order:
                samples[name].append(timers[name]())
        for name, values in samples.items():
            ratios = sorted(v / b for v, b in zip(values, samples["separate"]))
            row = dict(model=model, sample=sample, tokens=len(ids), experts=experts, top_k=ids.shape[1], method=name,
                       prepare_us=statistics.median(values), ratio=statistics.median(ratios),
                       q1=ratios[len(ratios) // 4], q3=ratios[3 * len(ratios) // 4])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
