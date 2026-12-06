"""Measure paired checkpoint preparation with an identical-code control."""

import argparse
import csv
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing, checkpoint_layouts
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases
from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints


def desktop_sample():
    fields = "utilization.gpu,utilization.decoder,utilization.encoder,clocks.sm,temperature.gpu"
    row = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", str(torch.cuda.current_device())],
        text=True,
    )
    return tuple(value.strip() for value in row.split(","))


def compare(ids, experts, budget, rounds, repeats):
    layouts = dict(checkpoint_layouts(experts, (), exchange_patch_divisors=(16,), byte_anchor_budget_eighths=(budget,),
                                      tail_anchor_budget_eighths=(budget,), tokens=len(ids)))
    base = partial(prepare_checkpoints, ids, experts, **layouts[f"exchange_d16_byte_{budget}of8"])
    tail = partial(prepare_checkpoints, ids, experts, **layouts[f"exchange_d16_tail_{budget}of8"])
    graphs = {method: capture_batched_timing(call, repeats)
              for method, call in (("byte", base), ("tail", tail), ("byte_control", base))}
    for replay in graphs.values():
        replay()
    order = tuple(graphs)
    for index in range(rounds):
        start = index % len(order)
        half = order[start:] + order[:start]
        before = desktop_sample()
        samples = [(method, graphs[method]()) for method in half + half[::-1]]
        after = desktop_sample()
        for position, (method, elapsed_us) in enumerate(samples):
            yield index, position, method, f"{elapsed_us:.6f}", *before, *after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--budget", type=int, choices=(5, 6, 7), default=5)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    if args.rounds < 3 or args.rounds % 3 or args.repeats <= 0:
        parser.error("--rounds must be a positive multiple of 3 and --repeats must be positive")
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    if args.synthetic:
        cases.extend(count_sample_density_cases())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    telemetry = [f"{label}_{metric}" for label in ("before", "after")
                 for metric in ("gpu_pct", "decoder_pct", "encoder_pct", "sm_mhz", "temp_c")]
    writer.writerow(("model", "sample", "offset", "layer", "tokens", "experts", "budget_eighths", "repeats",
                     "round", "position", "method", "prepare_us", *telemetry))
    for model, sample, offset, layer, array, experts in cases:
        ids = torch.as_tensor(array.copy(), device="cuda", dtype=torch.int32)
        for row in compare(ids, experts, args.budget, args.rounds, args.repeats):
            writer.writerow((model, sample, offset, layer, len(ids), experts, args.budget, args.repeats, *row))


if __name__ == "__main__":
    main()
