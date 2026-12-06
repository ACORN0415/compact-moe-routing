"""Measure paired checkpoint stages with an identical-code control."""

import argparse
import csv
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing, checkpoint_layouts, maps
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, prepare_checkpoints


def desktop_sample():
    fields = "utilization.gpu,utilization.decoder,utilization.encoder,clocks.sm,temperature.gpu"
    row = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", str(torch.cuda.current_device())],
        text=True,
    )
    return tuple(value.strip() for value in row.split(","))


def compare(ids, experts, budget, rounds, repeats, *, grouped=False, stage="prepare", hidden=1024):
    layouts = dict(checkpoint_layouts(experts, (), exchange_patch_divisors=(16,), byte_anchor_budget_eighths=(budget,),
                                      tail_anchor_budget_eighths=(budget,), grouped_anchor_budget_eighths=(budget,),
                                      tokens=len(ids)))
    base, candidate = ("tail", "grouped") if grouped else ("byte", "tail")
    preparations = {method: partial(prepare_checkpoints, ids, experts, **layouts[f"exchange_d16_{method}_{budget}of8"])
                    for method in (base, candidate)}
    if stage == "prepare":
        calls = preparations
    else:
        routes = {method: prepare() for method, prepare in preparations.items()}
        if stage == "combine":
            rng = torch.Generator(device=ids.device).manual_seed(17)
            source = torch.randn((ids.numel(), hidden), device=ids.device, dtype=torch.float16, generator=rng)
            probs = torch.full(ids.shape, 1 / ids.shape[1], device=ids.device, dtype=torch.float16)
            calls = {method: partial(combine_checkpoints, source, ids, probs, route) for method, route in routes.items()}
        else:
            calls = {method: maps(ids, route)[int(stage == "rank")] for method, route in routes.items()}
    calls[f"{base}_control"] = calls[base]
    graphs = {method: capture_batched_timing(call, repeats) for method, call in calls.items()}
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
    parser.add_argument("--grouped", action="store_true", help="Compare grouped anchors against the tail layout")
    parser.add_argument("--stage", choices=("prepare", "select", "rank", "combine"), default="prepare")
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
                     "round", "position", "method", f"{args.stage}_us", *telemetry))
    for model, sample, offset, layer, array, experts in cases:
        ids = torch.as_tensor(array.copy(), device="cuda", dtype=torch.int32)
        for row in compare(ids, experts, args.budget, args.rounds, args.repeats, grouped=args.grouped,
                           stage=args.stage, hidden=2048 if model == "qwen" else 1024):
            writer.writerow((model, sample, offset, layer, len(ids), experts, args.budget, args.repeats, *row))


if __name__ == "__main__":
    main()
