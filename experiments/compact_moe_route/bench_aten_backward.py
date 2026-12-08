"""Forward plus backward of one MoE layer: stock sort maps against the fork's checkpoint ops.

Same real-weight cases and methods as bench_aten_layer.py, with autograd on.
The layer input and the router probabilities require gradients; the loss is
the sum of the layer output. Reported per case: paired forward+backward
times, the peak allocation of one step above inputs and weights, and how far
each method's gradients are from the sorted_maps_gather ones.
"""

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_aten_layer import methods, real_cases, telemetry


def step(call, x, probs):
    x.grad = probs.grad = None
    out, _ = call()
    out.float().sum().backward()
    return x.grad, probs.grad


def timed(run, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--real-granite", type=Path, required=True)
    parser.add_argument("--real-qwen", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=2048, help="skip larger cases (autograd keeps activations)")
    args = parser.parse_args()
    rows = []
    for model, sample, ids, probs, experts, x, gate_up, down in real_cases(args):
        if ids.shape[0] > args.max_tokens:
            continue
        ids = ids.cuda().contiguous()
        probs = probs.cuda().float().contiguous().requires_grad_()
        x = x.cuda().to(torch.bfloat16).contiguous().requires_grad_()
        gate_up, down = (t.cuda().to(torch.bfloat16).contiguous() for t in (gate_up, down))
        calls = methods(x, ids, probs, gate_up, down, experts, args.window)
        calls = {name: calls[name] for name in ("sorted_maps_gather", "sorted_maps_scatter", "aten_checkpoint")}
        runs = {name: (lambda call=call: step(call, x, probs)) for name, call in calls.items()}
        for run in runs.values():
            run()
        expected = [g.clone() for g in runs["sorted_maps_gather"]()]
        samples = {name: [] for name in runs}
        order = list(runs)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                samples[name].append(timed(runs[name], args.repeats))
        end = telemetry()
        base = samples["sorted_maps_gather"]
        for name, run in runs.items():
            x.grad = probs.grad = None
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            dx, dp = run()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - before
            ratios = [a / b for a, b in zip(samples[name], base)]
            rows.append(dict(
                model=model, sample=sample, tokens=ids.shape[0], experts=experts, top_k=ids.shape[1],
                hidden=x.shape[1], method=name, step_us=statistics.median(samples[name]),
                step_ratio=statistics.median(ratios), step_q1=statistics.quantiles(ratios, n=4)[0],
                step_q3=statistics.quantiles(ratios, n=4)[2], step_peak_bytes=peak,
                input_grad_max_abs_diff=float((dx.float() - expected[0].float()).abs().max()),
                input_grad_max_abs=float(expected[0].float().abs().max()),
                probs_grad_max_rel_diff=float(((dp - expected[1]).abs() / expected[1].abs().clamp_min(1e-6)).max()),
                gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
        del x, probs, gate_up, down, calls, runs, expected
        torch.cuda.empty_cache()
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
