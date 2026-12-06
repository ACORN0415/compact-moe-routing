"""Measure output-space reuse and fixed chunks under the same MoE tensor budget."""

import argparse
import csv
from pathlib import Path
import random
import statistics

import torch
import triton

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint, peak_bytes
from experiments.compact_moe_route.workspace_output import (
    panel_external_elements, panel_layout, plan_workspace, round_allocation, run_output_workspace,
)
from src.moe_forward import moe_forward


def time_graphs(graphs, seed, samples, replays):
    rng = random.Random(seed)
    elapsed = {key: [] for key in graphs}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(samples):
        order = list(graphs)
        rng.shuffle(order)
        for key in order:
            start.record()
            for _ in range(replays):
                graphs[key][0].replay()
            end.record()
            end.synchronize()
            elapsed[key].append(start.elapsed_time(end) * 1000 / replays)
    return {key: statistics.median(values) for key, values in elapsed.items()}


def compare(inputs, weights, budgets, candidates, samples, replays, seed, ablation, route_ablation=False,
            split_panel_ablation=False, fc2_block_n=128):
    a, ids, probs = inputs[:3]
    up, down = weights
    tokens, hidden = a.shape
    experts, intermediate, _ = down.shape
    shape = (tokens, hidden, intermediate, experts, ids.shape[1])
    donor = torch.empty_like(a) if any(policy == "donate" for policy, _, _ in candidates) else None
    references = {}
    for _, _, block_m in candidates:
        if block_m not in references:
            references[block_m] = moe_forward(
                a, up, down, ids, probs, route_kernel_sort=True, fused_swiglu=True,
                config={"BLOCK_M": block_m},
            )
    for budget in budgets:
        plans = {}
        route_modes = {"reuse_tiled_private": "tiled_private", "reuse_tiled_lent": "tiled_lent"}
        calls = {}
        panel_modes = {}
        for policy, width, block_m in candidates:
            plan = make_plan(shape, (policy, width, block_m), budget)
            plans[policy, width, block_m] = plan
            if policy == "reuse" and route_ablation:
                plans.update({(label, width, block_m): plan for label in route_modes})
            if split_panel_ablation:
                for mode in ("continuous", "split_width", "matched_external"):
                    key = (f"{policy}_{mode}", width, block_m)
                    panel_modes[key] = mode
                    plans[key] = plan
            if policy != "fixed" and ablation:
                if policy == "donate":
                    label = "donate_preserve"
                else:
                    label = "same_chunks_external" if policy == "reuse" else f"{policy}_external"
                plans[label, width, block_m] = plan_workspace(
                    *shape, width, budget, reuse=False, fixed_schedule=plan,
                )
        for key, plan in plans.items():
            def call(plan=plan, block_m=key[2], route_prepare=route_modes.get(key[0], "existing"),
                     panel_mode=panel_modes.get(key, "planned")):
                # Run the input producer again on each donated replay.
                source = donor.copy_(a) if plan.donate_input else a
                return run_output_workspace(source, ids, probs, weights, plan, block_m,
                                            donate_input=plan.donate_input, route_prepare=route_prepare,
                                            panel_mode=panel_mode, fc2_block_n=fc2_block_n)

            calls[key] = call
        graphs = {}
        peak = {}
        warm_peak = {}
        for key, call in calls.items():
            graph, out = capture(call)
            graph.replay()
            assert_bitwise_equal(out, references[key[2]])
            graphs[key] = graph, out
            warm_peak[key] = peak_bytes(call)
            # The caching allocator can give a request a slightly larger
            # existing block. Measure the requested-cap comparison from the
            # same allocator state for every candidate.
            torch.cuda.empty_cache()
            peak[key] = peak_bytes(call)
        results = time_graphs(graphs, seed, samples, replays)
        for (policy, width, block_m), plan in plans.items():
            key = (policy, width, block_m)
            chunk_sizes = [part.stop - part.start for part in plan.chunks]
            panel_mode = panel_modes.get(key, "planned")
            layouts = [panel_layout(chunk, plan, fc2_block_n, panel_mode) for chunk in plan.chunks]
            logical_widths = [sum(part[2] for part in layout) for layout in layouts]
            external = panel_external_elements(plan, layouts)
            predicted = plan.allocated_bytes - round_allocation(2 * plan.external_elements) + round_allocation(2 * external)
            yield {
                "budget_bytes": budget, "policy": policy, "panel_cols": width, "block_m": block_m,
                "seed": seed, "chunk_count": len(plan.chunks),
                "chunk_sizes": "/".join(map(str, chunk_sizes)),
                "chunk_panel_cols": "/".join(map(str, logical_widths)),
                "combine_launches": sum(triton.cdiv(hidden, cols) for cols in logical_widths),
                "fc2_block_n": fc2_block_n,
                "disjoint_panels": sum(len(layout) == 2 for layout in layouts) if panel_mode == "split_width" else 0,
                "activation_reuse_chunks": sum(part.activation_in_output for part in plan.chunks),
                "panel_reuse_chunks": sum(part.panel_in_output for part in plan.chunks),
                "external_scratch_bytes": 2 * external,
                "predicted_peak_bytes": predicted, "measured_peak_bytes": peak[key],
                "warm_peak_bytes": warm_peak[key],
                "fits_budget": max(peak[key], warm_peak[key]) <= budget,
                "gpu_us": results[key], "bitwise_equal": True,
            }


def parse_candidate(spec):
    policy, width, block_m = spec.split(":")
    adaptive = policy.startswith("adaptive") and policy[8:].isdecimal()
    if ((policy not in ("fixed", "reuse", "widen", "donate") and not adaptive)
            or int(width) <= 0 or int(block_m) not in (16, 32, 64)):
        raise ValueError(f"Unsupported candidate {spec}")
    return policy, int(width), int(block_m)


def make_plan(shape, candidate, budget):
    policy, width, _ = candidate
    penalty = int(policy[8:]) if policy.startswith("adaptive") else None
    return plan_workspace(*shape, width, budget, reuse=policy not in ("fixed", "donate"),
                          widen=policy == "widen", chunk_penalty=penalty, donate_input=policy == "donate")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budgets", type=float, nargs="+", required=True, metavar="MIB")
    parser.add_argument("--sizes", type=int, nargs="+", default=(2048,))
    parser.add_argument("--split", choices=("development", "validation"), required=True)
    parser.add_argument("--candidates", nargs="+", metavar="POLICY:PANEL_COLS:BLOCK_M")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--route-ablation", action="store_true")
    parser.add_argument("--split-panel-ablation", action="store_true")
    parser.add_argument("--fc2-block-n", type=int, choices=(64, 128), default=128)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weights, cases = capture_checkpoint(args.model, args.corpus)
    torch.cuda.empty_cache()
    hidden = next(iter(weights.values()))[1].shape[-1]
    candidates = ([parse_candidate(spec) for spec in args.candidates] if args.candidates else
                  [(mode, width, block_m) for mode in ("fixed", "reuse")
                   for width in (256, 512, hidden) for block_m in (16, 32)])
    budgets = [int(mib * 2**20) for mib in args.budgets]
    with args.output.open("w", newline="") as file:
        writer = None
        for (split, size), layers in cases.items():
            if size not in args.sizes or split != args.split:
                continue
            for layer, inputs in layers.items():
                for result in compare(inputs, weights[layer], budgets, candidates, args.samples,
                                      args.replays, args.seed, args.ablation, args.route_ablation,
                                      args.split_panel_ablation, args.fc2_block_n):
                    row = {"model": model, "split": split, "tokens": size, "layer": layer, **result}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(f"{model}: {split}, {size} tokens, layer {layer}", flush=True)


if __name__ == "__main__":
    main()
