"""Find contiguous budgeted windows with an offline exact route-count oracle."""

import argparse
import csv
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint, peak_bytes
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.workspace_output import Chunk, Schedule, placements, plan_workspace, round_allocation, run_output_workspace
from src.moe_forward import moe_forward


def candidates(plan, budget, grid):
    tokens, hidden, intermediate, _, fanout = plan.shape
    width = plan.panel_cols
    fixed = plan.allocated_bytes - round_allocation(plan.external_elements * 2)
    limit = (budget - fixed) // 512 * 256
    maximum = min(tokens, 4096 // fanout)
    edges = []
    for first in range(tokens):
        lo, hi = 1, min(maximum, tokens - first)
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if placements(first, middle, tokens, hidden, intermediate, fanout, width, True)[0] <= limit:
                lo = middle
            else:
                hi = middle - 1
        counts = np.array(sorted(set(range(grid, lo + 1, grid)) | {lo}), dtype=np.int32)
        edges.append(counts)
    return edges


def prefix_counts(ids, experts):
    tokens, fanout = ids.shape
    hist = np.zeros((tokens + 1, experts), dtype=np.int32)
    np.add.at(hist, (np.repeat(np.arange(1, tokens + 1), fanout), ids.ravel()), 1)
    return np.cumsum(hist, axis=0, dtype=np.int32)


def active_tiles(counts, block_m):
    return ((counts + block_m - 1) // block_m).sum(axis=-1)


def mean_tiles(prefixes, block_m, maximum):
    result = np.ones(maximum + 1)
    for count in range(1, maximum + 1):
        result[count] = np.mean([active_tiles(prefix[count:] - prefix[:-count], block_m).mean()
                                 for prefix in prefixes])
    return result


def calibrate(path, width, model, hidden, intermediate, experts, fanout, block_m):
    rows = []
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["model"] != model or int(r["panel_cols"]) != width:
                continue
            if (int(r["hidden"]), int(r["intermediate"]), int(r["experts"]), int(r["top_k"]), int(r["block_m"])) != (
                hidden, intermediate, experts, fanout, block_m
            ):
                raise ValueError("The calibrated layer geometry does not match the run")
            rows.append((int(r["count"]), float(r["gpu_us"])))
    if not rows:
        raise ValueError("Missing development timings for the panel")
    sizes, timings = zip(*sorted(rows), strict=True)
    return lambda count: np.interp(count, sizes, timings)


def optimize(original, edges, geometry, active, expected, penalty):
    """Price routing deviations while keeping panel width, cap and launch count fixed."""
    tokens, hidden, intermediate, _, fanout = original.shape
    width = original.panel_cols
    levels = len(original.chunks)
    scores = np.full((levels + 1, tokens + 1), np.inf)
    parents = np.zeros((levels + 1, tokens), dtype=np.int32)
    scores[0, tokens] = 0
    costs = active if penalty is None else [geometry(n) * (1.0 + penalty * (actual / expected[n] - 1.0))
                                            for n, actual in zip(edges, active, strict=True)]
    for level in range(1, levels + 1):
        for first, count in enumerate(edges):
            values = costs[first] + scores[level - 1, first + count]
            k = np.argmin(values)
            scores[level, first] = values[k]
            parents[level, first] = count[k]
    if not np.isfinite(scores[levels, 0]):
        raise ValueError("The candidate graph did not retain a feasible baseline")
    external, first = 0, 0
    chunks = []
    for level in range(levels, 0, -1):
        count = int(parents[level, first])
        needed, in_act, in_panel = placements(first, count, tokens, hidden, intermediate, fanout, width, True)
        stop = first + count
        chunks.append(Chunk(first, stop, in_act, in_panel, width))
        external = max(external, needed)
        first = stop
    assert first == tokens
    total = original.allocated_bytes - round_allocation(2 * original.external_elements) + round_allocation(2 * external)
    return Schedule(original.shape, tuple(chunks), width, external, total)


def compare(geometry, block_m, original, edges, expected_tiles, inputs, weights, layer):
    prefix = {split: prefix_counts(case[1].cpu().numpy(), original.shape[3]) for split, case in inputs.items()}
    active = {split: [active_tiles(counts[first + edge] - counts[first], block_m) for first, edge in enumerate(edges)]
              for split, counts in prefix.items()}
    plans = {"greedy": original}
    planning_ms = {}
    for mode, split, penalty in (("geometry", "development", 0), ("oracle_dev", "development", 0.5),
                                 ("oracle_held", "validation", 0.5), ("tiles_dev", "development", None),
                                 ("tiles_held", "validation", None)):
        begin = perf_counter()
        plans[mode] = optimize(original, edges, geometry, active[split], expected_tiles, penalty)
        planning_ms[mode] = (perf_counter() - begin) * 1000
    a, ids, probs = [t.clone() for t in inputs["development"][:3]]
    up, down = weights

    def call(plan):
        return run_output_workspace(a, ids, probs, weights, plan, block_m)

    graph_modes = (*plans, "geometry_repeat")
    graphs = {mode: capture(lambda mode=mode: call(plans[mode.removesuffix("_repeat")])) for mode in graph_modes}
    for replay, split in enumerate(("development", "validation", "development")):
        for dest, source in zip((a, ids, probs), inputs[split][:3], strict=True):
            dest.copy_(source)
        reference = moe_forward(a, up, down, ids, probs, fused_swiglu=True, route_kernel_sort=True,
                                config={"BLOCK_M": block_m})
        for graph, tensor in graphs.values():
            graph.replay()
            assert_bitwise_equal(tensor, reference)
        if replay == 2:
            continue
        timings = time_graphs(graphs, 977 + layer, 15, 8)
        counts = prefix[split]
        for mode, elapsed in timings.items():
            plan = plans[mode.removesuffix("_repeat")]
            torch.cuda.empty_cache()
            measured = peak_bytes(lambda: call(plan))
            sizes = [chunk.stop - chunk.start for chunk in plan.chunks]
            yield dict(layer=layer, split=split, mode=mode, chunks="|".join(map(str, sizes)),
                       fc1_launches=len(sizes), panel_cols=plan.panel_cols,
                       combine_launches=len(sizes) * ceil(a.shape[1] / plan.panel_cols),
                       active_row_tiles=int(sum(active_tiles(counts[c.stop] - counts[c.start], block_m) for c in plan.chunks)),
                       launched_row_slots=sum(plan.shape[3] + size * plan.shape[4] // block_m for size in sizes),
                       estimated_peak_bytes=plan.allocated_bytes, measured_peak_bytes=measured,
                       geometry_cost_us=float(geometry(sizes).sum()), gpu_us=elapsed,
                       cpu_planning_ms=planning_ms.get(mode), fp16_output_exact=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--panel-cols", type=int, required=True)
    parser.add_argument("--grid", type=int, default=16)
    args = parser.parse_args()
    if args.grid < 1:
        parser.error("Select a positive boundary grid")
    model, weights, captures = capture_checkpoint(args.model, args.corpus)
    _, down = next(iter(weights.values()))
    experts, intermediate, hidden = down.shape
    tokens, fanout = captures["development", 2048][0][1].shape
    block_m = 16
    budget = int(args.budget * 2**20)
    geometry = calibrate(args.calibration, args.panel_cols, model, hidden, intermediate, experts, fanout, block_m)
    original = plan_workspace(tokens, hidden, intermediate, experts, fanout, args.panel_cols, budget, reuse=True)
    edges = candidates(original, budget, args.grid)
    prefixes = [prefix_counts(captures["development", tokens][layer][1].cpu().numpy(), experts) for layer in weights]
    expected = mean_tiles(prefixes, block_m, min(tokens, 4096 // fanout))
    rows = []
    for layer, weights_for_layer in weights.items():
        inputs = {split: captures[split, tokens][layer] for split in ("development", "validation")}
        for row in compare(geometry, block_m, original, edges, expected, inputs, weights_for_layer, layer):
            rows.append(dict(model=model, tokens=tokens, cap_bytes=budget, block_m=block_m, **row))
        print(model, layer, "fixed-call schedules exact", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
