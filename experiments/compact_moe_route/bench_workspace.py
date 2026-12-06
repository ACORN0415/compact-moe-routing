"""Compare bounded MoE workspaces using actual checkpoint inputs and weights."""

import argparse
import csv
import random
import statistics
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import capture, check_equal
from experiments.compact_moe_route.bench_checkpoint import capture_checkpoint, error, peak_bytes
from experiments.compact_moe_route.workspace_routes import prepare_windows
from experiments.compact_moe_route.workspace_slots import ordered_slots
from src.moe_forward import moe_forward, prepare_route


def run_workspace(a, ids, probs, weights, *, layout, columns=None, tokens=None, atomic=False, batched_routes=False, local_sort=False, blockm=None, slots=False, shared_up=False):
    """Run independent token ranges; optionally tile each range's down projection."""
    up, down = weights
    config = {"BLOCK_M": blockm} if blockm is not None else None

    def run(x, top_ids, top_probs, route=None):
        if route is None:
            route = prepare_route(top_ids, up.shape[0], kernel_sort=True, index_layout=layout,
                                  keep_assignments=atomic)
        return moe_forward(x, up, down, top_ids, top_probs, route=route, fused_swiglu=True,
                           fused_combine=atomic, combine_chunk_cols=columns, config=config)

    if slots and ids.shape[1] > 1:
        return ordered_slots(a, ids, probs, weights, layout, config, shared_up=shared_up)
    if tokens is None or tokens >= a.shape[0]:
        return run(a, ids, probs)
    out = torch.empty_like(a)
    routes = (prepare_windows(ids, up.shape[0], tokens, layout, local_sort=local_sort)
              if batched_routes else None)
    for window, start in enumerate(range(0, a.shape[0], tokens)):
        end = min(start + tokens, a.shape[0])
        route = routes[window] if routes is not None else None
        out[start:end].copy_(run(a[start:end], ids[start:end], probs[start:end], route))
    return out


def candidate_options(name):
    if name in ("ordered", "atomic", "slots", "slots-m32", "slots-shared-up"):
        return {"atomic": name == "atomic", "slots": name.startswith("slots"),
                "blockm": 32 if name == "slots-m32" else None, "shared_up": name == "slots-shared-up"}
    options = {}
    for part in name.split("+"):
        axis, value = part.split("-")
        if axis not in ("columns", "tokens", "windows", "local", "blockm") or int(value) < 1 or axis in options:
            raise ValueError(f"Invalid candidate {name}")
        options[axis] = int(value)
    if options.get("blockm", 64) not in (16, 32, 64):
        raise ValueError("Expected BLOCK_M of 16, 32 or 64")
    axes = options.keys() & {"tokens", "windows", "local"}
    if len(axes) > 1:
        raise ValueError("Select one token window method")
    for axis in axes - {"tokens"}:
        options["tokens"] = options.pop(axis)
        options["batched_routes"] = True
        options["local_sort"] = axis == "local"
    return options


def time_calls(graphs, seed):
    rng = random.Random(seed)
    times = {name: [] for name in graphs}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(7):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            start.record()
            for _ in range(16):
                graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / 16)
    return {name: statistics.median(values) for name, values in times.items()}


def compare(inputs, weights, methods, layouts, seed):
    a, ids, probs = inputs[:3]
    a, ids, probs = a.clone(), ids.clone(), probs.clone()
    keys = [(method, layout) for method in methods for layout in layouts]
    configs = {method: candidate_options(method) for method in methods}
    reference = run_workspace(a, ids, probs, weights, layout="int32")
    assert torch.isfinite(reference).all()
    results = {}
    graphs = {}
    for method, layout in keys:
        def call():
            return run_workspace(a, ids, probs, weights, layout=layout, **configs[method])

        graph, output = capture(call)
        graph.replay()
        graph.replay()
        exact = torch.equal(output.view(torch.int16), reference.view(torch.int16))
        max_abs, rel_l2 = error(output, reference)
        if max_abs > 0.02 and rel_l2 > 0.002:
            raise AssertionError(f"{method}/{layout}: error {max_abs}, relative L2 {rel_l2}")
        graphs[method, layout] = graph
        results[method, layout] = {
            "method": method, "layout": layout, "peak_extra_bytes": peak_bytes(call),
            "bitwise_equal": exact, "max_abs": max_abs, "relative_l2": rel_l2,
        }
    for key, gpu_us in time_calls(graphs, seed).items():
        yield {**results[key], "gpu_us": gpu_us}


def compare_prepare(ids, experts, sizes, seed):
    graphs = {}
    results = {}
    shapes = {}
    ids_cpu = ids.cpu()
    full_counts = torch.bincount(ids_cpu.flatten(), minlength=experts)
    for size in sizes:
        if size >= ids.shape[0]:
            raise ValueError("Route-only window must be smaller than the input")

        def individual():
            return tuple(prepare_route(tile, experts, kernel_sort=True, index_layout="mixed")
                         for tile in ids.split(size))

        reference = individual()
        counts = torch.stack([torch.bincount(window.flatten(), minlength=experts)
                              for window in ids_cpu.split(size)])
        shapes[size] = {
            "active_expert_windows": int((counts > 0).sum()),
            "full_active_experts": int((full_counts > 0).sum()),
            "window_m64_tiles": int(((counts + 63) // 64).sum()),
            "full_m64_tiles": int(((full_counts + 63) // 64).sum()),
        }
        calls = {
            "individual": individual,
            "global": lambda: prepare_windows(ids, experts, size, "mixed"),
            "block": lambda: prepare_windows(ids, experts, size, "mixed", local_sort=True),
        }
        for method, call in calls.items():
            graph, routes = capture(call)
            graph.replay()
            for expected, actual in zip(reference, routes, strict=True):
                check_equal(expected, actual)
            key = (size, method)
            graphs[key] = graph
            results[key] = peak_bytes(call)
    for (size, method), gpu_us in time_calls(graphs, seed).items():
        yield {"window_tokens": size, "method": method, "layout": "mixed",
               "peak_extra_bytes": results[size, method], "route_values_equal": True, "gpu_us": gpu_us,
               **shapes[size]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=(512, 2048))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--methods", nargs="+")
    mode.add_argument("--route-only", type=int, nargs="+", metavar="WINDOW_TOKENS")
    parser.add_argument("--layouts", nargs="+", choices=("mixed", "int32"), default=("mixed",))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weights, cases = capture_checkpoint(args.model, args.corpus)
    torch.cuda.empty_cache()
    with args.output.open("w", newline="") as file:
        writer = None
        for (split, size), layers in cases.items():
            if size not in args.sizes:
                continue
            for layer, tensors in layers.items():
                samples = (compare_prepare(tensors[1], weights[layer][0].shape[0], args.route_only, args.seed)
                           if args.route_only else compare(tensors, weights[layer], args.methods, args.layouts,
                                                           args.seed))
                for measured in samples:
                    row = {"model": model, "split": split, "tokens": size, "layer": layer, **measured}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(f"{model}: {split}, {size} tokens, layer {layer}", flush=True)


if __name__ == "__main__":
    main()
