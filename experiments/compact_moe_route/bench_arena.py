"""Compare output-backed workspace with matched waves and fixed microbatches."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route.assignment_order import assignment_forward
from experiments.compact_moe_route.bench import capture, time_graphs
from experiments.compact_moe_route.bench_checkpoint import (
    assert_bitwise_equal, capture_checkpoint, error as output_error, peak_bytes,
)
from experiments.compact_moe_route.output_arena import arena_forward, plan_waves, prepare_wave_geometry
from granite_prepare import benchmark_provenance


def study(weights, cases, modes, seed, event_batches, replays):
    up, down = weights
    a, ids, probs = (tensor.clone() for tensor in cases["development"][:3])

    if any(method.startswith("vllm-") for method in modes):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        ids = ids.int()
        probs = probs.float()
    geometries = {}
    for method in modes:
        if method.startswith(("phasepack-", "hybridpack-")):
            layout, size, *panel = method.split("-")
            geometries[method] = prepare_wave_geometry(
                ids, a.shape[1], down.shape[1], int(size),
                panel_width=int(panel[0]) if panel else None, phase=layout == "phasepack")

    def run(method):
        if method == "full":
            return assignment_forward(a, up, down, ids, probs)
        if method == "panel":
            return assignment_forward(a, up, down, ids, probs, panel_width=256)
        layout, size, *panel = method.split("-")
        if layout == "vllm":
            width = int(size)
            out = torch.empty_like(a)
            for start in range(0, a.shape[0], width):
                rows = slice(start, start + width)
                out[rows].copy_(fused_experts(a[rows], up.transpose(1, 2), down.transpose(1, 2),
                                             probs[rows], ids[rows]))
            return out
        return arena_forward(a, up, down, ids, probs, layout=layout, tail=int(size),
                             panel_width=int(panel[0]) if panel else None, geometry=geometries.get(method))

    graphs = {method: capture(partial(run, method)) for method in modes}
    for split, (activation, routed_ids, probabilities, _) in cases.items():
        a.copy_(activation)
        ids.copy_(routed_ids)
        probs.copy_(probabilities)
        for graph, _ in graphs.values():
            graph.replay()
        expected = graphs["full"][1]
        errors = {}
        for method, (_, output) in graphs.items():
            if method.startswith("vllm-"):
                max_abs, relative_l2 = output_error(output, expected)
                if relative_l2 > 0.005:
                    raise AssertionError(f"vLLM relative L2 error {relative_l2} exceeds 0.005")
                errors[method] = max_abs, relative_l2
            else:
                assert_bitwise_equal(output, expected)
                errors[method] = 0.0, 0.0
        peaks = {method: peak_bytes(lambda: run(method)) for method in modes}
        timings = time_graphs({method: graph for method, (graph, _) in graphs.items()}, seed,
                              batches=event_batches, replays=replays)
        for method in modes:
            waves = ()
            if method not in ("full", "panel"):
                layout, size, *panel = method.split("-")
                waves = plan_waves(a.shape[0], a.shape[1], up.shape[2] // 2, ids.shape[1],
                                   tail=int(size), fixed=layout in ("fixed", "vllm"),
                                   panel_width=int(panel[0]) if panel else None,
                                   hybrid=layout in ("hybrid", "hybridext", "hybridpack", "phase", "phaseext", "phasepack"),
                                   phase=layout in ("phase", "phaseext", "phasepack"))
            yield dict(split=split, tokens=a.shape[0], method=method, memory_bytes=peaks[method],
                       gpu_us=timings[method], waves=len(waves),
                       borrowed_waves=sum(wave.borrowed for wave in waves) if waves and layout in ("borrow", "hybrid", "hybridpack", "phase", "phasepack") else 0,
                       bitwise_equal=not method.startswith("vllm-"),
                       max_abs_vs_full=errors[method][0], relative_l2_vs_full=errors[method][1])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(512, 2048))
    parser.add_argument("--windows", type=int, nargs=2, default=(49152, 53248))
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--modes", nargs="+", default=("panel", "borrow-16", "borrow-32", "external-16",
                                                      "external-32", "fixed-16", "fixed-32", "fixed-64", "fixed-128"))
    parser.add_argument("--event-batches", type=int, default=7)
    parser.add_argument("--replays", type=int, default=10)
    args = parser.parse_args()
    if (min(args.tokens) < 1 or min(args.windows) < 0 or
            abs(args.windows[0] - args.windows[1]) < max(args.tokens) or
            min(args.event_batches, args.replays) < 1):
        parser.error("Expected positive counts and two nonoverlapping corpus windows")
    modes = tuple(dict.fromkeys(("full", *args.modes)))
    windows = dict(zip(("development", "validation"), args.windows, strict=True))
    torch.backends.cuda.matmul.allow_tf32 = False
    model_type, weights, batches = capture_checkpoint(args.model, args.corpus, windows, tuple(args.tokens))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    provenance = benchmark_provenance(args.model, args.corpus)
    provenance.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, model_type=model_type,
                      windows=windows, tokens=args.tokens, seed=args.seed, methods=modes,
                      event_batches=args.event_batches, replays_per_batch=args.replays)
    if any(method.startswith("vllm-") for method in modes):
        import vllm

        provenance["vllm"] = vllm.__version__
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    with args.output.open("w", newline="") as file:
        writer = None
        for size in args.tokens:
            for layer, pair in weights.items():
                cases = {split: batches[split, size][layer] for split in windows}
                for record in study(pair, cases, modes, args.seed, args.event_batches, args.replays):
                    row = dict(layer=layer, **record)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys(), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(size, layer, flush=True)


if __name__ == "__main__":
    main()
