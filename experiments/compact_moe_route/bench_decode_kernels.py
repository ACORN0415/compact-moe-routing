"""Measure tiny-batch expert kernels using captured inputs from real decoding."""

import argparse
from itertools import permutations
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.bench_decode_workspace import DecodeExperts, decode_expert, load_inputs, prefill, prompt_batch
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from src.moe_forward import prepare_route


OFFSETS = {"validation": 38912, "unseen": 43008}


def collect(model, sequence, path):
    path.choice = None
    first, cache = prefill(model, sequence)
    name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model.config.model_type]
    indices = (0, len(model.model.layers) // 2, len(model.model.layers) - 1)
    inputs = {}
    weights = {}
    handles = []

    def recorder(layer):
        def capture_input(_module, values):
            inputs[layer] = tuple(value.contiguous() for value in values)
        return capture_input

    for layer in indices:
        module = getattr(model.model.layers[layer], name).experts
        weights[layer] = module.gate_up_proj.transpose(1, 2), module.down_proj.transpose(1, 2)
        handles.append(module.register_forward_pre_hook(recorder(layer)))
    try:
        model(first, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return inputs, weights


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=491)
    parser.add_argument("--stage-dispatch", action="store_true")
    parser.add_argument("--offsets", type=int, nargs=2, default=tuple(OFFSETS.values()))
    parser.add_argument("--block-m", type=int, choices=(16, 32, 64), default=16)
    args = parser.parse_args()
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < 2048:
        parser.error("Use two disjoint prompt groups")
    offsets = dict(zip(OFFSETS, args.offsets, strict=True))
    model, ids = load_inputs(args.model, args.corpus, max(args.offsets) + 2048)
    path = DecodeExperts(model)
    rows = []
    for batch, prompt in ((1, 512), (4, 512), (8, 256)):
        for split, offset in offsets.items():
            inputs, weights = collect(model, prompt_batch(ids, offset, prompt, batch), path)
            for layer, tensors in inputs.items():
                slots = ("direct_slots", "expert_scan", "first_slot")
                methods = ("preserve", *slots)
                if args.stage_dispatch:
                    methods += tuple(f"{up}+{down}" for up, down in permutations(slots, 2))
                _, expert_ids, _ = tensors
                expert_count = weights[layer][1].shape[0]
                counts = expert_ids.cpu().flatten().bincount(minlength=expert_count)
                active = int(torch.count_nonzero(counts))
                route = prepare_route(expert_ids, expert_count, kernel_sort=True, index_layout="mixed")
                materialized_bytes = sum(t.nbytes for t in (route.tokens, route.offsets, route.inverse))
                del route

                def run(method):
                    slots = None if method == "preserve" else method
                    return decode_expert(*tensors, weights[layer], args.block_m, "mixed", False, slots)

                graphs = {method: capture(lambda method=method: run(method)) for method in methods}
                expected = graphs["preserve"][1]
                peaks = {}
                for method, (graph, output) in graphs.items():
                    graph.replay()
                    assert_bitwise_equal(output, expected)
                    warm = peak_bytes(lambda: run(method))
                    torch.cuda.empty_cache()
                    cold = peak_bytes(lambda: run(method))
                    peaks[method] = warm, cold
                latency = time_graphs(graphs, args.seed, 9, 20)
                for method in methods:
                    warm, cold = peaks[method]
                    rows.append({"model": model.config.model_type, "batch": batch, "prompt": prompt,
                                 "split": split, "offset": offset, "layer": layer, "seed": args.seed,
                                 "block_m": args.block_m, "policy": method, "gpu_us": latency[method],
                                 "active_experts": active, "assignments": expert_ids.numel(),
                                 "max_assignments_per_expert": int(counts.max()),
                                 "materialized_metadata_bytes": materialized_bytes if method == "preserve" else 0,
                                 "warm_peak_bytes": warm, "cold_peak_bytes": cold, "bitwise_equal": True})
                del graphs, expected, graph, output
        print(f"{model.config.model_type}: B={batch}, exact expert outputs", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
