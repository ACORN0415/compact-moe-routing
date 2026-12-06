"""Isolate stable tiled route construction on real checkpoint routes and FP16 expert weights."""

import argparse
from pathlib import Path

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench import bytes_used, capture, check_equal
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint, peak_bytes
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.joint_route import prepare_joint_route
from src.moe_forward import combine, moe_forward, prepare_route


MODES = ("existing", "single_buffer", "two_buffers")


def compare(layer_weights, cases, block, seed):
    gate_up, down = layer_weights
    experts = down.shape[0]
    activation, ids, probs = (t.clone() for t in cases["development"][:3])
    boundary = ids.shape[0] * 2 // 3
    left, right = ids[:boundary].clone(), ids[boundary:].clone()

    def prepare(mode):
        if mode == "existing":
            return prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
        if mode == "single_buffer":
            return prepare_joint_route(ids, ids[:0], experts, block=block)
        return prepare_joint_route(left, right, experts, block=block)

    def full(route):
        return moe_forward(activation, gate_up, down, ids, probs, route=route, fused_swiglu=True)

    def expert(route):
        activated = grouped_gemm_direct(activation, gate_up, route.offsets, token_ids=route.tokens, swiglu=True)
        return grouped_gemm_direct(activated, down, route.offsets)

    stable = prepare("existing")
    projection = expert(stable)
    graphs = {
        "prepare": {mode: capture(lambda mode=mode: prepare(mode)) for mode in MODES},
        "total": {mode: capture(lambda mode=mode: full(prepare(mode))) for mode in MODES},
        "expert": {"common": capture(lambda: expert(stable))},
        "combine": {"common": capture(lambda: combine(projection, stable.inverse, probs))},
    }
    for address, split in enumerate(("development", "validation", "development")):
        x, top_ids, p, _ = cases[split]
        activation.copy_(x)
        ids.copy_(top_ids)
        probs.copy_(p)
        left.copy_(top_ids[:boundary])
        right.copy_(top_ids[boundary:])
        reference = prepare("existing")
        expected = full(reference)
        for destination, source in zip(stable[:3], reference[:3], strict=True):
            destination.copy_(source)
        projection.copy_(expert(stable))
        for mode in MODES:
            graph, route = graphs["prepare"][mode]
            graph.replay()
            check_equal(reference, route)
            assert all(a.dtype == b.dtype for a, b in zip(route[:3], reference[:3], strict=True))
            graph, output = graphs["total"][mode]
            graph.replay()
            assert_bitwise_equal(output, expected)
        combine_graph, combined = graphs["combine"]["common"]
        combine_graph.replay()
        assert_bitwise_equal(combined, expected)

        if address == 2:
            continue
        timing = {stage: time_calls({mode: pair[0] for mode, pair in variants.items()}, seed + i)
                  for i, (stage, variants) in enumerate(graphs.items())}
        for mode in MODES:
            route = graphs["prepare"][mode][1]
            yield {
                "split": split, "mode": mode, "tokens": ids.shape[0], "top_k": ids.shape[1], "experts": experts,
                "route_block": block, "seed": seed, "metadata_bytes": bytes_used(route),
                "token_bytes": route.tokens.element_size(), "inverse_bytes": route.inverse.element_size(),
                "prepare_peak_bytes": peak_bytes(lambda: prepare(mode)),
                "total_peak_bytes": peak_bytes(lambda: full(prepare(mode))),
                "prepare_us": timing["prepare"][mode], "total_us": timing["total"][mode],
                "common_expert_us": timing["expert"]["common"], "common_combine_us": timing["combine"]["common"],
                "route_equal": True, "fp16_output_equal": True,
            }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--sizes", type=int, nargs="+", choices=(128, 512, 2048), default=(128, 512, 2048))
    parser.add_argument("--seed", type=int, default=841)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model_type, weights, batches = capture_checkpoint(args.model, args.corpus)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    rows = []
    for size in sorted(set(args.sizes)):
        for layer, layer_weights in weights.items():
            cases = {name: batches[name, size][layer] for name in ("development", "validation")}
            rows.extend(dict(model=model_type, layer=layer, **row)
                        for row in compare(layer_weights, cases, args.block, args.seed))
            print(model_type, size, layer, "route and expert output exact", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
