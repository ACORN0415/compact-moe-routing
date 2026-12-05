"""Measure actual routed expert pairs with materialized and virtual cohort inputs."""

import argparse
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_joint_experts import (
    LayerwiseDecoder, pack_routed_rows, scaled_residual_add,
)
from experiments.compact_moe_route.bench_serving_workspace import prefill
from experiments.compact_moe_route.decode_slots import decode_slot_pair, decode_slots


OFFSETS = {"validation": 172032, "unseen": 180224}


def calls_for(routed, weights):
    def run(method, packing):
        if packing == "virtual":
            return decode_slot_pair(*routed, weights, 16, method=method)
        if packing == "fused_copy":
            packed = pack_routed_rows(*routed)
        else:
            packed = tuple(torch.cat(pair, dim=0) for pair in zip(*routed, strict=True))
        if packing in ("split", "shared"):
            rows = routed[0][0].shape[0] if packing == "split" else packed[0].shape[0]
            return decode_slots(*packed, weights, 16, method=method, cohort_rows=rows)
        return decode_slots(*packed, weights, 16, method=method)

    calls = {
        f"{packing}.{method}": lambda p=packing, m=method: run(m, p)
        for method in ("direct_slots", "expert_scan", "first_slot")
        for packing in ("cat", "fused_copy", "virtual")
    }
    calls.update({
        f"{packing}.first_slot": lambda p=packing: run("first_slot", p)
        for packing in ("split", "shared")
    })
    return calls


def residual_calls_for(routed, weights, residuals, scale):
    skips = tuple(residual.flatten(0, 1) for residual in residuals)
    rows = tuple(skip.shape[0] for skip in skips)

    def run(epilogue, postadd):
        if epilogue:
            return decode_slot_pair(*routed, weights, 16, method="direct_slots",
                                    residuals=skips, residual_scale=scale).split(rows)
        experts = decode_slot_pair(*routed, weights, 16, method="direct_slots")
        if postadd:
            return scaled_residual_add(skips[0], experts, scale, skips[1]).split(rows)
        outputs = experts.split(rows)
        if scale == 1.0:
            return tuple(skip + out for skip, out in zip(skips, outputs, strict=True))
        return tuple(skip + out * scale for skip, out in zip(skips, outputs, strict=True))

    return {
        "virtual.eager_residual": lambda: run(False, False),
        "virtual.postadd": lambda: run(False, True),
        "virtual.residual_epilogue": lambda: run(True, False),
    }


def sample_pair(calls, label, args):
    expected = next(iter(calls.values()))()
    for call in calls.values():
        actual = call()
        if isinstance(expected, tuple):
            for ours, reference in zip(actual, expected, strict=True):
                assert_bitwise_equal(ours, reference)
        else:
            assert_bitwise_equal(actual, expected)
        del actual
    del expected
    if args.nsight:
        with capture_range(True):
            for mode, call in calls.items():
                with torch.cuda.nvtx.range(f"{label}/{mode}"):
                    current = call()
                    torch.cuda.synchronize()
                del current
        return {mode: {} for mode in calls}
    graphs = {name: capture(call) for name, call in calls.items()}
    times = time_graphs(graphs, args.seed, args.samples, args.replays)
    return {
        mode: {"graph_median_us": times[mode], "additional_peak_bytes": peak_bytes(calls[mode])}
        for mode in calls
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--seed", type=int, default=599)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--fused-residual", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.replays) < 1:
        parser.error("Use positive sample and replay counts")
    arrival_context, incumbent_context, incumbent_rows = 2048, 512, 4
    model, ids = load_inputs(args.model, args.corpus,
                             max(OFFSETS.values()) + arrival_context + incumbent_context * incumbent_rows)
    decoder = LayerwiseDecoder(model, 16)
    line = []
    for split, offset in OFFSETS.items():
        left = prefill(model, prompt_batch(ids, offset + arrival_context, incumbent_context, incumbent_rows))[0]
        right = prefill(model, prompt_batch(ids, offset, arrival_context, 1))[0]
        states = decoder.inputs(left), decoder.inputs(right)
        # A single cudaProfilerStart/Stop range is sufficient for the first layer.
        sample_layers = {0} if args.nsight else {0, len(decoder.layers) // 2, len(decoder.layers) - 1}
        for index, (layer, block, weights) in enumerate(decoder.layers):
            residuals, routed = zip(*(decoder.route(layer, block, state) for state in states), strict=True)
            if index in sample_layers:
                left_experts, right_experts = (set(x[1].cpu().flatten().tolist()) for x in routed)
                if args.fused_residual:
                    scale = layer.residual_multiplier if decoder.granite else 1.0
                    calls = residual_calls_for(routed, weights, residuals, scale)
                else:
                    calls = calls_for(routed, weights)
                label = f"joint-experts/{model.config.model_type}/{split}/{index}"
                activation_bytes, id_bytes, probability_bytes = map(
                    lambda pair: sum(x.nbytes for x in pair), zip(*routed, strict=True),
                )
                for mode, metrics in sample_pair(calls, label, args).items():
                    materialized = not mode.startswith("virtual.")
                    line.append({
                        "model": model.config.model_type, "split": split, "offset": offset, "layer": index,
                        "mode": mode, "seed": args.seed, "replays": args.replays,
                        "incumbent_experts": len(left_experts), "arrival_experts": len(right_experts),
                        "shared_experts": len(left_experts & right_experts),
                        "packed_activation_bytes": activation_bytes if materialized else 0,
                        "packed_route_bytes": id_bytes + probability_bytes if materialized else 0,
                        "bitwise_equal": True, **metrics,
                    })
                del calls
                if args.nsight:
                    break
            for state, residual, inputs in zip(states, residuals, routed, strict=True):
                decoder.finish_layer(layer, state, residual, decode_slots(*inputs, weights, 16, method="direct_slots"))
            del residuals, routed, residual, inputs, state
        if args.nsight:
            break
    write_csv(args.output, line)


if __name__ == "__main__":
    main()
