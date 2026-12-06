"""Compare the same stable mixed-width two-pointer route planner through a full FP16 prefill."""

import argparse
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import prefill_digest
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import prefill
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.joint_route import prepare_joint_route
from src.moe_forward import moe_forward, prepare_route


MODES = ("existing", "tiled")


class StableRouteExperts(ExpertPath):
    def __init__(self, model, tile):
        self.mode = "existing"
        self.tile = tile
        super().__init__(model, False)

    def make_forward(self, experts):
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)
        count = weights[0].shape[0]

        def forward(activation, ids, probs):
            if self.mode == "existing" or ids.numel() <= 512:
                route = prepare_route(ids, count, kernel_sort=True, index_layout="mixed")
            else:
                route = prepare_joint_route(ids, ids[:0], count, block=self.tile)
            return moe_forward(activation, *weights, ids, probs, route=route, fused_swiglu=True)

        return forward


def compare(model, path, prompts, seed):
    stable = prompts[0].clone()
    memory, graphs = {}, {}

    def forward():
        return prefill(model, stable)

    for mode in MODES:
        path.mode = mode
        warm = forward()
        del warm
        output, measured = measure(forward, mode, False, True)
        memory[mode] = {k: v for k, v in measured.items() if k.endswith("_bytes")}
        del output
    for mode in MODES:
        path.mode = mode
        graphs[mode] = capture(forward)
    for replay, address in enumerate((0, 1, 0)):
        stable.copy_(prompts[address])
        path.mode = "existing"
        expected = prefill_digest(*forward())
        for graph, output in graphs.values():
            graph.replay()
            assert prefill_digest(*output) == expected
        if replay < 2:
            timing = time_calls({mode: graph for mode, (graph, _) in graphs.items()}, seed + address)
            for mode in MODES:
                yield address, mode, timing[mode], memory[mode]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=(128, 512, 2048))
    parser.add_argument("--offsets", type=int, nargs=2, default=(135168, 200704))
    parser.add_argument("--block", type=int, choices=(128, 256, 512), default=256)
    args = parser.parse_args()
    span = max(args.sizes)
    if min(*args.sizes, *args.offsets) < 0 or min(args.sizes) == 0 or abs(args.offsets[1] - args.offsets[0]) < span:
        parser.error("Choose positive sizes and disjoint input fixtures")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if span > model.config.max_position_embeddings:
        parser.error("The largest prefill exceeds the checkpoint's context")
    path = StableRouteExperts(model, args.block)
    rows = []
    for size in args.sizes:
        fixtures = [prompt_batch(tokens, offset, size, 1) for offset in args.offsets]
        for address, mode, duration, stats in compare(model, path, fixtures, 881):
            rows.append(dict(model=model.config.model_type, tokens=size, offset=args.offsets[address],
                             mode=mode, route_block=args.block, prefill_us=duration, same_logits_and_kv=True,
                             eager_memory_offset=args.offsets[0],
                             **stats))
        print(model.config.model_type, size, "whole FP16 prefill and KV exact", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
