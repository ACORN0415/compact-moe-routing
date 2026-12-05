"""Count spare prefill expert rows using real prefill and KV-backed decode routes."""

import argparse
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_decode_workspace import decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.bench_serving_workspace import advance
from experiments.compact_moe_route.hybrid_expert_tiles import hybrid_experts, joint_sorted_inputs


class CapturedRoutes(KVArenaExperts):
    def __init__(self, *args):
        self.routes = None
        self.capture_inputs = frozenset()
        self.inputs = {}
        super().__init__(*args)

    def make_forward(self, experts):
        index = self.layer_index
        run = super().make_forward(experts)
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def record(a, ids, probs):
            if self.routes is not None:
                self.routes.append(ids)
                if index in self.capture_inputs:
                    self.inputs[index] = (a.clone(), ids, probs), weights
            return run(a, ids, probs)

        return record


def count_tiles(prefill, decode, tile):
    prefill_tiles = (prefill + tile - 1) // tile
    decode_tiles = (decode + tile - 1) // tile
    accepted = torch.minimum(prefill_tiles * tile - prefill, decode)
    separate = prefill_tiles + decode_tiles
    joint = (prefill + decode + tile - 1) // tile
    overflow = (decode - accepted + tile - 1) // tile
    assert torch.equal(prefill_tiles + overflow, joint)
    return {
        "prefill_assignments": int(prefill.sum()), "decode_assignments": int(decode.sum()),
        "active_prefill_experts": int((prefill > 0).sum()), "active_decode_experts": int((decode > 0).sum()),
        "unused_prefill_rows": int((prefill_tiles * tile - prefill).sum()),
        "admitted_to_tail_rows": int(accepted.sum()), "tail_reuse_experts": int((accepted > 0).sum()),
        "prefill_tiles": int(prefill_tiles.sum()), "decode_tiles": int(decode_tiles.sum()),
        "separate_tiles": int(separate.sum()), "joint_tiles": int(joint.sum()),
        "overflow_tiles": int(overflow.sum()),
    }


def expert_arms(prefill, decode, weights, block, include_mapped=False):
    def sorted_prefill():
        return decode_expert(*prefill, weights, block, "mixed", False)

    def separate():
        return sorted_prefill(), decode_expert(*decode, weights, block, "mixed", False, "direct_slots")

    def separate_first_slot():
        return sorted_prefill(), decode_expert(*decode, weights, block, "mixed", False, "first_slot")

    def joint():
        combined = tuple(torch.cat((a, b)) for a, b in zip(prefill, decode, strict=True))
        out = decode_expert(*combined, weights, block, "mixed", False)
        return out[:prefill[0].shape[0]], out[prefill[0].shape[0]:]

    choices = {
        "separate_direct": separate,
        "separate_first_slot": separate_first_slot,
        "joint_sorted": joint,
        "joint_sorted_ids_only": lambda: joint_sorted_inputs(prefill, decode, weights, block),
        "no_cat_separate_tiles": lambda: hybrid_experts(prefill, decode, weights, block, fill_tail=False),
        "no_cat_fill_tail": lambda: hybrid_experts(prefill, decode, weights, block),
        "virtual_joint_tiles": lambda: hybrid_experts(prefill, decode, weights, block, compact_grid=True),
    }
    if include_mapped:
        choices.update({
            "joint_sorted_ids_only_mapped": lambda: joint_sorted_inputs(prefill, decode, weights, block, mapped=True),
            "virtual_joint_tiles_mapped": lambda: hybrid_experts(prefill, decode, weights, block,
                                                                 compact_grid=True, mapped=True),
        })
    return choices


def time_expert_arms(prefill, decode, weights, block, seed, include_mapped=False):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    arms = expert_arms(prefill, decode, weights, block, include_mapped)
    graphs, additional = {}, {}
    with torch.cuda.stream(stream):
        reference = arms["separate_direct"]()
        for name, arm in arms.items():
            steady = arm()
            for actual, expect in zip(steady, reference, strict=True):
                assert_bitwise_equal(actual, expect)
            del steady, actual, expect
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = arm()
            additional[name] = torch.cuda.max_memory_allocated() - baseline
            del result
    stream.synchronize()
    for name, arm in arms.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = arm()
        graphs[name] = graph, output
    with torch.cuda.stream(stream):
        for graph, actual in graphs.values():
            graph.replay()
            for observed, expect in zip(actual, reference, strict=True):
                assert_bitwise_equal(observed, expect)
        times = time_graphs(graphs, seed, 7, 12)
    stream.synchronize()
    return {name: (times[name], additional[name]) for name in arms}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--prefill-tokens", type=int, default=2048)
    parser.add_argument("--incumbents", type=int, default=4)
    parser.add_argument("--incumbent-context", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--offsets", type=int, nargs="+", default=(270336, 278528))
    parser.add_argument("--window", type=int, nargs="+", default=(128, 256, 512, 1024, 2048))
    parser.add_argument("--expert-output", type=Path)
    parser.add_argument("--tile-owner-ablation", action="store_true")
    parser.add_argument("--seed", type=int, default=827)
    args = parser.parse_args()
    if min(args.prefill_tokens, args.incumbents, args.incumbent_context, args.decode_steps, *args.window) < 1:
        parser.error("Workload and window lengths must be positive")
    if args.incumbents > 8 or max(args.window) > args.prefill_tokens or not 0 < args.low_mib < args.high_mib:
        parser.error("Use up to eight incumbents, valid prefill windows, and ordered workspace budgets")
    span = args.prefill_tokens + args.incumbents * args.incumbent_context
    offsets = sorted(set(args.offsets))
    if offsets[0] < 0 or any(b - a < span for a, b in zip(offsets, offsets[1:])):
        parser.error("Use disjoint prompt groups")
    model, ids = load_inputs(args.model, args.corpus, offsets[-1] + span)
    path = CapturedRoutes(model, 16, args.prefill_tokens, int(args.low_mib * 2**20),
                          int(args.high_mib * 2**20), 256)
    experts = getattr(model.config, "num_experts", None) or model.config.num_local_experts
    rows, expert_rows = [], []
    if args.expert_output is not None:
        size = len(model.model.layers)
        path.capture_inputs = frozenset((0, size // 2, size - 1))
    for offset in offsets:
        prompt = prompt_batch(ids, offset, args.prefill_tokens, 1)
        incumbent = prompt_batch(ids, offset + args.prefill_tokens, args.incumbent_context, args.incumbents)
        path.routes = []
        cached_prefill(model, path, prompt, "layer_append", args.prefill_tokens)
        arriving = [route.cpu() for route in path.routes]
        arriving_inputs = path.inputs
        path.inputs = {}
        path.routes = None
        background, _ = cached_prefill(model, path, incumbent, "layer_append",
                                       args.incumbent_context + args.decode_steps)
        path.use_prefill = False
        for step in range(args.decode_steps):
            path.routes = []
            advance(model, background)
            for layer, (prefill, current) in enumerate(zip(arriving, path.routes, strict=True)):
                decode = torch.bincount(current.cpu().flatten(), minlength=experts)
                for window in args.window:
                    for start in range(0, args.prefill_tokens, window):
                        chunk = prefill[start:start + window]
                        counts = torch.bincount(chunk.flatten(), minlength=experts)
                        for block in (16, 32):
                            rows.append({"model": model.config.model_type, "offset": offset, "layer": layer,
                                         "decode_step": step, "prefill_start": start, "prefill_window": window,
                                         "prefill_tokens": chunk.shape[0], "incumbents": args.incumbents,
                                         "incumbent_context": args.incumbent_context, "block_m": block,
                                         **count_tiles(counts, decode, block)})
            if args.expert_output is not None and step == 0:
                for layer, (decode_inputs, weights) in path.inputs.items():
                    prefill_inputs, _ = arriving_inputs[layer]
                    for window in args.window:
                        args_in = tuple(value[:window] for value in prefill_inputs)
                        for block in (16, 32):
                            timings = time_expert_arms(args_in, decode_inputs, weights, block, args.seed,
                                                       args.tile_owner_ablation)
                            for mode, (gpu_us, allocated) in timings.items():
                                expert_rows.append({"model": model.config.model_type, "offset": offset,
                                                    "layer": layer, "prefill_tokens": window, "block_m": block,
                                                    "incumbents": args.incumbents, "mode": mode, "gpu_us": gpu_us,
                                                    "additional_peak_bytes": allocated, "bitwise_equal": True})
            path.inputs.clear()
        print(f"{model.config.model_type} at {offset}: matched route counts for {len(arriving)} layers", flush=True)
    write_csv(args.output, rows)
    if args.expert_output is not None:
        write_csv(args.expert_output, expert_rows)


if __name__ == "__main__":
    main()
