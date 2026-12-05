"""Compare assignment-order output and feature tiling on actual checkpoint inputs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch

from experiments.compact_moe_route.assignment_order import (
    assignment_forward, direct_slot_forward, prepare_assignments,
)
from experiments.compact_moe_route.bench import bytes_used, capture, check_equal, time_graphs
from experiments.compact_moe_route.bench_checkpoint import (
    assert_bitwise_equal, capture_checkpoint, error as output_error, peak_bytes,
)
from granite_prepare import benchmark_provenance
from moe_forward import moe_forward, prepare_route


METHODS = {
    "vllm": (None, 0),
    "mixed": (None, 0),
    "assignment": (None, 0),
    "assignment-bitmap": (None, 0),
    "direct-slot": (None, 0),
    "in-kernel-grouped": (None, 0),
    "in-kernel-experts": (None, 0),
    "in-kernel-bitmap": (None, 0),
    "fused-down-16": (None, 16),
    "fused-down-32": (None, 32),
    "fused-down-64": (None, 64),
    "parallel-down-2": (None, 16),
    "parallel-down-4": (None, 16),
    "parallel-down-8": (None, 16),
    "cursor-down-2": (None, 16),
    "cursor-down-4": (None, 16),
    "cursor-down-8": (None, 16),
    "cursor-plan-2": (None, 16),
    "cursor-plan-4": (None, 16),
    "cursor-plan-8": (None, 16),
    "cursor-rank-4": (None, 16),
    "assignment-tiled": (None, 64),
    "mixed-panel": (256, 0),
    "assignment-panel": (256, 0),
    "assignment-tiled-panel": (256, 64),
}


SCHEDULES = {
    "direct-slot": "direct",
    "in-kernel-grouped": "leaders",
    "in-kernel-experts": "experts",
    "in-kernel-bitmap": "bitmap",
}


def cursor_visits(ids, tile_tokens):
    """Count issued experts under the same tie-breaking rule as the GPU kernel."""
    chains = ids.tolist()
    visits = 0
    rank_visits = 0
    for start in range(0, len(chains), tile_tokens):
        tile = chains[start:start + tile_tokens]
        cursors = [0] * len(tile)
        rank_visits += sum(len(set(experts)) for experts in zip(*tile))
        while (heads := Counter(chain[i] for chain, i in zip(tile, cursors) if i < len(chain))):
            expert = min(heads, key=lambda key: (-heads[key], key))
            for row, chain in enumerate(tile):
                i = cursors[row]
                cursors[row] += int(i < len(chain) and chain[i] == expert)
            visits += 1
    return visits, rank_visits


def study(weights, cases, seeds, methods):
    up, down = weights
    a, ids, probs = (t.clone() for t in cases["development"][:3])
    experts = up.shape[0]
    if "vllm" in methods:
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        ids = ids.int()
        probs = probs.float()

    def wide_route():
        return prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")

    def ordered_route():
        return prepare_assignments(ids, experts)

    def call(name):
        width, tile = METHODS[name]
        if name == "vllm":
            return fused_experts(a, up.transpose(1, 2), down.transpose(1, 2), probs, ids)
        if name.startswith(("fused-down-", "cursor-", "parallel-down-")):
            schedule = "direct" if ids.shape[0] <= 2 else "experts"
            cursor_tokens = int(name.rsplit("-", 1)[1]) if name.startswith("cursor-") else 1
            return direct_slot_forward(a, up, down, ids, probs, schedule=schedule, fused_down_tile=tile,
                                       cursor_tokens=cursor_tokens,
                                       cursor_plan=name.startswith(("cursor-plan-", "cursor-rank-")),
                                       same_rank_plan=name.startswith("cursor-rank-"),
                                       parallel_slots=int(name[-1]) if name.startswith("parallel-down-") else 1)
        if name in SCHEDULES:
            return direct_slot_forward(a, up, down, ids, probs, schedule=SCHEDULES[name])
        if name.startswith("mixed"):
            return moe_forward(a, up, down, ids, probs, route=wide_route(), fused_swiglu=True,
                               combine_chunk_cols=width)
        return assignment_forward(a, up, down, ids, probs, panel_width=width, feature_tile=tile,
                                  bitmap=name == "assignment-bitmap")

    if ids.numel() > 32 or experts > 128:
        methods = tuple(name for name in methods if name != "assignment-bitmap")
    if ids.numel() > 512:
        methods = tuple(name for name in methods if name != "direct-slot")
    if ids.numel() > 256:
        methods = tuple(name for name in methods if not name.startswith("in-kernel-"))
    if ids.numel() > 256:
        methods = tuple(name for name in methods if not name.startswith(("fused-down-", "cursor-", "parallel-down-")))
    full = {name: capture(lambda: call(name)) for name in methods}
    prep = {"mixed": capture(wide_route), "assignment": capture(ordered_route)}
    if "assignment-bitmap" in methods:
        prep["assignment-bitmap"] = capture(lambda: prepare_assignments(ids, experts, bitmap=True))
    for split, (activation, expert_ids, probabilities, _) in cases.items():
        a.copy_(activation)
        ids.copy_(expert_ids)
        probs.copy_(probabilities)
        for graph, _ in (*full.values(), *prep.values()):
            graph.replay()
        mixed, assigned = prep["mixed"][1], prep["assignment"][1]
        check_equal(wide_route(), mixed)
        torch.testing.assert_close(assigned.offsets, mixed.offsets, rtol=0, atol=0)
        if "assignment-bitmap" in prep:
            bitmap = prep["assignment-bitmap"][1]
            torch.testing.assert_close(bitmap.offsets, assigned.offsets, rtol=0, atol=0)
            torch.testing.assert_close(bitmap.assignments.long(), assigned.assignments.long(), rtol=0, atol=0)
        permutation = assigned.assignments.long()
        torch.testing.assert_close(permutation // ids.shape[1], mixed.tokens.long(), rtol=0, atol=0)
        torch.testing.assert_close(mixed.inverse.long()[permutation],
                                   torch.arange(ids.numel(), device=ids.device), rtol=0, atol=0)
        reference = full["mixed"][1]
        errors = {}
        for name, (_, output) in full.items():
            if name == "vllm":
                max_abs, relative = output_error(output, reference)
                if relative > 0.005:
                    raise AssertionError(f"vLLM relative L2 error {relative} exceeds 0.005")
                errors[name] = max_abs, relative
                continue
            errors[name] = 0.0, 0.0
            try:
                assert_bitwise_equal(output, reference)
            except AssertionError as error:
                raise AssertionError(f"{split}, {ids.shape[0]} tokens, {name}: {error}") from error
        peaks = {name: peak_bytes(lambda: call(name)) for name in methods}
        cursor_methods = [name for name in methods if name.startswith("cursor-")]
        visits = {name: cursor_visits(expert_ids.cpu(), int(name.rsplit("-", 1)[1]))
                  for name in cursor_methods}
        for seed in seeds:
            prepare = time_graphs({name: graph for name, (graph, _) in prep.items()}, seed)
            total = time_graphs({name: graph for name, (graph, _) in full.items()}, seed + 1)
            for name in methods:
                key = "mixed" if name.startswith("mixed") else "assignment"
                if name == "assignment-bitmap":
                    key = name
                width, tile = METHODS[name]
                no_plan = name in SCHEDULES or name.startswith(("fused-down-", "cursor-", "parallel-down-"))
                metadata_bytes = 0 if no_plan else bytes_used(prep[key][1])
                if name.startswith(("cursor-plan-", "cursor-rank-")):
                    grouped_tokens = int(name.rsplit("-", 1)[1])
                    groups = (a.shape[0] + grouped_tokens - 1) // grouped_tokens
                    metadata_bytes = groups * (2 * grouped_tokens * ids.shape[1] + 1)
                yield dict(split=split, tokens=a.shape[0], top_k=ids.shape[1], seed=seed, method=name,
                           width=width or down.shape[2], feature_tile=tile,
                           metadata_bytes="" if name == "vllm" else metadata_bytes,
                           issued_expert_visits=visits[name][int(name.startswith("cursor-rank-"))] if name in visits else "",
                           same_rank_expert_visits=visits[name][1] if name in visits else "",
                           peak_bytes=peaks[name],
                           prepare_us="" if name == "vllm" or name.startswith(("cursor-plan-", "cursor-rank-")) else (0 if no_plan else prepare[key]),
                           total_us=total[name], output_bitwise_equal=True if name != "vllm" else "",
                           max_abs_vs_mixed=errors[name][0], relative_l2_vs_mixed=errors[name][1])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(1, 32, 128, 512, 2048))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--windows", type=int, nargs=2, default=(0, 3072))
    parser.add_argument("--decode-batches", action="store_true",
                        help="Use one cached decode token per independent 128-token prompt")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=tuple(name for name in METHODS if name != "vllm"))
    args = parser.parse_args()
    methods = tuple(dict.fromkeys(("mixed", *args.methods)))
    if "cursor-plan-4" in methods and "cursor-rank-4" not in methods:
        methods += ("cursor-rank-4",)
    torch.backends.cuda.matmul.allow_tf32 = False
    span = max(args.tokens) * 128 if args.decode_batches else max(2048, max(args.tokens))
    if min(args.tokens) < 1 or min(args.windows) < 0 or abs(args.windows[0] - args.windows[1]) < span:
        parser.error(f"Choose positive token counts and two disjoint {span}-token corpus windows")
    windows = dict(zip(("development", "validation"), args.windows, strict=True))
    prefill_lengths = tuple(sorted({128, *(size for size in args.tokens if size > 1)}))
    lengths = tuple(sorted(set(args.tokens))) if args.decode_batches else prefill_lengths
    model_type, weights, batches = capture_checkpoint(
        args.model, args.corpus, windows, lengths, decode_batches=args.decode_batches)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    provenance = benchmark_provenance(args.model, args.corpus)
    provenance.update(model_type=model_type, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      seeds=args.seeds, measured_tokens=args.tokens, methods=methods, windows=windows, decode_batches=args.decode_batches)
    if "vllm" in methods:
        import vllm

        provenance["vllm"] = vllm.__version__
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    with args.output.open("w", newline="") as file:
        writer = None
        for size in sorted(set(args.tokens)):
            for layer, layer_weights in weights.items():
                cases = {split: batches[split, size][layer] for split in ("development", "validation")}
                for measured in study(layer_weights, cases, args.seeds, methods):
                    row = dict(layer=layer, **measured)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys(), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(size, layer, flush=True)


if __name__ == "__main__":
    main()
