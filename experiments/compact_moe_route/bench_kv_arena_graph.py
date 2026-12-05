"""Capture exact prefill with borrowed or separately allocated FP16 MoE scratch."""

import argparse
from pathlib import Path
import random

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_decode_workspace import cache_bytes, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_workspace import (
    LAZY_MATCHED, SPLIT_MODES, ArenaKVLayer, KVArenaExperts, compare_cache, make_prefill_cache, select_catalog,
)
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill


MODES = ("arena_uniform", "arena_big_same_schedule", "arena_big_borrow", LAZY_MATCHED)
OFFSETS = (237568, 245760)


def cached_prefill(model, path, prompt, mode, capacity, persistent=None):
    path.use_prefill = True
    cache = make_prefill_cache(path, mode, capacity, persistent)
    result = prefill(model, prompt, cache=cache)
    path.prefill_cache = None
    path.arena = None
    return result


def allocate_persistent(cache):
    if isinstance(cache.layers[0], ArenaKVLayer):
        storage = torch.empty_like(cache.layers[0].arena.storage)
        return storage, storage.nbytes
    storage = tuple((torch.empty_like(layer.key_storage), torch.empty_like(layer.value_storage))
                    for layer in cache.layers)
    return storage, sum(t.nbytes for pair in storage for t in pair)


def cache_views(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def decode_exact(model, path, state, steps):
    path.use_prefill = False
    cohort = Cohort(state.token, state.cache)
    logits, tokens = [], []
    for _ in range(steps):
        logits.append(advance(model, cohort))
        tokens.append(cohort.token)
    return torch.cat(tokens, dim=1), torch.cat(logits, dim=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--panel-width", type=int, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--decode-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--offsets", type=int, nargs=2, default=OFFSETS)
    parser.add_argument("--persistent-kv", action="store_true")
    parser.add_argument("--windows", type=int, nargs="+")
    parser.add_argument("--split-workspace-mib", type=float)
    parser.add_argument("--catalog-reference", type=Path)
    parser.add_argument("--peak-cap-bytes", type=int)
    parser.add_argument("--modes", nargs="+")
    args = parser.parse_args()
    if min(args.tokens, args.decode_steps) < 1 or not 0 < args.low_mib < args.high_mib:
        parser.error("Use positive lengths and an ordered low and high budget")
    if args.split_workspace_mib is not None and args.split_workspace_mib <= 0:
        parser.error("Split placement requires a positive external scratch budget")
    if bool(args.catalog_reference) != bool(args.peak_cap_bytes):
        parser.error("Specify both the development catalog and its eager peak cap")
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < args.tokens:
        parser.error("Use nonoverlapping prompt windows")
    capacity = args.tokens + args.decode_steps
    model, ids = load_inputs(args.model, args.corpus, max(args.offsets) + args.tokens)
    if capacity > model.config.max_position_embeddings:
        parser.error("Requested sequence exceeds the checkpoint context")
    windows = (tuple(sorted(set(args.windows), reverse=True)) if args.windows else
               tuple(window for window in (2048, 1024, 512) if window <= args.tokens))
    if not windows or windows[-1] < 1 or windows[0] > args.tokens:
        parser.error("Large windows must be positive and fit the prompt")
    path = KVArenaExperts(model, args.block_m, args.tokens, int(args.low_mib * 2**20),
                          int(args.high_mib * 2**20), args.panel_width, windows,
                          int((args.split_workspace_mib or 0) * 2**20))
    modes = list(MODES)
    if args.split_workspace_mib is not None:
        modes.extend(SPLIT_MODES)
    if args.catalog_reference:
        selected = select_catalog(args.catalog_reference, args.offsets, args.tokens, args.decode_steps, args.block_m,
                                  model.config.model_type, args.peak_cap_bytes)
        for mode, _ in selected:
            if mode.startswith("fixed_"):
                path.fixed_shapes[mode] = tuple(map(int, mode.rsplit("_", 1)[-1].split("x")))
            if mode not in modes:
                modes.append(mode)
    if args.modes:
        if not set(args.modes) <= set(modes):
            parser.error("Requested Graph mode is not in the selected catalog")
        modes = list(dict.fromkeys(args.modes))
    random.Random(args.seed).shuffle(modes)
    prompts = [prompt_batch(ids, offset, args.tokens, 1) for offset in args.offsets]
    stable = torch.empty_like(prompts[0])
    stable.copy_(prompts[0])
    captured = {}
    capture_metrics = {}
    views = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for capture_index, mode in enumerate(modes):
        with torch.cuda.stream(stream):
            for _ in range(2):
                warm = cached_prefill(model, path, stable, mode, capacity)
                del warm
            warm = cached_prefill(model, path, stable, mode, capacity)
            persistent_bytes = 0
            persistent = None
            if args.persistent_kv:
                persistent, persistent_bytes = allocate_persistent(warm[0].cache)
            del warm
        stream.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = cached_prefill(model, path, stable, mode, capacity, persistent)
        torch.cuda.synchronize()
        state, _ = result
        pool = torch.cuda.memory_snapshot(mempool_id=graph.pool(), include_traces=False)
        reserved = sum(x["total_size"] for x in pool)
        capture_metrics[mode] = {
            "capture_order": capture_index,
            "capture_additional_peak_bytes": torch.cuda.max_memory_allocated() - resident,
            "graph_pool_reserved_bytes": reserved,
            "outside_kv_bytes": persistent_bytes,
            "pool_and_outside_kv_bytes": reserved + persistent_bytes,
            "prefill_kv_bytes": cache_bytes(state.cache),
        }
        views[mode] = cache_views(state.cache)
        captured[mode] = graph, result

    rows = []
    for order, split_index in enumerate((0, 1, 0)):
        prompt = prompts[split_index]
        stable.copy_(prompt)
        reference_state, reference_first = cached_prefill(model, path, prompt, "layer_append", capacity)
        reference_views = cache_views(reference_state.cache)
        expected_tokens, expected_logits = decode_exact(model, path, reference_state, args.decode_steps)
        for mode, (graph, (state, first)) in captured.items():
            for layer, (keys, values) in zip(state.cache.layers, views[mode], strict=True):
                layer.keys, layer.values = keys, values
            graph.replay()
            assert_bitwise_equal(first, reference_first)
            torch.testing.assert_close(state.token, reference_state.token, rtol=0, atol=0)
            for (actual_k, actual_v), (expected_k, expected_v) in zip(
                cache_views(state.cache), reference_views, strict=True,
            ):
                assert_bitwise_equal(actual_k, expected_k)
                assert_bitwise_equal(actual_v, expected_v)
            tokens, logits = decode_exact(model, path, state, args.decode_steps)
            torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
            assert_bitwise_equal(logits, expected_logits)
            compare_cache(state.cache, reference_state.cache)
            del tokens, logits
        for mode, (_, (state, _)) in captured.items():
            for layer, (keys, values) in zip(state.cache.layers, views[mode], strict=True):
                layer.keys, layer.values = keys, values
        del expected_tokens, expected_logits, reference_state, reference_first, reference_views
        replay = time_graphs(captured, args.seed, 5, 5)
        for mode, micros in replay.items():
            rows.append({
                "model": model.config.model_type, "offset": args.offsets[split_index], "input_order": order,
                "mode": mode, "prompt_tokens": args.tokens, "decode_steps_verified": args.decode_steps,
                "seed": args.seed, "block_m": args.block_m, "panel_width": args.panel_width,
                "windows": "|".join(map(str, windows)), "persistent_kv": args.persistent_kv,
                **({"split_workspace_bytes": int(args.split_workspace_mib * 2**20)}
                   if args.split_workspace_mib is not None else {}),
                "prefill_graph_us": micros, "bitwise_equal": True, **capture_metrics[mode],
            })
        print(f"{model.config.model_type} graph prefill offset {args.offsets[split_index]} exact", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
