"""Compare full-prompt layer groups under mixed prefill and decode."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from math import ceil
from pathlib import Path
import random
import time

import torch
from transformers.masking_utils import create_causal_mask

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cache_views, cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts, make_prefill_cache
from experiments.compact_moe_route.bench_kv_graph_capacity import capture_slot, prefill_digest
from experiments.compact_moe_route.bench_kv_graph_mixed_service import (
    BACKGROUND, INCUMBENTS, PROMPT, capture_incumbents, pool_reserved, snapshot_incumbents,
)
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance


@dataclass
class LayeredPrefill:
    graphs: tuple
    buffer: torch.Tensor
    first: torch.Tensor
    state: Cohort


def capture_layers(model, path, prompt, policy, capacity, storage, output_shapes, stream, layers_per_graph):
    if layers_per_graph >= len(model.model.layers):
        slot = capture_slot(model, path, prompt, policy, capacity, storage, output_shapes, stream, None)
        return LayeredPrefill((slot.graph,), slot.buffer, slot.first, slot.state)
    inputs = prompt.clone()
    first = torch.empty(output_shapes[0], device=prompt.device, dtype=model.dtype)
    token = torch.empty(output_shapes[1], device=prompt.device, dtype=torch.int64)
    core = model.model
    granite = model.config.model_type == "granitemoe"
    stream.wait_stream(torch.cuda.current_stream())
    path.use_prefill = True
    cache = make_prefill_cache(path, policy, capacity, storage)
    pool = torch.cuda.graph_pool_handle()
    graphs = []
    try:
        # The layer groups always execute in capture order on this stream.
        for start in range(0, len(core.layers), layers_per_graph):
            stop = min(start + layers_per_graph, len(core.layers))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                if start == 0:
                    hidden = core.embed_tokens(inputs)
                    positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
                    mask = create_causal_mask(config=core.config, inputs_embeds=hidden, attention_mask=None,
                                              past_key_values=cache, position_ids=positions)
                    if granite:
                        hidden = hidden * core.embedding_multiplier
                    rotary = core.rotary_emb(hidden, positions)
                for layer in core.layers[start:stop]:
                    hidden = layer(hidden, position_embeddings=rotary, attention_mask=mask,
                                   position_ids=positions, past_key_values=cache, use_cache=True)
                if stop == len(core.layers):
                    logits = model.lm_head(core.norm(hidden)[:, -1:, :])
                    if granite:
                        logits = logits / model.config.logits_scaling
                    first.copy_(logits)
                    token.copy_(logits.argmax(dim=-1))
                    del logits, hidden, positions, rotary, mask
            graphs.append(graph)
    finally:
        path.prefill_cache = None
        path.arena = None
    return LayeredPrefill(tuple(graphs), inputs, first, Cohort(token, cache))


def replay_rounds(prefill, decode_steps, schedule):
    if schedule == "decode_first":
        yield (), range(decode_steps)
        yield prefill, ()
    elif schedule == "prefill_first":
        yield prefill, ()
        yield (), range(decode_steps)
    elif schedule == "overlap":
        yield prefill, range(decode_steps)
    else:
        rounds = len(prefill)
        for step, graphs in enumerate(prefill):
            yield (graphs,), range(ceil(step * decode_steps / rounds), ceil((step + 1) * decode_steps / rounds))


def run_group(prefill, decode, streams, incumbent, history, schedule, trace):
    prefill_stream, decode_stream = streams
    main = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    prefill_done = torch.cuda.Event(enable_timing=True)
    decode_done = [torch.cuda.Event(enable_timing=True) for _ in history]
    decode_graph, decode_logits = decode
    last_prefill = last_decode = start
    groups_launched = 0
    main.synchronize()
    t0 = time.perf_counter()
    start.record()
    with torch.cuda.nvtx.range(trace) if trace else nullcontext():
        for graphs, steps in replay_rounds(prefill.graphs, len(history), schedule):
            with torch.cuda.stream(decode_stream):
                decode_stream.wait_event(last_prefill)
                for step in steps:
                    with torch.cuda.nvtx.range(f"kv-layered-decode/{step}") if trace else nullcontext():
                        decode_graph.replay()
                    decode_done[step].record()
                    logits, token = history[step]
                    logits.copy_(decode_logits)
                    token.copy_(incumbent.token)
                if steps:
                    decode_complete = torch.cuda.Event()
                    decode_complete.record()
            with torch.cuda.stream(prefill_stream):
                prefill_stream.wait_event(decode_complete if steps and schedule == "alternate" else last_decode)
                for graph in graphs:
                    with torch.cuda.nvtx.range(f"kv-layered-prefill/{groups_launched}") if trace else nullcontext():
                        graph.replay()
                    groups_launched += 1
                if graphs:
                    last_prefill = torch.cuda.Event()
                    last_prefill.record()
                    if graphs[-1] is prefill.graphs[-1]:
                        prefill_done.record()
            if steps:
                last_decode = decode_complete
        main.wait_event(prefill_done)
        main.wait_event(last_decode)
        finished.record()
        finished.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000
    ready = [start.elapsed_time(event) for event in decode_done]
    return {
        "group_wall_ms": wall_ms, "group_gpu_ms": start.elapsed_time(finished),
        "arrival_ttft_ms": start.elapsed_time(prefill_done), "incumbent_first_ms": ready[0],
        "incumbent_max_gap_through_last_token_ms": max(after - before for before, after in zip((0.0, *ready), ready)),
        "incumbent_trailing_prefill_ms": max(0.0, start.elapsed_time(prefill_done) - ready[-1]),
        "incumbent_ready_ms": "|".join(map(str, ready)),
    }


def incumbent_digest(incumbent, steps):
    return digest(t[..., :BACKGROUND + steps, :] for k, v in cache_views(incumbent.cache) for t in (k, v))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--panel-width", type=int, default=256)
    parser.add_argument("--split-workspace-mib", type=float, default=16)
    parser.add_argument("--cap-mib", type=int)
    parser.add_argument("--placements", nargs="+", choices=("arena_split_same_schedule", "arena_split_borrow"),
                        default=("arena_split_borrow",))
    parser.add_argument("--schedules", nargs="+", choices=("decode_first", "prefill_first", "overlap",
                                                          "alternate", "overlap_rounds"),
                        default=("decode_first", "prefill_first", "overlap", "alternate", "overlap_rounds"))
    parser.add_argument("--layers-per-graph", type=int, nargs="+", default=(4, 8, 32))
    parser.add_argument("--offsets", type=int, nargs=2, default=(253952, 262144))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=821)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.repeats, *args.layers_per_graph) < 1:
        parser.error("Use positive lengths and repetitions")
    if not 0 < args.low_mib < args.high_mib or args.split_workspace_mib <= 0:
        parser.error("Use positive workspace budgets and a low budget below the high budget")
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < 2 * PROMPT:
        parser.error("Use disjoint prompt groups")
    if args.cap_mib is not None:
        cap = args.cap_mib * 2**20
        free, total = torch.cuda.mem_get_info()
        if cap <= 0 or cap + 512 * 2**20 > free or torch.cuda.get_allocator_backend() != "native":
            parser.error("Use a positive native-allocator cap with at least 512 MiB of free device headroom")
        torch.cuda.set_per_process_memory_fraction(cap / total)

    model, ids = load_inputs(args.model, args.corpus, max(args.offsets) + 2 * PROMPT)
    capacity = PROMPT + 2
    if max(capacity, BACKGROUND + args.steps) > model.config.max_position_embeddings:
        parser.error("Workload exceeds the checkpoint context")
    path = KVArenaExperts(model, args.block_m, PROMPT, int(args.low_mib * 2**20), int(args.high_mib * 2**20),
                          args.panel_width, (2048, 1536, 1024, 768, 512), int(args.split_workspace_mib * 2**20))
    prompts = [prompt_batch(ids, offset, PROMPT, 1) for offset in args.offsets]
    snapshots = [snapshot_incumbents(model, path, prompt_batch(ids, offset + PROMPT, BACKGROUND, INCUMBENTS),
                                     args.steps) for offset in args.offsets]
    prefill_stream, decode_stream = streams = torch.cuda.Stream(), torch.cuda.Stream()
    decode_graph, incumbent, decode_logits = capture_incumbents(model, path, snapshots[0], args.steps, decode_stream)
    history = [(torch.empty_like(decode_logits), torch.empty_like(incumbent.token)) for _ in range(args.steps)]
    reference = []
    for prompt, snapshot in zip(prompts, snapshots, strict=True):
        state, logits = cached_prefill(model, path, prompt, "layer_append", capacity)
        prefix = prefill_digest(state, logits)
        path.use_prefill = False
        continuation = advance(model, state)
        incumbent.restore(snapshot)
        decoded = [digest((incumbent.run(), incumbent.token)) for _ in history]
        reference.append((prefix, digest((continuation, state.token, *[t for kv in cache_views(state.cache) for t in kv])),
                          decoded, incumbent_digest(incumbent, args.steps)))
        del state, logits, continuation

    rng = random.Random(args.seed)
    rows = []
    variants = [(policy, count) for policy in args.placements for count in args.layers_per_graph]
    rng.shuffle(variants)
    for policy, layers_per_graph in variants:
        prefill_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(prefill_stream):
            for _ in range(3):
                state, first = cached_prefill(model, path, prompts[0], policy, capacity)
                shape = state.cache.layers[0].arena.storage.shape
                output_shapes = first.shape, state.token.shape
                del state, first
        prefill_stream.synchronize()
        torch.cuda.empty_cache()
        variant_baseline = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        storage = torch.empty(shape, device="cuda", dtype=model.dtype)
        torch.cuda.reset_peak_memory_stats()
        prefill = capture_layers(model, path, prompts[0], policy, capacity, storage, output_shapes,
                                 prefill_stream, layers_per_graph)
        capture_peak = torch.cuda.max_memory_reserved()
        assert len({graph.pool() for graph in prefill.graphs}) == 1
        reserved = pool_reserved(prefill.graphs[0])
        views = cache_views(prefill.state.cache)
        for index, offset in enumerate(args.offsets):
            with capture_range(args.nsight):
                for repeat in range(args.repeats + 1):
                    schedules = list(args.schedules)
                    rng.shuffle(schedules)
                    for schedule in schedules:
                        prefill.buffer.copy_(prompts[index])
                        incumbent.restore(snapshots[index])
                        for layer, (keys, values) in zip(prefill.state.cache.layers, views, strict=True):
                            layer.keys, layer.values = keys, values
                        torch.cuda.reset_peak_memory_stats()
                        trace = (f"kv-layered/{model.config.model_type}/{policy}/{layers_per_graph}/"
                                 f"{schedule}/{offset}/{repeat}") if args.nsight else None
                        times = run_group(prefill, (decode_graph, decode_logits), streams, incumbent, history,
                                          schedule, trace)
                        peaks = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                        state = Cohort(prefill.state.token, prefill.state.cache)
                        prefix = prefill_digest(state, prefill.first)
                        path.use_prefill = False
                        continuation = advance(model, state)
                        after = digest((continuation, state.token, *[t for kv in cache_views(state.cache) for t in kv]))
                        decoded = [digest(pair) for pair in history]
                        incumbent.check_length(args.steps)
                        exact = (prefix, after, decoded, incumbent_digest(incumbent, args.steps)) == reference[index]
                        del continuation
                        rows.append({"model": model.config.model_type, "offset": offset, "repeat": repeat,
                                     "seed": args.seed, "trial": "warmup" if repeat == 0 else "timing",
                                     "layers_per_graph": layers_per_graph, "prefill_graphs": len(prefill.graphs),
                                     "schedule": schedule, "prefill_mode": policy, "incumbent_steps": args.steps,
                                     "native_cap_mib": args.cap_mib,
                                     "baseline_allocated_bytes": variant_baseline[0],
                                     "baseline_reserved_bytes": variant_baseline[1],
                                     "prefill_pool_bytes": reserved, "capture_peak_reserved_bytes": capture_peak,
                                     "peak_allocated_bytes": peaks[0], "peak_reserved_bytes": peaks[1],
                                     "bitwise_equal": exact, **times})
            print(f"{model.config.model_type} {policy} {layers_per_graph}: offset {offset}", flush=True)
        del prefill, views, storage, state, layer, keys, values
        torch.cuda.empty_cache()
        write_csv(args.output, rows)
    if any(not row["bitwise_equal"] for row in rows):
        raise AssertionError("Layered service produced a mismatch; see raw rows")


if __name__ == "__main__":
    main()
