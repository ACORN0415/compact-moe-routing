"""Replay a real prefill graph alongside KV-backed incumbent decode."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import random

import torch

from experiments.compact_moe_route.bench_decode_graph import StaticStep
from experiments.compact_moe_route.bench_decode_workspace import cache_bytes, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cache_views, cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts
from experiments.compact_moe_route.bench_kv_graph_capacity import capture_slot, prefill_digest
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance


OFFSETS = (196608, 204800)
PROMPT = 2048
INCUMBENTS = 4
BACKGROUND = PROMPT // INCUMBENTS
ORDERS = (
    ("serialized_streams", "incumbent_first"), ("overlap_streams", "incumbent_first"),
    ("serialized_streams", "arrival_first"), ("overlap_streams", "arrival_first"),
)


def snapshot_incumbents(model, path, prompt, steps):
    state, _ = cached_prefill(model, path, prompt, "layer_append", BACKGROUND + steps)
    return state.token.cpu(), tuple((keys.cpu(), values.cpu()) for keys, values in cache_views(state.cache))


def capture_incumbents(model, path, snapshot, steps, stream):
    state = StaticStep(model, snapshot, steps)
    path.use_prefill = False
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            state.restore(snapshot)
            state.run()
        state.restore(snapshot)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        logits = state.run()
    return graph, state, logits


def verify_and_continue(model, path, incoming, incoming_first, incumbent, incumbent_first,
                        next_incumbent, steps, *, verify):
    path.use_prefill = False
    arriving = [prefill_digest(incoming, incoming_first)] if verify else None
    existing = [digest((incumbent.token, incumbent_first))] if verify else None
    for step in range(steps):
        logits = advance(model, incoming)
        if verify:
            arriving.append(digest((incoming.token, logits)))
        del logits
        if step + 1 < steps:
            logits = next_incumbent()
            if verify:
                existing.append(digest((incumbent.token, logits)))
            del logits
    if verify:
        incumbent.check_length(steps)
        arriving.append(prefill_digest(incoming, incoming_first))
        existing.append(digest(tuple(t[..., :BACKGROUND + steps, :]
                                     for layer in incumbent.cache.layers for t in (layer.keys, layer.values))))
    return arriving, existing


def ingress(slot, decode_graph, streams, schedule, order, trace_label):
    start, arriving_done, existing_done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    decode_stream, prefill_stream = streams
    main = torch.cuda.current_stream()
    actions = (
        (decode_graph, decode_stream, existing_done),
        (slot.graph, prefill_stream, arriving_done),
    )
    if order == "arrival_first":
        actions = tuple(reversed(actions))
    with torch.cuda.nvtx.range(trace_label) if trace_label else nullcontext():
        start.record()
        prior_done = None
        for graph, stream, ready in actions:
            with torch.cuda.stream(stream):
                stream.wait_event(start)
                if schedule == "serialized_streams" and prior_done is not None:
                    stream.wait_event(prior_done)
                graph.replay()
                ready.record(stream)
            prior_done = ready
        main.wait_event(arriving_done)
        main.wait_event(existing_done)
        main.synchronize()
    return {
        "arrival_ttft_cuda_ms": start.elapsed_time(arriving_done),
        "incumbent_next_cuda_ms": start.elapsed_time(existing_done),
        "ingress_cuda_ms": max(start.elapsed_time(arriving_done), start.elapsed_time(existing_done)),
    }


def pool_reserved(graph):
    return sum(segment["total_size"] for segment in torch.cuda.memory_snapshot(
        mempool_id=graph.pool(), include_traces=False,
    ))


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
    parser.add_argument("--prefill-mode", choices=("arena_big_borrow", "arena_big_same_schedule"), required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=757)
    parser.add_argument("--offsets", type=int, nargs=2, default=OFFSETS)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("Use positive steps and repeats")
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < 2 * PROMPT:
        parser.error("Use disjoint prompt groups")
    model, ids = load_inputs(args.model, args.corpus, max(args.offsets) + 2 * PROMPT)
    if PROMPT + args.steps > model.config.max_position_embeddings:
        parser.error("Requested decode exceeds the checkpoint context")
    path = KVArenaExperts(model, args.block_m, PROMPT, int(args.low_mib * 2**20), int(args.high_mib * 2**20),
                          args.panel_width, (2048, 1024, 512))
    prompts = [(prompt_batch(ids, offset, PROMPT, 1),
                prompt_batch(ids, offset + PROMPT, BACKGROUND, INCUMBENTS)) for offset in args.offsets]
    snapshots = [snapshot_incumbents(model, path, bg, args.steps) for _, bg in prompts]
    # Establish a reference before two captured graphs and their KV buffers become resident.
    references = []
    for snapshot, (prompt, _) in zip(snapshots, prompts, strict=True):
        state, logits = cached_prefill(model, path, prompt, "layer_append", PROMPT + args.steps)
        incumbent = StaticStep(model, snapshot, args.steps)
        path.use_prefill = False
        first_decoded = incumbent.run()
        reference = verify_and_continue(model, path, state, logits, incumbent, first_decoded,
                                        incumbent.run, args.steps, verify=True)
        references.append(reference)
        del state, logits, incumbent, first_decoded

    streams = torch.cuda.Stream(), torch.cuda.Stream()
    decode_stream, prefill_stream = streams
    prefill_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(prefill_stream):
        for _ in range(3):
            warm = cached_prefill(model, path, prompts[0][0], args.prefill_mode, PROMPT + args.steps)
            shape = warm[0].cache.layers[0].arena.storage.shape
            output_shapes = warm[1].shape, warm[0].token.shape
            del warm
    prefill_stream.synchronize()
    storage = torch.empty(shape, device="cuda", dtype=model.dtype)
    slot = capture_slot(model, path, prompts[0][0], args.prefill_mode, PROMPT + args.steps,
                        storage, output_shapes, prefill_stream, None)
    views = cache_views(slot.state.cache)
    decode_graph, incumbent, incumbent_logits = capture_incumbents(model, path, snapshots[0], args.steps, decode_stream)
    pool = pool_reserved(slot.graph), pool_reserved(decode_graph)
    rng = random.Random(args.seed)
    records = []

    def sample(index, schedule, order, *, verify=False, memory=False, trace_label=None):
        slot.buffer.copy_(prompts[index][0])
        incumbent.restore(snapshots[index])
        incoming = Cohort(slot.state.token, slot.state.cache)
        for layer, (keys, values) in zip(incoming.cache.layers, views, strict=True):
            layer.keys, layer.values = keys, values

        def next_incumbent():
            decode_graph.replay()
            return incumbent_logits

        def request():
            timing = ingress(slot, decode_graph, streams, schedule, order, trace_label)
            traces = verify_and_continue(model, path, incoming, slot.first, incumbent, incumbent_logits,
                                         next_incumbent, args.steps, verify=verify)
            return traces, timing

        (traces, timing), stats = measure(request, schedule, False, memory)
        metrics = {**stats, **timing, "prefill_pool_bytes": pool[0], "decode_pool_bytes": pool[1],
                   "arrival_kv_capacity_bytes": storage.nbytes,
                   "incumbent_kv_capacity_bytes": cache_bytes(incumbent.cache),
                   "peak_active_bytes": torch.cuda.memory_stats()["active_bytes.all.peak"]}
        if not verify:
            reference_arrival, reference_incumbent = references[index]
            tail = tuple(t[..., :BACKGROUND + args.steps, :]
                         for layer in incumbent.cache.layers for t in (layer.keys, layer.values))
            metrics["arrival_retained_exact"] = prefill_digest(incoming, slot.first) == reference_arrival[-1]
            metrics["incumbent_retained_exact"] = (
                digest((incumbent.token, incumbent_logits)) == reference_incumbent[-2]
                and digest(tail) == reference_incumbent[-1]
            )
        return traces, metrics

    for i in range(len(args.offsets)):
        for schedule, order in ORDERS:
            actual, _ = sample(i, schedule, order, verify=True)
            if actual != references[i]:
                raise AssertionError(f"Mixed replay differs from eager references at {i}/{schedule}/{order}")

    with capture_range(args.nsight):
        for i, offset in enumerate(args.offsets):
            for repeat in range(args.repeats + int(not args.nsight)):
                modes = list(ORDERS)
                rng.shuffle(modes)
                for schedule, order in modes:
                    label = (f"kv-graph-prefill/{model.config.model_type}/mixed_{order}/{schedule}/2/"
                             f"{offset}/{repeat}") if args.nsight else None
                    memory = repeat == args.repeats
                    _, stats = sample(i, schedule, order, memory=memory, trace_label=label)
                    records.append({"model": model.config.model_type, "offset": offset, "seed": args.seed,
                                    "repeat": repeat, "prefill_mode": args.prefill_mode, "replay": schedule,
                                    "submission": order, "trial": "nsight" if args.nsight else
                                    ("memory" if memory else "timing"), "steps": args.steps,
                                    "full_trace_prechecked": True,
                                    "bitwise_equal": stats["arrival_retained_exact"] and stats["incumbent_retained_exact"],
                                    **stats})
            print(f"{model.config.model_type} mixed graph ingress exact at {offset}", flush=True)
    write_csv(args.output, records)


if __name__ == "__main__":
    main()
