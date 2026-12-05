"""Compare matched joint experts for a real prefill and a KV-backed decode step."""

import argparse
from pathlib import Path
import random

import torch
from transformers.cache_utils import Cache

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cache_views, cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts, make_prefill_cache
from experiments.compact_moe_route.bench_kv_graph_capacity import prefill_digest
from experiments.compact_moe_route.bench_kv_graph_mixed_service import BACKGROUND, INCUMBENTS, snapshot_incumbents
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_prefill_decode_tile_capacity import expert_arms
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_overlap import CapacityKVLayer
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill


MODES = ("native_decode_first", "native_prefill_first", "separate_first_slot", "joint_sorted",
         "joint_sorted_ids_only", "no_cat_separate_tiles", "no_cat_fill_tail", "virtual_joint_tiles")

def restore_incumbents(snapshot):
    tokens, kv = snapshot
    layers = [CapacityKVLayer(BACKGROUND + 1) for _ in kv]
    for layer, (keys, values) in zip(layers, kv, strict=True):
        layer.update(keys.cuda(), values.cuda())
    return Cohort(tokens.cuda(), Cache(layers=layers))


def joint_step(decoder, cohorts, mode, ready):
    states = [decoder.inputs(cohort) for cohort in cohorts]
    for layer, block, weights in decoder.layers:
        residuals, routed = zip(*(decoder.route(layer, block, state) for state in states), strict=True)
        outputs = expert_arms(*routed, weights, decoder.block_m)[mode]()
        for state, residual, output in zip(states, residuals, outputs, strict=True):
            decoder.finish_layer(layer, state, residual, output)
        del residuals, routed, outputs, residual, output
    first = decoder.output(states[0], cohorts[0], last_only=True)
    ready[0].record()
    decoded = decoder.output(states[1], cohorts[1])
    ready[1].record()
    return first, decoded


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--prefill-tokens", type=int, default=2048)
    parser.add_argument("--offsets", type=int, nargs="+", default=(266240, 282624))
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--seed", type=int, default=829)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.prefill_tokens, args.repeats) < 1 or not 0 < args.low_mib < args.high_mib:
        parser.error("Use positive workload lengths and ordered expert budgets")
    length = args.prefill_tokens
    span = length + BACKGROUND * INCUMBENTS
    offsets = sorted(set(args.offsets))
    if offsets[0] < 0 or any(right - left < span for left, right in zip(offsets, offsets[1:])):
        parser.error("Use disjoint workload groups")
    model, ids = load_inputs(args.model, args.corpus, offsets[-1] + span)
    if length > model.config.max_position_embeddings:
        parser.error("Prefill exceeds the checkpoint context")
    path = KVArenaExperts(model, args.block_m, length, int(args.low_mib * 2**20), int(args.high_mib * 2**20), 256)
    decoder = LayerwiseDecoder(model, args.block_m)
    if length != BACKGROUND * INCUMBENTS:
        path.fixed_shapes["fixed_lazy_background"] = 512, 256
    rng = random.Random(args.seed)
    rows = []
    for offset in offsets:
        prompt = prompt_batch(ids, offset, length, 1)
        bg = prompt_batch(ids, offset + length, BACKGROUND, INCUMBENTS)
        if length == BACKGROUND * INCUMBENTS:
            snapshot = snapshot_incumbents(model, path, bg, 1)
        else:
            state, first = cached_prefill(model, path, bg, "fixed_lazy_background", BACKGROUND + 1)
            snapshot = state.token.cpu(), tuple((keys.cpu(), values.cpu()) for keys, values in cache_views(state.cache))
            del state, first
        state, first = cached_prefill(model, path, prompt, "layer_append", length)
        background = restore_incumbents(snapshot)
        path.use_prefill = False
        decoded = advance(model, background)
        expected = prefill_digest(state, first), prefill_digest(background, decoded)
        del state, first, background, decoded
        for repeat in range(args.repeats + 1 + int(not args.nsight)):
            modes = list(args.modes)
            rng.shuffle(modes)
            memory = not args.nsight and repeat == args.repeats + 1
            trial = "warmup" if repeat == 0 else ("memory" if memory else "timing")
            with capture_range(args.nsight and repeat > 0):
                for mode in modes:
                    incumbent = restore_incumbents(snapshot)
                    cache = make_prefill_cache(path, "layer_append", length)
                    arriving = Cohort(prompt, cache)
                    ingress, arrival_ready, incumbent_ready = (torch.cuda.Event(enable_timing=True) for _ in range(3))

                    def run():
                        ingress.record()
                        if mode == "native_decode_first":
                            path.use_prefill = False
                            dec = advance(model, incumbent)
                            incumbent_ready.record()
                        if mode.startswith("native"):
                            path.use_prefill = True
                            state, first = prefill(model, prompt, cache=cache)
                            arriving.token = state.token
                            arrival_ready.record()
                            if mode == "native_prefill_first":
                                path.use_prefill = False
                                dec = advance(model, incumbent)
                                incumbent_ready.record()
                            return first, dec
                        return joint_step(decoder, (arriving, incumbent), mode, (arrival_ready, incumbent_ready))

                    (first, decoded), stats = measure(
                        run, f"hybrid-moe/{mode}/{offset}/{repeat}", args.nsight, memory,
                    )
                    actual = prefill_digest(arriving, first), prefill_digest(incumbent, decoded)
                    rows.append({"model": model.config.model_type, "offset": offset, "repeat": repeat,
                                 "seed": args.seed, "trial": trial,
                                 "mode": mode, "prefill_tokens": length, "block_m": args.block_m,
                                 "incumbents": INCUMBENTS, "incumbent_context": BACKGROUND,
                                 "arrival_ready_ms": ingress.elapsed_time(arrival_ready),
                                 "incumbent_ready_ms": ingress.elapsed_time(incumbent_ready),
                                 "bitwise_equal": actual == expected, **stats})
                    path.prefill_cache = None
                    path.arena = None
                    del first, decoded, incumbent, arriving, cache
        write_csv(args.output, rows)
        print(f"{model.config.model_type} hybrid expert serving at offset {offset}", flush=True)
    if any(not row["bitwise_equal"] for row in rows):
        raise AssertionError("Serving traces differed; see raw results")


if __name__ == "__main__":
    main()
