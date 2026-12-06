"""Compare local and cumulative reuse of dead normalization rows in FP16 prefill."""

import argparse
from math import ceil
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.retired_norm_workspace import plan_retired_norm, run_retired_norm


def compare(model, prompt_bank, schedules, block_m, samples, replays, profile, native_cap):
    config = model.config
    layers = config.num_hidden_layers
    hidden, heads = config.hidden_size, config.num_key_value_heads
    head_dim = getattr(config, "head_dim", None) or hidden // config.num_attention_heads
    tokens = prompt_bank[0].shape[1]
    decoder = LayerwiseDecoder(model, block_m)
    experts = decoder.layers[0][2][1].shape[0]
    prompt = prompt_bank[0].clone()
    backing = torch.empty((layers, 2, 1, heads, tokens, head_dim), device=model.device, dtype=model.dtype)

    def forward(plan):
        state = Cohort(prompt, bind_cache(backing, 0))
        if plan is None:
            return prefill(model, prompt, cache=state.cache)
        scratch = torch.empty(plan.external_elements, device=model.device, dtype=model.dtype)
        maps = (torch.empty(plan.route_capacity, device=model.device, dtype=torch.uint16),
                torch.empty(experts, device=model.device, dtype=torch.int32),
                torch.empty(plan.route_capacity, device=model.device, dtype=torch.uint16))
        inputs = decoder.inputs(state)
        for layer, block, weights in decoder.layers:
            residual, (activation, ids, probs) = decoder.route(layer, block, inputs)
            scale = layer.residual_multiplier if decoder.granite else 1.0
            inputs.hidden = run_retired_norm(activation, ids, probs, weights, residual.view(-1, hidden),
                                              plan, block_m, scale, scratch, maps).view_as(residual)
        logits = decoder.output(inputs, state, last_only=True)
        return state, logits

    def restore(address):
        prompt.copy_(prompt_bank[address])
        backing.fill_(float("nan"))

    def apply_cap(stage):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if native_cap is not None:
            print(f"retired_norm_cap_stage {stage}", flush=True)
            if torch.cuda.memory_reserved() > native_cap:
                raise torch.OutOfMemoryError("Resident storage exceeds the native reservation cap")
            torch.cuda.set_per_process_memory_fraction(native_cap / torch.cuda.mem_get_info()[1])

    def measured_peaks():
        allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        if native_cap is not None:
            assert reserved <= native_cap
        return allocated, reserved

    memory, graphs = {}, {}
    for mode, plan in schedules.items():
        restore(0)
        warm = forward(plan)
        del warm
        result, stats = measure(lambda: forward(plan), mode, False, True)
        memory[mode] = {key: value for key, value in stats.items() if key.endswith("_bytes")}
        del result
    apply_cap("graph_construction")
    try:
        for mode, plan in schedules.items():
            restore(0)
            graphs[mode] = capture(lambda: forward(plan))
        construction_peak = measured_peaks()
    finally:
        if native_cap is not None:
            torch.cuda.set_per_process_memory_fraction(1.0)
    for replay, address in enumerate((0, 1, 0)):
        restore(address)
        expected = prefill_digest(*forward(None))
        for graph, output in graphs.values():
            restore(address)
            graph.replay()
            assert prefill_digest(*output) == expected
        if replay == 2:
            continue
        apply_cap("timed_replay")
        try:
            times = time_graphs(graphs, 769 + address, samples, replays)
            replay_peak = measured_peaks()
        finally:
            if native_cap is not None:
                torch.cuda.set_per_process_memory_fraction(1.0)
        for mode, plan in schedules.items():
            widths = [stripe.width for stripe in plan.stripes]
            yield dict(address=address, mode=mode, whole_prefill_us=times[mode], tokens_per_s=tokens * 1e6 / times[mode],
                       layer_peak_estimate_bytes=plan.allocated_bytes, metadata_allocation_bytes=plan.metadata_bytes,
                       external_scratch_bytes=plan.external_elements * 2,
                       tokens_per_chunk="|".join(str(stripe.end - stripe.first) for stripe in plan.stripes),
                       panel_cols="|".join(map(str, widths)), combine_launches_per_layer=sum(ceil(hidden / w) for w in widths),
                       norm_chunks=sum(stripe.norm_start is not None for stripe in plan.stripes),
                       native_cap_bytes=native_cap, graph_peak_allocated_bytes=construction_peak[0],
                       graph_peak_reserved_bytes=construction_peak[1], replay_peak_allocated_bytes=replay_peak[0],
                       replay_peak_reserved_bytes=replay_peak[1],
                       logits_and_kv_exact=True, profiled=profile, **memory[mode])
    if profile:
        restore(1)
        with capture_range(True):
            for mode, plan in schedules.items():
                panels = sum(ceil(hidden / stripe.width) for stripe in plan.stripes)
                label = f"output-workspace/{config.model_type}/validation/{tokens}/769/0/{mode}/{len(plan.stripes)}/{panels}p/{layers}"
                graph, _ = graphs[mode]
                with torch.cuda.nvtx.range(label):
                    graph.replay()
                    torch.cuda.synchronize()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--offsets", type=int, nargs=2, default=(147456, 221184))
    parser.add_argument("--block-m", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--external-chunks", type=int, nargs="+", default=(256, 384, 448))
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--only", metavar="MODE")
    parser.add_argument("--native-cap-mib", type=int)
    args = parser.parse_args()
    if (min(args.tokens, args.samples, args.replays) < 1 or min(args.offsets) < 0
            or abs(args.offsets[1] - args.offsets[0]) < args.tokens):
        parser.error("Use disjoint input fixtures and positive run sizes")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + args.tokens)
    config = model.config
    native_cap = None if args.native_cap_mib is None else args.native_cap_mib * 2**20
    if native_cap is not None and (args.only is None or args.nsight or torch.cuda.get_allocator_backend() != "native"
                                  or not 0 < native_cap <= torch.cuda.mem_get_info()[1]):
        parser.error("Use one mode on the native allocator for a nonprofiled reservation cap")
    if args.tokens > config.max_position_embeddings:
        parser.error("The prompts must fit the checkpoint context")
    ExpertPath(model, False)
    decoder = LayerwiseDecoder(model, args.block_m)
    experts, intermediate, hidden = decoder.layers[0][2][1].shape
    budget = int(args.budget * 2**20)
    shape = (args.tokens, hidden, intermediate, experts, config.num_experts_per_tok)
    schedules = {mode: plan_retired_norm(*shape, args.chunk, budget, mode) for mode in ("local", "prefix", "matched")}
    for chunk in args.external_chunks:
        schedules[f"external_{chunk}"] = plan_retired_norm(*shape, chunk, budget, "external")
    if args.only is not None:
        if args.only not in schedules:
            parser.error("Select local, prefix, matched or a supplied external chunk")
        schedules = {args.only: schedules[args.only]}
    prompts = [prompt_batch(corpus, offset, args.tokens, 1) for offset in args.offsets]
    rows = [dict(model=config.model_type, offset=args.offsets[row["address"]], expert_cap_bytes=budget,
                 block_m=args.block_m, **row)
            for row in compare(model, prompts, schedules, args.block_m, args.samples, args.replays, args.nsight, native_cap)]
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
