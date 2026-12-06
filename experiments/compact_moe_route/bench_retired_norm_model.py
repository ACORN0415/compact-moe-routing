"""Compare local and cumulative reuse of dead normalization rows in FP16 prefill."""

import argparse
from math import ceil
from pathlib import Path
from random import Random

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
from experiments.compact_moe_route.retired_fc1_live import LiveDecode
from experiments.compact_moe_route.retired_norm_workspace import plan_retired_norm, run_retired_norm
from experiments.compact_moe_route.workspace_retired_fc1 import terminal_band
from experiments.compact_moe_route.workspace_output import Schedule as OutputSchedule
from experiments.compact_moe_route.workspace_output import plan_workspace, round_allocation, run_output_workspace


def paired_samples(graphs, blocks, restore, burst, live):
    rng = Random(697)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for block in range(blocks):
        for address in (block % 2, 1 - block % 2):
            if live is not None:
                live.restore(address)
            order = list(graphs)
            rng.shuffle(order)
            for position, mode in enumerate(order):
                restore(address)
                if live is not None:
                    wave = live.sample(graphs[mode][0], address, burst)
                    yield address, mode, wave["prefill_ms"] * 1000, block, position, wave
                else:
                    start.record()
                    for _ in range(burst):
                        graphs[mode][0].replay()
                    end.record()
                    end.synchronize()
                    yield address, mode, start.elapsed_time(end) * 1000 / burst, block, position, {}


def compare(model, prompt_bank, schedules, block_m, samples, replays, profile, native_cap, tiled_route,
            paired_blocks, paired_burst, live):
    config = model.config
    layers = config.num_hidden_layers
    hidden, heads = config.hidden_size, config.num_key_value_heads
    head_dim = getattr(config, "head_dim", None) or hidden // config.num_attention_heads
    tokens = prompt_bank[0].shape[1]
    decoder = LayerwiseDecoder(model, block_m)
    experts = decoder.layers[0][2][1].shape[0]
    prompt = prompt_bank[0].clone()
    backing = torch.empty((layers, 2, 1, heads, tokens, head_dim), device=model.device, dtype=model.dtype)

    terminal_by_mode = {
        name: tuple(terminal_band((stripe.end - stripe.first) * config.num_experts_per_tok,
                                  decoder.layers[0][2][1].shape[1], hidden, stripe.width, block_m, 128)
                    for stripe in plan.stripes)
        for name, plan in schedules.items()
        if name.removesuffix("_repeat").removesuffix("_disjoint").endswith("_terminal")
    }
    spare_sizes = {
        name: max(((stripe.end - stripe.first) * config.num_experts_per_tok - band.first_rows) * band.width
                  for stripe, band in zip(schedules[name].stripes, bands, strict=True) if band)
        for name, bands in terminal_by_mode.items() if name.removesuffix("_repeat").endswith("_disjoint")
    }
    if any(not any(bands) for bands in terminal_by_mode.values()):
        raise ValueError("A terminal schedule requires at least one feasible reused FC1 tail")

    def forward(plan, mode=None):
        state = Cohort(prompt, bind_cache(backing, 0))
        if plan is None:
            return prefill(model, prompt, cache=state.cache)
        scratch = torch.empty(plan.external_elements, device=model.device, dtype=model.dtype)
        spare = (torch.empty(spare_sizes[mode], device=model.device, dtype=model.dtype)
                 if mode in spare_sizes else None)
        direct_donation = isinstance(plan, OutputSchedule)
        if not direct_donation:
            maps = (torch.empty(plan.route_capacity, device=model.device, dtype=torch.uint16),
                    torch.empty(experts, device=model.device, dtype=torch.int32),
                    torch.empty(plan.route_capacity, device=model.device, dtype=torch.uint16))
        inputs = decoder.inputs(state)
        for layer, block, weights in decoder.layers:
            residual, (activation, ids, probs) = decoder.route(layer, block, inputs)
            if direct_donation:
                expert_output = run_output_workspace(
                    activation, ids, probs, weights, plan, block_m, donate_input=True, external_scratch=scratch,
                    route_prepare="tiled_lent" if tiled_route else "existing",
                )
                decoder.finish_layer(layer, inputs, residual, expert_output)
                del expert_output
            else:
                scale = layer.residual_multiplier if decoder.granite else 1.0
                inputs.hidden = run_retired_norm(activation, ids, probs, weights, residual.view(-1, hidden),
                                                  plan, block_m, scale, scratch, maps,
                                                  tiled_route=tiled_route,
                                                  terminal_bands=terminal_by_mode.get(mode),
                                                  disjoint_terminal=spare).view_as(residual)
            del activation, ids, probs, residual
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
        warm = forward(plan, mode)
        del warm
        result, stats = measure(lambda: forward(plan, mode), mode, False, True)
        memory[mode] = {key: value for key, value in stats.items() if key.endswith("_bytes")}
        del result
    apply_cap("graph_construction")
    try:
        for mode, plan in schedules.items():
            restore(0)
            graphs[mode] = capture(lambda: forward(plan, mode))
        construction_peak = measured_peaks()
    finally:
        if native_cap is not None:
            torch.cuda.set_per_process_memory_fraction(1.0)
    def observation(mode, address, elapsed, replay_peak, wave):
        plan = schedules[mode]
        sizes, widths, meta, loans = plan_geometry(plan)
        bands = terminal_by_mode.get(mode, (None for _ in widths))
        gathers = sum(ceil(hidden / w) if band is None else band.column // w + 1
                      for w, band in zip(widths, bands, strict=True))
        return dict(address=address, mode=mode, whole_prefill_us=elapsed, tokens_per_s=tokens * 1e6 / elapsed,
                    layer_peak_estimate_bytes=plan.allocated_bytes + round_allocation(2 * spare_sizes.get(mode, 0)),
                    metadata_allocation_bytes=meta, terminal_disjoint_bytes=2 * spare_sizes.get(mode, 0),
                    external_scratch_bytes=plan.external_elements * 2,
                    tokens_per_chunk="|".join(map(str, sizes)),
                    panel_cols="|".join(map(str, widths)),
                    combine_launches_per_layer=gathers, paired_burst=paired_burst,
                    norm_chunks=loans,
                    native_cap_bytes=native_cap, graph_peak_allocated_bytes=construction_peak[0],
                    graph_peak_reserved_bytes=construction_peak[1], replay_peak_allocated_bytes=replay_peak[0],
                    replay_peak_reserved_bytes=replay_peak[1], tiled_route=tiled_route,
                    logits_and_kv_exact=True, profiled=profile,
                    incumbent_decode_exact=True if live else "",
                    incumbent_kv_backing_bytes=live.backing.nbytes if live else 0,
                    incumbent_decode_steps=live.steps if live else 0, **wave, **memory[mode])

    for replay, address in enumerate((0, 1, 0)):
        restore(address)
        expected = prefill_digest(*forward(None))
        for graph, output in graphs.values():
            restore(address)
            if live is None:
                graph.replay()
            else:
                live.restore(address)
                live.one_wave(graph, address)
                live.verify(address)
            assert prefill_digest(*output) == expected
        if replay == 2 or paired_blocks:
            continue
        if live is not None:
            live.restore(address)
        apply_cap("timed_replay")
        try:
            if live is None:
                times = {name: (time, {}) for name, time
                         in time_graphs(graphs, 769 + address, samples, replays).items()}
            else:
                waves = {name: live.sample(graph, address, samples * replays)
                         for name, (graph, _) in graphs.items()}
                times = {name: (wave["prefill_ms"] * 1000, wave) for name, wave in waves.items()}
            replay_peak = measured_peaks()
        finally:
            if native_cap is not None:
                torch.cuda.set_per_process_memory_fraction(1.0)
        for mode in schedules:
            elapsed, wave = times[mode]
            yield observation(mode, address, elapsed, replay_peak, wave)

    if paired_blocks:
        apply_cap("paired_replay")
        measurements = list(paired_samples(graphs, paired_blocks, restore, paired_burst, live))
        replay_peak = measured_peaks()
        for address, mode, elapsed, block, position, wave in measurements:
            yield dict(**observation(mode, address, elapsed, replay_peak, wave), replay_block=block, order_in_block=position)
    if profile:
        restore(1)
        if live is not None:
            live.restore(1)
        with capture_range(True):
            for mode, plan in schedules.items():
                sizes, widths, _, _ = plan_geometry(plan)
                bands = terminal_by_mode.get(mode, (None for _ in widths))
                panels = sum(ceil(hidden / w) if band is None else band.column // w + 1
                             for w, band in zip(widths, bands, strict=True))
                label = f"output-workspace/{config.model_type}/validation/{tokens}/769/0/{mode}/{len(sizes)}/{panels}p/{layers}"
                graph, _ = graphs[mode]
                with torch.cuda.nvtx.range(label):
                    if live is None:
                        graph.replay()
                        torch.cuda.synchronize()
                    else:
                        live.one_wave(graph, 1)


def plan_geometry(plan):
    if isinstance(plan, OutputSchedule):
        return ([chunk.stop - chunk.start for chunk in plan.chunks], [chunk.panel_cols for chunk in plan.chunks],
                plan.allocated_bytes - round_allocation(2 * plan.external_elements), 0)
    return ([stripe.end - stripe.first for stripe in plan.stripes], [stripe.width for stripe in plan.stripes],
            plan.metadata_bytes, sum(stripe.norm_start is not None for stripe in plan.stripes))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--sweep-chunks", type=int, nargs="+", help="Tune local and cumulative schedules over these chunks")
    parser.add_argument("--tiled-route", action="store_true")
    parser.add_argument("--donation-panels", type=int, nargs="+", help="Compare full normalized-input donation at these widths")
    parser.add_argument("--offsets", type=int, nargs=2, default=(147456, 221184))
    parser.add_argument("--block-m", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--external-chunks", type=int, nargs="+", default=(256, 384, 448))
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--only", metavar="MODE")
    parser.add_argument("--pair", nargs=2, metavar=("LOCAL", "CANDIDATE"))
    parser.add_argument("--paired-blocks", type=int, default=12)
    parser.add_argument("--paired-burst", type=int, default=1)
    parser.add_argument("--terminal-fc1", action="store_true", help="Add terminal FC2 bands to the prefix schedules")
    parser.add_argument("--native-cap-mib", type=int)
    parser.add_argument("--live-decode-steps", type=int, default=0)
    parser.add_argument("--live-prefix", type=int, default=768)
    parser.add_argument("--live-offsets", nargs=2, type=int, default=(102400, 151552))
    args = parser.parse_args()
    if (min(args.tokens, args.samples, args.replays, args.paired_burst) < 1 or min(args.offsets) < 0
            or abs(args.offsets[1] - args.offsets[0]) < args.tokens):
        parser.error("Use disjoint input fixtures and positive run sizes")
    if args.pair and (args.only or args.native_cap_mib or args.nsight
                      or args.pair[0] == args.pair[1] or args.paired_blocks < 1):
        parser.error("Pair two distinct modes without an individual cap or profiling")
    length = max(args.offsets) + args.tokens
    if args.live_decode_steps < 0:
        parser.error("The decode step count must be nonnegative")
    if args.live_decode_steps:
        if (args.live_prefix < 1 or min(args.live_offsets) < 0
                or abs(args.live_offsets[1] - args.live_offsets[0]) < args.live_prefix):
            parser.error("Use two separate incumbent prompt windows")
        length = max(length, max(args.live_offsets) + args.live_prefix)
    model, corpus = load_inputs(args.model, args.corpus, length)
    config = model.config
    native_cap = None if args.native_cap_mib is None else args.native_cap_mib * 2**20
    if native_cap is not None and (args.only is None or args.nsight or torch.cuda.get_allocator_backend() != "native"
                                  or not 0 < native_cap <= torch.cuda.mem_get_info()[1]):
        parser.error("Use one mode on the native allocator for a nonprofiled reservation cap")
    if (args.tokens > config.max_position_embeddings or args.live_decode_steps
            and args.live_prefix + args.live_decode_steps > config.max_position_embeddings):
        parser.error("The prompts must fit the checkpoint context")
    ExpertPath(model, False)
    decoder = LayerwiseDecoder(model, args.block_m)
    experts, intermediate, hidden = decoder.layers[0][2][1].shape
    budget = int(args.budget * 2**20)
    shape = (args.tokens, hidden, intermediate, experts, config.num_experts_per_tok)
    def plan(chunk, mode):
        return plan_retired_norm(*shape, chunk, budget, mode, tiled_route=args.tiled_route)

    if args.sweep_chunks:
        schedules = {f"{mode}_{chunk}": plan(chunk, mode)
                     for chunk in args.sweep_chunks for mode in ("local", "prefix")}
    else:
        schedules = {mode: plan(args.chunk, mode) for mode in ("local", "prefix", "matched")}
    for chunk in args.external_chunks:
        schedules[f"external_{chunk}"] = plan(chunk, "external")
    for width in args.donation_panels or ():
        schedules[f"donate_{width}"] = plan_workspace(*shape, width, budget, reuse=False, donate_input=True)
    if args.terminal_fc1:
        prefix_schedules = {name: plan for name, plan in schedules.items() if name.startswith("prefix")}
        schedules.update({name + "_terminal": plan for name, plan in prefix_schedules.items()})
        schedules.update({name + "_terminal_disjoint": plan for name, plan in prefix_schedules.items()})
    if args.only is not None:
        if args.only not in schedules:
            parser.error("Select one of the supplied schedule names")
        schedules = {args.only: schedules[args.only]}
    if args.pair:
        local, candidate = args.pair
        if any(mode not in schedules for mode in args.pair):
            parser.error("Select two of the supplied schedule names")
        schedules = {local: schedules[local], f"{local}_repeat": schedules[local], candidate: schedules[candidate]}
    prompts = [prompt_batch(corpus, offset, args.tokens, 1) for offset in args.offsets]
    live = None
    if args.live_decode_steps:
        incumbent_prompts = [prompt_batch(corpus, offset, args.live_prefix, 1) for offset in args.live_offsets]
        live = LiveDecode(model, incumbent_prompts, args.live_decode_steps)
    rows = [dict(model=config.model_type, offset=args.offsets[row["address"]], expert_cap_bytes=budget,
                 block_m=args.block_m, **row)
            for row in compare(model, prompts, schedules, args.block_m, args.samples, args.replays, args.nsight, native_cap,
                               args.tiled_route, args.paired_blocks if args.pair else 0, args.paired_burst, live)]
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
