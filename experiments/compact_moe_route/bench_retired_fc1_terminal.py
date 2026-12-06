"""Compare exact FC2 terminal row bands on real checkpoint routes and weights."""

import argparse
from bisect import bisect_left
from pathlib import Path
from random import Random

import torch
import triton

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort
from experiments.compact_moe_route.retired_norm_workspace import plan_retired_norm, run_retired_norm
from experiments.compact_moe_route.workspace_retired_fc1 import terminal_band


def checkpoint_inputs(model, sequence, indices):
    decoder = LayerwiseDecoder(model, 16)
    config = model.config
    width = decoder.body.layers[0].self_attn.head_dim
    backing = torch.empty((len(decoder.layers), 2, 1, config.num_key_value_heads, sequence.shape[-1], width),
                          device=model.device, dtype=model.dtype)
    state = decoder.inputs(Cohort(sequence, bind_cache(backing, 0)))
    fixtures = {}
    for i, (layer, block, weights) in enumerate(decoder.layers):
        residual, (normalized, ids, probs) = decoder.route(layer, block, state)
        if i in indices:
            scale = layer.residual_multiplier if decoder.granite else 1.0
            fixtures[i] = (normalized.contiguous(), ids.contiguous(), probs.contiguous(),
                           residual.view_as(normalized), weights, scale)
        if i == max(indices):
            break
        decoder.finish_layer(layer, state, residual, block.experts(normalized, ids, probs))
    return fixtures


def sample_layer(fixtures, args, layer_id, family):
    seed, seed_ids, seed_probs, residual_seed, weights, scale = fixtures[0]
    tokens, hidden = seed.shape
    experts, intermediate, _ = weights[1].shape
    top_k = seed_ids.shape[-1]
    plan = plan_retired_norm(tokens, hidden, intermediate, experts, top_k, args.chunk,
                             int(args.budget_mib * 2**20), "prefix", tiled_route=True)
    stripes = [(stripe.end - stripe.first) * top_k for stripe in plan.stripes]
    terminal = tuple(terminal_band(rows, intermediate, hidden, stripe.width, 16, 128)
                     for rows, stripe in zip(stripes, plan.stripes, strict=True))
    if not any(terminal):
        raise ValueError("The tuned shape has no profitable terminal row geometry")
    cells = max((rows - band.first_rows) * band.width for rows, band in zip(stripes, terminal, strict=True) if band)
    normalized, residual = torch.empty_like(seed), torch.empty_like(residual_seed)
    source, source_residual = torch.empty_like(seed), torch.empty_like(residual_seed)
    ids, probs = torch.empty_like(seed_ids), torch.empty_like(seed_probs)
    arms = ("columns", "columns_repeat", "disjoint", "retired")

    def restore(address):
        row_input, route, coefficients, residual_input, _, _ = fixtures[address]
        source.copy_(row_input)
        source_residual.copy_(residual_input)
        ids.copy_(route)
        probs.copy_(coefficients)

    def forward(arm, *, audit=False):
        normalized.copy_(source)
        residual.copy_(source_residual)
        scratch = seed.new_empty(plan.external_elements + 8)
        scratch[-8:].fill_(91)
        spare = seed.new_empty(cells) if arm == "disjoint" else None
        maps = (ids.new_empty(plan.route_capacity, dtype=torch.uint16),
                ids.new_empty(experts, dtype=torch.int32),
                ids.new_empty(plan.route_capacity, dtype=torch.uint16))
        run_retired_norm(normalized, ids, probs, weights, residual, plan, 16, scale, scratch[:-8], maps,
                         tiled_route=True, terminal_bands=terminal if arm in ("retired", "disjoint") else None,
                         disjoint_terminal=spare, audit_terminal=audit)
        return residual, scratch[-8:]

    peaks = {}
    for arm in arms:
        restore(0)
        torch.cuda.empty_cache()
        peaks[arm] = peak_bytes(lambda arm=arm: forward(arm))
    graphs = {arm: capture(lambda arm=arm: forward(arm)) for arm in arms}
    for address in (0, 1, 0):
        restore(address)
        expected = forward("columns")[0].clone()
        for arm, (graph, (result, guard)) in graphs.items():
            result.fill_(float("nan"))
            guard.fill_(-9)
            graph.replay()
            assert_bitwise_equal(result, expected)
            assert bool((guard == 91).all())
            if arm in ("retired", "disjoint"):
                assert_bitwise_equal(forward(arm, audit=True)[0], expected)
    within_expert_tile = []
    for _, fixture_ids, *_ in fixtures:
        ids_by_token = fixture_ids.cpu().to(torch.int64)
        partial_cuts = 0
        for stripe, band in zip(plan.stripes, terminal, strict=True):
            if band is None:
                continue
            local = ids_by_token[stripe.first:stripe.end].reshape(-1)
            ends = torch.bincount(local, minlength=experts).cumsum(0).tolist()
            for cut in band.stops[:-1]:
                expert = bisect_left(ends, cut)
                start = ends[expert - 1] if expert else 0
                partial_cuts += ends[expert] != cut and (cut - start) % 16 != 0
        within_expert_tile.append(partial_cuts)
    baseline_calls = sum(triton.cdiv(hidden, stripe.width) for stripe in plan.stripes)
    reduced_fc2 = sum(triton.cdiv(hidden, stripe.width) if band is None else band.column // stripe.width + len(band.stops)
                      for stripe, band in zip(plan.stripes, terminal, strict=True))
    reduced_combine = sum(triton.cdiv(hidden, stripe.width) if band is None else band.column // stripe.width + 1
                          for stripe, band in zip(plan.stripes, terminal, strict=True))
    geometry = "|".join(f"{t.column}:{t.width}:{'/'.join(map(str,t.stops))}" if t is not None else "-"
                        for t in terminal)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin, end = events
    rng = Random(args.seed + layer_id)
    order = list(arms)
    with capture_range(args.nsight):
        for repeat in range(args.blocks):
            for address in (repeat % 2, 1 - repeat % 2):
                restore(address)
                rng.shuffle(order)
                for position, arm in enumerate(order):
                    graph, _ = graphs[arm]
                    label = f"retired-fc1/{family}/{args.tokens}/{layer_id}/{address}/{arm}"
                    with torch.cuda.nvtx.range(label):
                        begin.record()
                        for _ in range(args.burst):
                            graph.replay()
                        end.record()
                        end.synchronize()
                    candidate = arm in ("retired", "disjoint")
                    yield dict(model=family, tokens=tokens, offset=args.offsets[address], layer=layer_id, arm=arm,
                               position=position, block=repeat, burst=args.burst,
                               gpu_us=begin.elapsed_time(end) * 1000 / args.burst, eager_additional_peak_bytes=peaks[arm],
                               theoretical_external_bytes=plan.allocated_bytes, disjoint_buffer_bytes=2*cells if arm == "disjoint" else 0,
                               block_m=16, column_panel_widths="|".join(str(x.width) for x in plan.stripes),
                               terminal_geometry=geometry, partial_expert_tile_cuts=within_expert_tile[address],
                               fc2_calls=reduced_fc2 if candidate else baseline_calls,
                               combine_calls=reduced_combine if candidate else baseline_calls,
                               all_terminal_slots_residual_and_scratch_guard_exact=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget-mib", required=True, type=float)
    parser.add_argument("--chunk", required=True, type=int)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--burst", type=int, default=8)
    parser.add_argument("--offsets", type=int, nargs=2, default=(169984, 240640))
    parser.add_argument("--seed", type=int, default=509)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if (not 0 < args.chunk <= args.tokens or min(args.burst, args.blocks) <= 0
            or min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < args.tokens):
        parser.error("Use valid chunks and disjoint positive prompt lengths")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + args.tokens)
    depth = model.config.num_hidden_layers
    layers = sorted(set(args.layers if args.layers is not None else (0, depth // 2, depth - 1)))
    if min(layers) < 0 or max(layers) >= depth or args.tokens > model.config.max_position_embeddings:
        parser.error("Use the checkpoint's supported layers and context length")
    ExpertPath(model, False)
    cases = [checkpoint_inputs(model, prompt_batch(corpus, off, args.tokens, 1), layers) for off in args.offsets]
    rows = [row for layer in layers for row in sample_layer([case[layer] for case in cases], args, layer,
                                                            model.config.model_type)]
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
