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
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor, write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_prefill_decode_tile_capacity import expert_arms
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_overlap import CapacityKVLayer
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill
from experiments.compact_moe_route.hybrid_expert_tiles import (
    _check_donated_residuals, hybrid_experts, joint_sorted_inputs, reusable_panel_columns,
)
from experiments.compact_moe_route.workspace_output import workspace_sizes


MODES = ("native_decode_first", "native_prefill_first", "separate_first_slot", "joint_sorted",
         "joint_sorted_ids_only", "no_cat_separate_tiles", "no_cat_fill_tail", "virtual_joint_tiles")
MAPPED = ("joint_sorted_ids_only_mapped", "virtual_joint_tiles_mapped")
EPILOGUE = ("joint_sorted_ids_only_epilogue", "virtual_joint_tiles_epilogue",
            "joint_sorted_ids_only_mapped_epilogue", "virtual_joint_tiles_mapped_epilogue")


def restore_incumbents(snapshot):
    tokens, kv = snapshot
    layers = [CapacityKVLayer(keys.shape[-2] + 1) for keys, _ in kv]
    for layer, (keys, values) in zip(layers, kv, strict=True):
        layer.update(keys.cuda(), values.cuda())
    return Cohort(tokens.cuda(), Cache(layers=layers))


def workspace_parts(m, n, avail):
    take_both = avail >= m + n
    take_act = take_both or (avail >= m and (m >= n or avail < n))
    take_panel = take_both or (avail >= n and not take_act)
    return take_act, take_panel


def select_hybrid_window(limit, avail, rows, incumbent_rows, top, intermediate, width, reusable=0):
    candidates = tuple(sorted({w for w in (rows, 2048, 1536, 1024, 768, 512, 256, 128, 64, 32) if w <= rows},
                              reverse=True))
    for window in candidates:
        m, n = workspace_sizes(window + incumbent_rows, top, intermediate, max(0, width - reusable))
        use_act, use_panel = workspace_parts(m, n, avail)
        if (0 if use_act else m) + (0 if use_panel else n) <= limit:
            return window
    raise ValueError("The scratch budget cannot fit the smallest joint expert window")


def select_hybrid_geometry(limit, avail, rows, incumbent_rows, top, intermediate, hidden, panels, reusable=0):
    choices = []
    for panel in sorted({min(width, hidden) for width in panels}):
        try:
            window = select_hybrid_window(limit, avail, rows, incumbent_rows, top, intermediate, panel, reusable)
        except ValueError:
            continue
        windows = (rows + window - 1) // window
        panels_per_window = (hidden + panel - 1) // panel
        choices.append((windows, panels_per_window, -window, -panel))
    if not choices:
        raise ValueError("The scratch budget cannot fit any joint expert geometry")
    _, _, window, panel = min(choices)
    return -window, -panel


def borrow_panel_workspace(arena, layer, routed, weights, width):
    a, d = (item[0] for item in routed)
    top = routed[0][1].shape[1]
    rows = a.shape[0] + d.shape[0]
    intermediate, hidden = weights[1].shape[1:]
    width = min(width, hidden)
    m, n = workspace_sizes(rows, top, intermediate, width)
    tail = arena.scratch_after(layer, m + n)
    take_act, take_panel = workspace_parts(m, n, tail.numel())
    activation = tail[:rows * top * intermediate].view(rows * top, intermediate) if take_act else None
    panel = tail[(m if take_act else 0):][:rows * top * width].view(rows * top, width) if take_panel else None
    return activation, panel


def budgeted_experts(primary, decode, residuals, weights, block, panel_width, arena, layer, limit, placement,
                     *, mapped, virtual, scale, epilogue, donate_residual=False, reuse_input_panel=False,
                     virtual_tail=False, combine_launch=(256, False)):
    a, ids, _ = primary
    intermediate, hidden = weights[1].shape[1:]
    rows, incumbent_rows, top = a.shape[0], decode[0].shape[0], ids.shape[1]
    adaptive = isinstance(panel_width, tuple)
    panel = min(max(panel_width) if adaptive else panel_width, hidden)
    if (reuse_input_panel or virtual_tail) and (not virtual or not donate_residual):
        raise ValueError("Reusing normalized input requires virtual experts and separate residual output")
    reusable = reusable_panel_columns(hidden, top, panel) if reuse_input_panel else 0
    possible = sum(workspace_sizes(rows + incumbent_rows, top, intermediate, panel - reusable))
    tail = arena.scratch_after(layer, possible)
    shared = (tail,) if placement == "borrow" else ()
    readonly = (*primary[1:], *decode[1:], *weights)
    if donate_residual:
        _check_donated_residuals(residuals, (a, decode[0], *readonly), shared)
    if reuse_input_panel:
        _check_donated_residuals((a, decode[0]), (*residuals, *readonly), shared)
    available = 0 if placement == "external_plan" else tail.numel()
    if adaptive:
        window, panel = select_hybrid_geometry(limit, available, rows, incumbent_rows, top, intermediate, hidden,
                                               panel_width, reusable)
    else:
        window = select_hybrid_window(limit, available, rows, incumbent_rows, top, intermediate, panel, reusable)

    first = tuple(value[:window] for value in primary)
    external_width = max(0, panel - reusable)
    parts = (borrow_panel_workspace(arena, layer, (first, decode), weights, external_width)
             if placement == "borrow" else (None, None))
    skips = (residuals[0][:window], residuals[1]) if epilogue else None
    project = hybrid_experts if virtual else joint_sorted_inputs
    options = {"compact_grid": True, "reuse_input_panel": reuse_input_panel} if virtual else {}
    cropped, decoded = project(first, decode, weights, block, mapped=mapped, residuals=skips,
                               residual_scale=scale, panel_width=panel, workspace=parts,
                               donate_residual=donate_residual, combine_launch=combine_launch, **options)
    if window == a.shape[0]:
        return (cropped, decoded), (window, panel)
    if not donate_residual:
        a[:window].copy_(cropped)
        decoded = decoded.clone()
    del cropped
    for start in range(window, a.shape[0], window):
        stop = min(start + window, a.shape[0])
        chunk = tuple(value[start:stop] for value in primary)
        if reuse_input_panel or virtual_tail:
            empty_decode = tuple(x[:0] for x in decode)
            parts = (borrow_panel_workspace(arena, layer, (chunk, empty_decode), weights, external_width)
                     if placement == "borrow" else (None, None))
            skip = residuals[0][start:stop], residuals[1][:0]
            hybrid_experts(chunk, empty_decode, weights, block, fill_tail=False, residuals=skip, residual_scale=scale,
                           panel_width=panel, workspace=parts, donate_residual=True,
                           reuse_input_panel=reuse_input_panel, _prefill_only=True, combine_launch=combine_launch)
            continue
        sizes = workspace_sizes(stop - start, ids.shape[1], intermediate, panel)
        layout = workspace_parts(*sizes, tail.numel()) if placement == "borrow" else (False, False)
        full_route_donor(*chunk, weights, panel, block, scratch=tail if any(layout) else None,
                         pack_workspace=True, scratch_parts=layout if any(layout) else (True, True))
        if epilogue:
            if scale != 1.0:
                chunk[0].mul_(scale)
            skip = residuals[0][start:stop]
            torch.add(skip, chunk[0], out=skip if donate_residual else chunk[0])
    output = residuals if donate_residual else (a, decoded)
    return output, (window, panel)


def joint_step(decoder, cohorts, mode, ready, incumbent_first, panel_width=None, placement=None, limit=None,
               windows=None, *, final_token_experts_only=False, donate_residual=False, reuse_input_panel=False,
               virtual_tail=False, combine_launch=(256, False)):
    states = [decoder.inputs(cohort) for cohort in cohorts]
    epilogue = mode in EPILOGUE
    pointer_path = mode.startswith(("virtual_joint_tiles", "joint_sorted_ids_only"))
    for index, (layer, block, weights) in enumerate(decoder.layers):
        residuals, routed = zip(*(decoder.route(layer, block, state) for state in states), strict=True)
        if final_token_experts_only and index == len(decoder.layers) - 1:
            # Every key and value has been written by attention. Only the last arrival row feeds returned logits.
            residuals = residuals[0][:, -1:], residuals[1]
            routed = tuple(tensor[-1:] for tensor in routed[0]), routed[1]
        if limit is not None:
            scale = layer.residual_multiplier if decoder.granite else 1.0
            skips = tuple(r.flatten(0, 1) for r in residuals) if epilogue else None
            outputs, geometry = budgeted_experts(*routed, skips, weights, decoder.block_m, panel_width,
                                                 cohorts[0].cache.layers[0].arena, index, limit, placement,
                                                 mapped="_mapped" in mode, virtual=mode.startswith("virtual"),
                                                 scale=scale, epilogue=epilogue, donate_residual=donate_residual,
                                                 reuse_input_panel=reuse_input_panel, virtual_tail=virtual_tail,
                                                 combine_launch=combine_launch)
            if windows is not None:
                windows.append(geometry)
            del skips
        elif epilogue or (pointer_path and (panel_width is not None or combine_launch != (256, False))):
            scale = layer.residual_multiplier if decoder.granite else 1.0
            skips = tuple(r.flatten(0, 1) for r in residuals) if epilogue else None
            mapped = "_mapped" in mode
            scratch = (borrow_panel_workspace(cohorts[0].cache.layers[0].arena, index, routed, weights, panel_width)
                       if placement == "borrow" else (None, None))
            if mode.startswith("virtual"):
                outputs = hybrid_experts(*routed, weights, decoder.block_m, compact_grid=True,
                                         mapped=mapped, residuals=skips, residual_scale=scale, panel_width=panel_width,
                                         workspace=scratch, donate_residual=donate_residual, combine_launch=combine_launch)
            else:
                outputs = joint_sorted_inputs(*routed, weights, decoder.block_m, mapped=mapped,
                                              residuals=skips, residual_scale=scale, panel_width=panel_width,
                                              workspace=scratch, donate_residual=donate_residual,
                                              combine_launch=combine_launch)
            del skips, scratch
        else:
            outputs = expert_arms(*routed, weights, decoder.block_m, include_mapped=mode in MAPPED)[mode]()
        for state, residual, output in zip(states, residuals, outputs, strict=True):
            if epilogue:
                state.hidden = output.view_as(residual)
            else:
                decoder.finish_layer(layer, state, residual, output)
        del residuals, routed, outputs, residual, output
    outputs = [None, None]
    for i in ((1, 0) if incumbent_first else (0, 1)):
        outputs[i] = decoder.output(states[i], cohorts[i], last_only=i == 0)
        if ready is not None:
            ready[i].record()
    return outputs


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
    panel_options = parser.add_mutually_exclusive_group()
    panel_options.add_argument("--fc2-panel", type=int)
    panel_options.add_argument("--fc2-panels", type=int, nargs="+", help="Panel widths considered for each layer")
    parser.add_argument("--kv-arena", choices=("external", "external_plan", "borrow"),
                        help="Place scratch in future KV, or use external scratch with the same or an external-only plan")
    parser.add_argument("--external-mib", type=float, help="Planning limit for external FC1 and FC2 slabs")
    parser.add_argument("--offsets", type=int, nargs="+", default=(266240, 282624))
    parser.add_argument("--modes", choices=MODES + MAPPED + EPILOGUE, nargs="+", default=MODES)
    parser.add_argument("--incumbent-head-first", action="store_true")
    parser.add_argument("--seed", type=int, default=829)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.prefill_tokens, args.repeats) < 1 or not 0 < args.low_mib < args.high_mib:
        parser.error("Use positive workload lengths and ordered expert budgets")
    if args.fc2_panel is not None and args.fc2_panel < 1:
        parser.error("FC2 panel width must be positive")
    if args.fc2_panels and (min(args.fc2_panels) < 1 or args.external_mib is None):
        parser.error("Adaptive panels require positive panel widths and an external workspace budget")
    panel = tuple(args.fc2_panels) if args.fc2_panels else args.fc2_panel
    if args.kv_arena == "borrow" and (panel is None or any(
        not mode.startswith(("virtual_joint_tiles", "joint_sorted_ids_only")) for mode in args.modes
    )):
        parser.error("Future KV workspace needs a panelled separate-pointer expert policy")
    if args.external_mib is not None and (
        args.external_mib <= 0 or args.kv_arena is None or panel is None
        or any(not mode.startswith(("virtual_joint_tiles", "joint_sorted_ids_only")) for mode in args.modes)
    ):
        parser.error("Window planning needs positive external memory, a KV arena, and separate-pointer expert panels")
    limit = None if args.external_mib is None else int(args.external_mib * 2**19)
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
                    cache = make_prefill_cache(path, "arena_uniform" if args.kv_arena else "layer_append", length)
                    arriving = Cohort(prompt, cache)
                    ingress, arrival_ready, incumbent_ready = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                    windows = []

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
                        return joint_step(decoder, (arriving, incumbent), mode, (arrival_ready, incumbent_ready),
                                          args.incumbent_head_first, panel, args.kv_arena, limit, windows)

                    (first, decoded), stats = measure(
                        run, f"hybrid-moe/{mode}/{offset}/{repeat}", args.nsight, memory,
                    )
                    actual = prefill_digest(arriving, first), prefill_digest(incumbent, decoded)
                    rows.append({"model": model.config.model_type, "offset": offset, "repeat": repeat,
                                 "seed": args.seed, "trial": trial,
                                 "mode": mode, "prefill_tokens": length, "block_m": args.block_m,
                                 "incumbents": INCUMBENTS, "incumbent_context": BACKGROUND,
                                 "kv_arena": args.kv_arena,
                                 "external_workspace_mib": args.external_mib,
                                 "window_by_layer": "|".join(str(window) for window, _ in windows),
                                 "panel_by_layer": "|".join(str(cols) for _, cols in windows),
                                 "panel_candidates": "|".join(map(str, args.fc2_panels or ())),
                                 "fc2_panel": args.fc2_panel if mode.startswith(("virtual_joint_tiles",
                                                                                 "joint_sorted_ids_only")) else None,
                                 "incumbent_head_first": args.incumbent_head_first,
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
