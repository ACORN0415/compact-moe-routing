"""Capture matched full-model mixed prefill/decode with stable input and KV buffers."""

import argparse
from pathlib import Path
import random

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cache_views, cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts, make_prefill_cache
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_kv_graph_mixed_service import BACKGROUND, INCUMBENTS, pool_reserved
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hybrid_tiles import EPILOGUE, MAPPED, joint_step, restore_incumbents
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance


MODES = ("separate_first_slot", "joint_sorted", "joint_sorted_ids_only",
         "no_cat_fill_tail", "virtual_joint_tiles")


def cache_storage_shape(cache, capacity):
    keys = cache.layers[0].keys
    return len(cache.layers), 2, *keys.shape[:-2], capacity, keys.shape[-1]


def bind_inputs(inputs, backing, path, arena):
    prompt, incumbent_token = inputs
    cache = (make_prefill_cache(path, "arena_uniform", backing[0].shape[-2], backing[0]) if arena else
             bind_cache(backing[0], 0))
    return Cohort(prompt, cache), Cohort(incumbent_token, bind_cache(backing[1], backing[1].shape[-2] - 1))


def rejected(args, status, **metrics):
    write_csv(args.output, [{
        "checkpoint": args.model.name, "mode": "|".join(args.modes), "prefill_tokens": args.prefill_tokens,
        "incumbents": args.incumbents, "incumbent_context": args.incumbent_context, "seed": args.seed,
        "offset_pair": "|".join(map(str, args.offsets)), "native_cap_mib": args.cap_mib,
        "kv_arena": args.kv_arena, "fc2_panel": args.fc2_panel, "external_workspace_mib": args.external_mib,
        "panel_candidates": "|".join(map(str, args.fc2_panels or ())),
        "final_token_experts_only": args.final_token_experts_only, "donate_residual": args.donate_residual,
        "reuse_input_panel": args.reuse_input_panel, "virtual_tail": args.virtual_tail,
        "combine_block": args.combine_block, "combine_column_major": args.combine_column_major,
        "status": status, **metrics,
    }])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), default=32)
    parser.add_argument("--prefill-tokens", type=int, required=True)
    parser.add_argument("--incumbents", type=int, default=INCUMBENTS)
    parser.add_argument("--incumbent-context", type=int, default=BACKGROUND)
    panel_options = parser.add_mutually_exclusive_group()
    panel_options.add_argument("--fc2-panel", type=int)
    panel_options.add_argument("--fc2-panels", type=int, nargs="+", help="Panel widths considered for each layer")
    parser.add_argument("--kv-arena", choices=("external", "external_plan", "borrow"),
                        help="Place scratch in future KV, or use external scratch with the same or an external-only plan")
    parser.add_argument("--external-mib", type=float, help="Planning limit for external FC1 and FC2 slabs")
    parser.add_argument("--cap-mib", type=int)
    parser.add_argument("--offsets", nargs=2, type=int, default=(253952, 282624))
    parser.add_argument("--modes", nargs="+", choices=MODES + MAPPED + EPILOGUE, default=MODES)
    parser.add_argument("--seed", type=int, default=863)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--final-token-experts-only", action="store_true",
                        help="Run final-layer experts only for the arrival row whose logits are returned")
    parser.add_argument("--donate-residual", action="store_true",
                        help="Use the final expert combine to overwrite the last-use residuals")
    parser.add_argument("--reuse-input-panel", action="store_true",
                        help="Use normalization buffers after FC1 as the first columns of the FC2 panel")
    parser.add_argument("--virtual-tail", action="store_true",
                        help="Use virtual experts and fused residual for prefill-only tail windows")
    parser.add_argument("--combine-block", type=int, choices=(128, 256, 512, 1024), default=256)
    parser.add_argument("--combine-column-major", action="store_true")
    args = parser.parse_args()
    stage = {"name": "load"}
    try:
        run(args, parser, stage)
    except torch.OutOfMemoryError as error:
        rejected(args, f"oom_{stage['name']}", observed_reserved_bytes=torch.cuda.max_memory_reserved())
        print(f"{args.model.name}: OOM during {stage['name']}: {error}", flush=True)


def run(args, parser, stage):
    length = args.prefill_tokens
    combine_launch = args.combine_block, args.combine_column_major
    if combine_launch != (256, False):
        if any(not m.startswith(("virtual_joint_tiles", "joint_sorted_ids_only")) for m in args.modes):
            parser.error("Combine launch tuning requires the separate-pointer expert paths")
        if args.external_mib is not None and not (args.virtual_tail or args.reuse_input_panel):
            parser.error("With budgeted windows, choose virtual tails to tune every combine launch")
    context = args.incumbent_context
    span = length + args.incumbents * context
    if (length < 1 or context < 1 or not 1 <= args.incumbents <= 8 or min(args.offsets) < 0
            or abs(args.offsets[0] - args.offsets[1]) < span):
        parser.error("Use positive work sizes and disjoint prompt groups")
    if not 0 < args.low_mib < args.high_mib:
        parser.error("Use ordered expert workspace budgets")
    if args.fc2_panel is not None and args.fc2_panel < 1:
        parser.error("FC2 panel width must be positive")
    if args.fc2_panels and (min(args.fc2_panels) < 1 or args.external_mib is None):
        parser.error("Adaptive panels require positive panel widths and an external workspace budget")
    panel = tuple(args.fc2_panels) if args.fc2_panels else args.fc2_panel
    if args.donate_residual and any(mode not in EPILOGUE for mode in args.modes):
        parser.error("Residual donation requires a fused expert epilogue")
    if (args.reuse_input_panel or args.virtual_tail) and (
        not args.donate_residual or args.external_mib is None or any(not m.startswith("virtual") for m in args.modes)
    ):
        parser.error("FC2 input reuse and virtual tails require a budgeted virtual plan with donated residuals")
    borrow = args.kv_arena == "borrow"
    if borrow and (panel is None or any(not mode.startswith(("virtual_joint_tiles", "joint_sorted_ids_only"))
                                                for mode in args.modes)):
        parser.error("Future KV workspace needs a panelled separate-pointer expert policy")
    if args.external_mib is not None and (
        args.external_mib <= 0 or args.kv_arena is None or panel is None
        or any(not mode.startswith(("virtual_joint_tiles", "joint_sorted_ids_only")) for mode in args.modes)
    ):
        parser.error("Window planning needs positive external memory, a KV arena, and separate-pointer expert panels")
    limit = None if args.external_mib is None else int(args.external_mib * 2**19)
    if args.cap_mib is not None:
        cap = args.cap_mib * 2**20
        free, total = torch.cuda.mem_get_info()
        if len(args.modes) != 1 or cap <= 0 or torch.cuda.get_allocator_backend() != "native":
            parser.error("Use one mode and a positive native allocator cap")
        if cap + 512 * 2**20 > free:
            rejected(args, "headroom", device_free_at_admission=free)
            return
        torch.cuda.set_per_process_memory_fraction(cap / total)
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if max(length, context + 1) > model.config.max_position_embeddings:
        parser.error("Workload exceeds the checkpoint context")
    path = KVArenaExperts(model, args.block_m, length, int(args.low_mib * 2**20), int(args.high_mib * 2**20), 256)
    path.fixed_shapes["fixed_lazy_background"] = 512, 256
    decoder = LayerwiseDecoder(model, args.block_m)

    stage["name"] = "reference"
    cases, reference = [], []
    for offset in args.offsets:
        p = prompt_batch(tokens, offset, length, 1)
        b = prompt_batch(tokens, offset + length, context, args.incumbents)
        incumbents, bg_logit = cached_prefill(model, path, b, "fixed_lazy_background", context + 1)
        snapshot = incumbents.token.cpu(), tuple((k.cpu(), v.cpu()) for k, v in cache_views(incumbents.cache))
        del incumbents, bg_logit
        prefill, logits = cached_prefill(model, path, p, "layer_append", length)
        arrival_reference = prefill_digest(prefill, logits)
        if not cases:
            arrival_shape = cache_storage_shape(prefill.cache, length)
        del prefill, logits
        incumbent = restore_incumbents(snapshot)
        path.use_prefill = False
        next_logit = advance(model, incumbent)
        reference.append((arrival_reference, prefill_digest(incumbent, next_logit)))
        if not cases:
            incumbent_shape = cache_storage_shape(incumbent.cache, context + 1)
        cases.append((p, snapshot))
        del incumbent, next_logit
    stage["name"] = "kv_storage"
    first_prompt, (first_token, _) = cases[0]
    inputs = torch.empty_like(first_prompt), torch.empty_like(first_token, device=first_prompt.device)
    torch.cuda.empty_cache()
    backing = tuple(torch.empty(shape, device=first_prompt.device, dtype=model.dtype)
                    for shape in (arrival_shape, incumbent_shape))

    def restore(case, *, poison=False):
        prompt, (token, pairs) = cases[case]
        inputs[0].copy_(prompt)
        inputs[1].copy_(token)
        for storage, (keys, values) in zip(backing[1], pairs, strict=True):
            storage[0, ..., :context, :].copy_(keys)
            storage[1, ..., :context, :].copy_(values)
        if poison:
            backing[0].fill_(float("nan"))
            backing[1][..., context:, :].fill_(float("nan"))

    modes = list(args.modes)
    random.Random(args.seed).shuffle(modes)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured, peaks = {}, {}
    for mode in modes:
        stage["name"] = "warmup"
        with torch.cuda.stream(stream):
            restore(0)
            for _ in range(3):
                joint_step(decoder, bind_inputs(inputs, backing, path, args.kv_arena), mode, None, False,
                           panel, args.kv_arena, limit, final_token_experts_only=args.final_token_experts_only,
                           donate_residual=args.donate_residual, reuse_input_panel=args.reuse_input_panel,
                           virtual_tail=args.virtual_tail, combine_launch=combine_launch)
        stream.synchronize()
        torch.cuda.empty_cache()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stage["name"] = "capture"
        graph = torch.cuda.CUDAGraph()
        windows = []
        with torch.cuda.graph(graph, stream=stream):
            cohorts = bind_inputs(inputs, backing, path, args.kv_arena)
            logits = joint_step(decoder, cohorts, mode, None, False, panel, args.kv_arena, limit, windows,
                                final_token_experts_only=args.final_token_experts_only,
                                donate_residual=args.donate_residual, reuse_input_panel=args.reuse_input_panel,
                                virtual_tail=args.virtual_tail, combine_launch=combine_launch)
        captured[mode] = graph, (cohorts, logits)
        peaks[mode] = (torch.cuda.max_memory_allocated() - resident, pool_reserved(graph),
                       torch.cuda.max_memory_reserved(), windows)

    stage["name"] = "replay"
    rows = []
    with torch.cuda.stream(stream):
        for repeat, index in enumerate((0, 1, 0)):
            for mode, (graph, (cohorts, logits)) in captured.items():
                restore(index, poison=True)
                graph.replay()
                observed = tuple(prefill_digest(state, out) for state, out in zip(cohorts, logits, strict=True))
                if observed != reference[index]:
                    raise AssertionError(f"Graph replay differed for {mode} at offset {args.offsets[index]}")
            timing = time_graphs(captured, args.seed + repeat, 7, 4)
            if args.nsight and repeat == 0:
                with capture_range(True):
                    for mode, (graph, _) in captured.items():
                        label = f"hybrid-panel-graph/{model.config.model_type}/{mode}/{args.offsets[index]}"
                        with torch.cuda.nvtx.range(label):
                            graph.replay()
                            stream.synchronize()
            for mode, (alloc, reserved, process_reserved, windows) in peaks.items():
                rows.append({"model": model.config.model_type, "mode": mode, "offset": args.offsets[index],
                             "input_order": repeat, "seed": args.seed, "prefill_tokens": length,
                             "offset_pair": "|".join(map(str, args.offsets)),
                             "incumbents": args.incumbents, "incumbent_context": context, "block_m": args.block_m,
                             "decoder_layers": len(decoder.layers), "hidden_size": model.config.hidden_size,
                             "fc2_panel": args.fc2_panel if mode.startswith(("virtual_joint_tiles",
                                                                             "joint_sorted_ids_only")) else None,
                             "kv_arena": args.kv_arena, "native_cap_mib": args.cap_mib,
                             "external_workspace_mib": args.external_mib,
                             "window_by_layer": "|".join(str(window) for window, _ in windows),
                             "panel_by_layer": "|".join(str(cols) for _, cols in windows),
                             "panel_candidates": "|".join(map(str, args.fc2_panels or ())),
                             "final_token_experts_only": args.final_token_experts_only,
                             "donate_residual": args.donate_residual, "reuse_input_panel": args.reuse_input_panel,
                             "virtual_tail": args.virtual_tail, "combine_block": args.combine_block,
                             "combine_column_major": args.combine_column_major,
                             "ingress_us": timing[mode], "capture_additional_peak_bytes": alloc,
                             "capture_process_reserved_bytes": process_reserved,
                             "graph_pool_reserved_bytes": reserved, "fixed_kv_bytes": sum(t.nbytes for t in backing),
                             "bitwise_equal": True, "status": "ok"})
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
