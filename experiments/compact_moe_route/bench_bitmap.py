"""Ablate stable sort, bitmap materialization and implicit ordered combine."""

import argparse
import csv
import math
from functools import partial
from pathlib import Path

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.alphabet_builder import prepare_alphabet_cutoffs
from experiments.compact_moe_route.alphabet_tree_builder import prepare_alphabet_tree
from experiments.compact_moe_route.bench import bytes_used, capture, check_equal
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint, error, peak_bytes
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.bench_routing_storage import (
    bucket_list_config, checkpoint_layouts, coded_route_metrics, maps, time_batched,
)
from experiments.compact_moe_route.bench_sparse_cutoffs import eager_times
from experiments.compact_moe_route.bucket_list import BucketListRoute, prepare_bucket_list
from experiments.compact_moe_route.bitmap_route import (
    BitmapRoute, bitmap_down_slot_order, bitmap_up, combine_bitmap, combine_slot_order, combine_ticket_output,
    prepare_bitmap, prepare_packed_inverse,
    prepare_rank_payload,
)
from experiments.compact_moe_route.bitmap_upstream import upstream_input, upstream_route
from experiments.compact_moe_route.checkpoint_route import CheckpointRoute, combine_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.packed_inverse import PackedInverseRoute
from experiments.compact_moe_route.plane_route import PlaneRoute, prepare_planes
from experiments.compact_moe_route.quotient_route import QuotientRoute
from experiments.compact_moe_route.rank_payload import RankPayloadRoute
from experiments.compact_moe_route.tile_ticket import TicketRoute, prepare_tickets, ticket_output_maps
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse, quotient_preparations
from moe_forward import Route, combine, prepare_route


def compare(inputs, weights, seed, upstream, blocks, slot_output=False, slot_sweep=False, sample_words=(), payload_tiles=(), bucket_lists=(), *, activation="swiglu", staged_select=False, rank_codes=(), ticket_tiles=(),
            batched_timing=False, ticket_output=False, inverse_only=False, packed_inverse=False, ticket_byte_ends=False,
            plane_groups=(), windowed_inverse=(), quotient_bits=(), quotient_directory=(0,), quotient_leaf=(0,), quotient_forecast=(), quotient_slot=(), quotient_relative=(), rounded_cutoffs=False, ef_cutoffs=False, bitmap_cutoffs=(),
            local_cutoffs=(), staged_local_rank=False, local_combine_blocks=(), local_combine_reuse=(),
            ef_bidirectional=False, ef_low_split=False, tree_windows=(), tree_rank_bits=2, tree_cutoff="ef16",
            allocation_only=False, tree_implicit_offsets=False, tree_budget_bits=None, checkpoint_windows=(),
            checkpoint_fused=False, packed_checkpoints=False, adaptive_checkpoints=False, promotion_divisors=(),
            shared_patch_divisors=(), tile_patch_divisors=(), coverage_patch_divisors=(), exchange_patch_divisors=(),
            anchor_budget_eighths=(), balanced_anchor_budget_eighths=(), shifted_anchor_budget_eighths=(), byte_anchor_budget_eighths=(),
            tail_anchor_budget_eighths=(), grouped_anchor_budget_eighths=(), inline_anchor_groups=False):
    if activation not in ("swiglu", "relu"):
        raise ValueError(f"Unsupported expert activation {activation}")
    swiglu = activation == "swiglu"
    a, ids, probs = inputs[:3]
    up, down = weights
    experts = up.shape[0]
    preparations = {
        "stable_sort": lambda: prepare_route(ids, experts, index_layout="mixed", kernel_sort=True),
        "bitmap_materialized": lambda: prepare_bitmap(ids, experts, materialize=True),
        "bitmap_inverse": lambda: prepare_bitmap(ids, experts),
        "bitmap_bidir": lambda: prepare_bitmap(ids, experts, implicit_gather=True),
    }
    if packed_inverse:
        preparations["packed_inverse"] = lambda: prepare_packed_inverse(ids, experts)
    for group in plane_groups:
        preparations[f"planes_{group}"] = lambda group=group: prepare_planes(ids, experts, group_routes=group)
    for window in windowed_inverse:
        preparations[f"windowed_inverse_{window}"] = (
            lambda window=window: prepare_windowed_inverse(ids, experts, tiles_per_window=window)
        )
    uses_anchors = any((anchor_budget_eighths, balanced_anchor_budget_eighths,
                        shifted_anchor_budget_eighths, byte_anchor_budget_eighths, tail_anchor_budget_eighths, grouped_anchor_budget_eighths))
    has_checkpoints = bool(checkpoint_windows or packed_checkpoints or adaptive_checkpoints
                           or promotion_divisors or shared_patch_divisors or tile_patch_divisors
                           or coverage_patch_divisors or exchange_patch_divisors or uses_anchors)
    for layout, opts in checkpoint_layouts(experts, checkpoint_windows, packed=packed_checkpoints,
                                          adaptive=adaptive_checkpoints, promotion_divisors=promotion_divisors,
                                          shared_patch_divisors=shared_patch_divisors,
                                          tile_patch_divisors=tile_patch_divisors,
                                          coverage_patch_divisors=coverage_patch_divisors,
                                          exchange_patch_divisors=exchange_patch_divisors,
                                          anchor_budget_eighths=anchor_budget_eighths,
                                          balanced_anchor_budget_eighths=balanced_anchor_budget_eighths,
                                          shifted_anchor_budget_eighths=shifted_anchor_budget_eighths,
                                          byte_anchor_budget_eighths=byte_anchor_budget_eighths,
                                          tail_anchor_budget_eighths=tail_anchor_budget_eighths,
                                          grouped_anchor_budget_eighths=grouped_anchor_budget_eighths,
                                          inline_anchor_groups=inline_anchor_groups, tokens=ids.shape[0]):
        prep = partial(prepare_checkpoints, ids, experts, **opts)
        preparations[f"checkpoint_{layout}"] = prep
        if checkpoint_fused:
            preparations[f"checkpoint_fused_{layout}"] = prep
    preparations.update(quotient_preparations(
        ids, experts, quotient_bits, quotient_directory, quotient_leaf, quotient_forecast,
        quotient_slot, quotient_relative, rounded_cutoffs, ef_cutoffs, bitmap_cutoffs, local_cutoffs,
        ef_bidirectional=ef_bidirectional, ef_low_split=ef_low_split,
    ))
    if tree_windows:
        preparations["ef16_count"] = partial(prepare_windowed_inverse, ids, experts, tiles_per_window=8,
                                             rank_bits=tree_rank_bits, ef_cutoffs=16, ef_bidirectional=True,
                                             ef_count_samples=True, ef_low_probes=8)
        for window in tree_windows:
            preparations[f"flat_{window}"] = partial(prepare_alphabet_cutoffs, ids, experts, rank_bits=tree_rank_bits,
                                                      window=window, separate_residues=True)
            tree = partial(prepare_alphabet_tree, ids, experts, rank_bits=tree_rank_bits, window=window,
                           cutoff=tree_cutoff, implicit_offsets=tree_implicit_offsets)
            preparations[f"tree_eager_{window}"] = tree
            preparations[f"tree_fused_{window}"] = partial(tree, fused=True)
            preparations[f"tree_bounded_{window}"] = partial(tree, fused=True, bounded=True)
            if tree_budget_bits is not None:
                preparations[f"tree_budgeted_{window}"] = partial(
                    tree, fused=True, bounded=True, assignment_budget_words=math.ceil(ids.numel() * tree_budget_bits / 32),
                )
    local = {name: fn for name, fn in preparations.items()
             if name.startswith("quotient_") and "_local_" in name}
    if staged_local_rank:
        preparations.update({f"{name}_staged_rank": fn for name, fn in local.items()})
    combine_tiles = {}
    for block, tiles in [(block, 1) for block in local_combine_blocks] + [
        (256, tiles) for tiles in local_combine_reuse
    ]:
        for name, fn in local.items():
            variant = f"{name}_fused_{block}x{tiles}"
            preparations[variant] = fn
            combine_tiles[variant] = block, tiles
    if inverse_only:
        preparations["inverse_sort"] = lambda: prepare_route(
            ids, experts, index_layout="mixed", kernel_sort=True, inverse_only=True,
        )
        preparations["inverse_bitmap"] = lambda: prepare_bitmap(ids, experts, materialize=True, inverse_only=True)
    for sample in sample_words:
        preparations[f"bitmap_sample_{sample}"] = (
            lambda sample=sample: prepare_bitmap(ids, experts, implicit_gather=True, sample_words=sample)
        )
    for tile in payload_tiles:
        preparations[f"rank_payload_{tile}"] = (
            lambda tile=tile: prepare_rank_payload(ids, experts, tile_tokens=tile)
        )
    for tile, rows in bucket_lists:
        for code in ("", *rank_codes):
            name = f"bucket_list_{tile}_{rows}" + (f"_{code}" if code else "")
            preparations[name] = (
                lambda tile=tile, rows=rows, code=code: prepare_bucket_list(
                    ids, experts, tile_tokens=tile, sample_rows=rows, code_mode=code,
                )
            )
            if staged_select:
                preparations[name + "_staged_select"] = preparations[name]
    for tile in ticket_tiles:
        if tile * ids.shape[1] <= 256:
            for mode in ("bitmap", "packed", "direct"):
                name = f"ticket_{tile}" + (f"_{mode}" if mode != "bitmap" else "")
                preparations[name] = lambda tile=tile, mode=mode: prepare_tickets(
                    ids, experts, tile_tokens=tile, packed=mode == "packed", direct=mode == "direct",
                )
                if mode == "direct" and ticket_output:
                    preparations[name + "_tile_output"] = preparations[name]
            if ticket_byte_ends and experts <= 16:
                preparations[f"ticket_{tile}_ends"] = lambda tile=tile: prepare_tickets(
                    ids, experts, tile_tokens=tile, direct=True, byte_ends=True,
                )
    if payload_tiles or bucket_lists or ticket_tiles:
        preparations["bitmap_parallel_ranks"] = preparations["bitmap_bidir"]
    if upstream:
        ready = upstream_input(ids, experts)
        preparations["triton_upstream"] = lambda: upstream_route(probs, experts, upstream_input(ids, experts))
        preparations["triton_ready"] = lambda: upstream_route(probs, experts, ready)
    default_gather = preparations["bitmap_bidir"]
    for block in blocks:
        preparations[f"bitmap_bidir_n{block}"] = default_gather
    if slot_output:
        preparations["bitmap_slot_output"] = default_gather
    if slot_sweep:
        for name in ("bitmap_slot_output_n1024", "bitmap_slot_major", "bitmap_slot_major_n1024"):
            preparations[name] = default_gather
    coded_bench = bool(rank_codes or ticket_tiles or inverse_only or packed_inverse
                       or plane_groups or windowed_inverse or quotient_bits or tree_windows
                       or has_checkpoints)
    lookup_ids = ids.to(torch.uint8) if coded_bench else ids
    routes = {name: fn() for name, fn in preparations.items()}
    check_equal(routes["stable_sort"], routes["bitmap_materialized"])
    if upstream:
        check_equal(routes["stable_sort"], routes["triton_upstream"])
    for route in routes.values():
        if (isinstance(route, (RankPayloadRoute, BucketListRoute, TicketRoute, PackedInverseRoute, PlaneRoute,
                              QuotientRoute, CheckpointRoute))
                or isinstance(route, Route) and route.tokens is None):
            select, rank = maps(ids, route)
            reference = routes["stable_sort"]
            torch.testing.assert_close(route.offsets, reference.offsets, rtol=0, atol=0)
            torch.testing.assert_close(select(), reference.tokens.to(torch.int32), rtol=0, atol=0)
            torch.testing.assert_close(rank(), reference.inverse.flatten().to(torch.int32), rtol=0, atol=0)

    def fc1(name, route):
        if (name.endswith("_staged_select")
                or isinstance(route, (TicketRoute, PackedInverseRoute, PlaneRoute, QuotientRoute, CheckpointRoute))
                or isinstance(route, Route) and route.tokens is None):
            tokens = maps(ids, route, output_dtype=routes["stable_sort"].tokens.dtype)[0]()
            return grouped_gemm_direct(a, up, route.offsets, token_ids=tokens, swiglu=swiglu)
        if route.tokens is None:
            return bitmap_up(a, up, route, ids.numel(), swiglu=swiglu)
        return grouped_gemm_direct(a, up, route.offsets, token_ids=route.tokens, swiglu=swiglu)

    def project_ticket_order(token_map, scatter_map, offsets):
        first = grouped_gemm_direct(a, up, offsets, token_ids=token_map, swiglu=swiglu)
        if activation == "relu":
            first.relu_()
        return grouped_gemm_direct(first, down, offsets, output_row_ids=scatter_map)

    def expert_rows(name, route, *, slot_order=False, slot_major=False):
        if name.endswith("_tile_output"):
            return project_ticket_order(*ticket_output_maps(route), route.offsets)
        first = fc1(name, route)
        if activation == "relu":
            first.relu_()
        if slot_order:
            return bitmap_down_slot_order(first, down, route, ids, slot_major=slot_major)
        return grouped_gemm_direct(first, down, route.offsets)

    def reduce(name, source, route):
        if name in combine_tiles:
            block, tiles = combine_tiles[name]
            return combine_bitmap(source, None, probs, route, block=block, column_tiles=tiles,
                                  schedule="parallel_ranks")
        if name.startswith("checkpoint_fused_"):
            return combine_checkpoints(source, ids, probs, route)
        if name.endswith("_staged_rank") or isinstance(route, CheckpointRoute):
            inverse = maps(ids, route, output_dtype=routes["stable_sort"].inverse.dtype)[1]()
            return combine(source, inverse, probs, token_tiles=True)
        if name.endswith("_tile_output"):
            return combine_ticket_output(source, probs, route.codes, route.tile_tokens)
        if name.startswith("bitmap_slot_"):
            return combine_slot_order(source, probs, slot_major="major" in name,
                                      block=1024 if name.endswith("n1024") else 256)
        if isinstance(route, (RankPayloadRoute, BucketListRoute, TicketRoute, PackedInverseRoute, PlaneRoute, QuotientRoute)) or name == "bitmap_parallel_ranks":
            has_code = (isinstance(route, (PackedInverseRoute, PlaneRoute, QuotientRoute))
                        or isinstance(route, (BucketListRoute, TicketRoute)) and route.codes is not None)
            borrowed = isinstance(route, QuotientRoute) and route.uses_router_ids
            read_ids = ids if borrowed else (None if has_code else lookup_ids)
            return combine_bitmap(source, read_ids, probs, route, schedule="parallel_ranks")
        if isinstance(route, BitmapRoute):
            block = int(name.rsplit("_n", 1)[-1]) if name.startswith("bitmap_bidir_n") else 256
            return combine_bitmap(source, lookup_ids, probs, route, block=block)
        return combine(source, route.inverse, probs, token_tiles=True)

    first_reference = fc1("stable_sort", routes["stable_sort"])
    source = expert_rows("stable_sort", routes["stable_sort"])
    expected = combine(source, routes["stable_sort"].inverse, probs)
    slot_source = None
    slot_major_source = None
    if slot_output or slot_sweep:
        order = routes["stable_sort"].inverse.long().view_as(ids)
        slot_source = source.index_select(0, order.flatten())
        if slot_sweep:
            slot_major_source = source.index_select(0, order.T.flatten())

    ticket_sources = {}
    for name, route in routes.items():
        if name.endswith("_tile_output"):
            _, scatter = ticket_output_maps(route)
            ticket_sources[name] = torch.empty_like(source).index_copy_(0, scatter.long(), source)

    def source_for(name):
        if name in ticket_sources:
            return ticket_sources[name]
        if name.startswith("bitmap_slot_major"):
            return slot_major_source
        if name.startswith("bitmap_slot_output"):
            return slot_source
        return source

    def run_expert(name, route):
        return expert_rows(name, route, slot_order=name.startswith("bitmap_slot_"),
                           slot_major=name.startswith("bitmap_slot_major"))

    def total(name, prep):
        route = prep()
        if name.endswith("_tile_output"):
            token_map, scatter_map = ticket_output_maps(route)
            offsets, codes, tile_tokens = route.offsets, route.codes, route.tile_tokens
            del route
            values = project_ticket_order(token_map, scatter_map, offsets)
            del token_map, scatter_map
            return combine_ticket_output(values, probs, codes, tile_tokens)
        return reduce(name, run_expert(name, route), route)

    functions = {
        "prepare": preparations,
        "fc1": {name: lambda name=name, route=route: fc1(name, route) for name, route in routes.items()},
        "expert": {name: lambda name=name, route=route: run_expert(name, route) for name, route in routes.items()},
        "combine": {name: lambda name=name, route=route: reduce(name, source_for(name), route)
                    for name, route in routes.items()},
        "total": {name: lambda name=name, prep=prep: total(name, prep) for name, prep in preparations.items()},
    }
    results = {name: {"method": name, "metadata_bytes": bytes_used(route)} for name, route in routes.items()}
    if uses_anchors:
        for name, route in routes.items():
            directory = route.anchor_directory if isinstance(route, CheckpointRoute) else None
            capacity = route.anchors.numel() if directory is not None else None
            unit = route.anchor_unit_bytes if directory is not None else None
            required = int(directory[-1].item()) * unit if directory is not None else None
            results[name].update(anchor_budget_words=capacity, anchor_required_bytes=required, anchor_unit_bytes=unit,
                                 anchor_required_words=(required + 3) // 4 if required is not None else None,
                                 anchor_fallback=required > 4 * capacity if required is not None else None)
    if tree_windows:
        hf_abs, hf_l2 = error(expected, inputs[3]) if len(inputs) == 4 else (None, None)
        for name, route in routes.items():
            result = results[name]
            mode, used = name, result["metadata_bytes"]
            backend = ""
            if name.startswith("tree_"):
                backend = "bitmap4" if route.cutoffs is None else "ef16"
            if name.startswith(("tree_bounded_", "tree_budgeted_")):
                body = route.words[0].item()
                mode = "tree" if body else backend
                if route.uses_router_ids and not body:
                    mode = "residue"
                    body = (ids.numel() * route.rank_bits + 31) // 32
                if body:
                    used -= route.words.nbytes - 4 * (body + 1)
            elif name.startswith("tree_"):
                mode = "tree" if abs(route.cutoff_interval) & (1 << 17) else backend
            elif name.startswith("flat_"):
                mode = "flat" if route.directory is not None else "ef16"
            result.update(route_mode=mode, used_metadata_bytes=used, reference_max_abs_vs_hf=hf_abs,
                          reference_rel_l2_vs_hf=hf_l2)
            if tree_cutoff != "ef16":
                result["tree_cutoff"] = backend
    if tree_budget_bits is not None or has_checkpoints:
        for name, route in routes.items():
            borrowed = isinstance(route, CheckpointRoute) or isinstance(route, QuotientRoute) and route.uses_router_ids
            results[name]["borrowed_router_id_bytes"] = ids.nbytes if borrowed else 0
    if coded_bench:
        for name, route in routes.items():
            result = results[name]
            result.update(coded_route_metrics(lookup_ids, route, forecast_metrics=bool(quotient_forecast or quotient_slot or quotient_relative)))
            result["resident_index_bytes"] += result.get("borrowed_router_id_bytes", 0)
    for stage, calls in functions.items():
        graphs = {}
        eager_stage = bool(tree_windows) and stage in ("prepare", "total")
        for name, call in calls.items():
            if allocation_only or eager_stage:
                output = call()
            else:
                graph, output = capture(call)
                graph.replay()
                graphs[name] = graph
            if stage != "prepare":
                expected_output = expected
                if stage == "fc1":
                    expected_output = first_reference
                if stage == "expert":
                    expected_output = source_for(name)
                exact = torch.equal(output.view(torch.int16), expected_output.view(torch.int16))
                max_abs, rel_l2 = (0.0, 0.0) if exact else error(output, expected_output)
                normalized_max = (0.0 if exact else
                                  max_abs / expected_output.abs().max().float().clamp_min(1e-12).item())
                payload_format = isinstance(routes[name], (RankPayloadRoute, BucketListRoute, TicketRoute))
                if not exact and (stage == "combine" or not payload_format
                                  or normalized_max > 0.002 or rel_l2 > 0.001):
                    try:
                        assert_bitwise_equal(output, expected_output)
                    except AssertionError as exc:
                        raise AssertionError(f"{name} failed {stage} check: {max_abs=}, {rel_l2=}") from exc
                results[name][f"{stage}_bitwise"] = exact
                results[name][f"{stage}_max_abs"] = max_abs
                results[name][f"{stage}_rel_l2"] = rel_l2
                results[name][f"{stage}_max_abs_over_peak"] = normalized_max
            del output
            results[name][f"{stage}_peak_bytes"] = peak_bytes(call)
        if allocation_only:
            continue
        if eager_stage:
            elapsed_by_method = eager_times(calls)
        else:
            elapsed_by_method = time_batched(calls, seed, repeats=8) if batched_timing else time_calls(graphs, seed)
        for name, elapsed in elapsed_by_method.items():
            results[name][f"{stage}_us"] = elapsed
    return results.values()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=(128, 512, 2048))
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--upstream", action="store_true", help="Include pinned triton_kernels SortTokens")
    parser.add_argument("--combine-blocks", type=int, nargs="+", choices=(128, 512, 1024), default=())
    parser.add_argument("--slot-output", action="store_true", help="Compare FC2 writing directly in token/slot order")
    parser.add_argument("--slot-sweep", action="store_true", help="Also compare slot-major and wider output tiles")
    parser.add_argument("--sample-words", type=int, nargs="+", choices=(2, 4, 8), default=())
    parser.add_argument("--rank-payload", type=int, nargs="+", choices=(32, 64, 128, 256), default=())
    parser.add_argument("--bucket-list", type=bucket_list_config, nargs="+", default=())
    parser.add_argument("--staged-select", action="store_true", help="Time temporary FC1 token indices for bucket lists")
    parser.add_argument("--rank-codes", choices=("escape", "modulo", "exact"), nargs="+", default=())
    parser.add_argument("--ticket-tiles", choices=(32, 64, 128, 256), type=int, nargs="+", default=())
    parser.add_argument("--batched-timing", action="store_true")
    parser.add_argument("--ticket-output", action="store_true")
    parser.add_argument("--inverse-only", action="store_true")
    parser.add_argument("--packed-inverse", action="store_true")
    parser.add_argument("--ticket-byte-ends", action="store_true")
    parser.add_argument("--windowed-inverse", type=int, nargs="+", choices=(2, 4, 8), default=())
    parser.add_argument("--quotient-bits", type=int, choices=range(1, 9), nargs="+", default=())
    parser.add_argument("--quotient-directory", type=int, choices=(0, 1, 2, 4), nargs="+", default=(0,))
    parser.add_argument("--quotient-leaf", type=int, choices=(0, 2, 4, 8, 16), nargs="+", default=(0,))
    parser.add_argument("--quotient-forecast", type=int, choices=(1, 2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-slot", type=int, choices=(1, 2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-relative", type=int, choices=(2, 4, 8, 16), nargs="+", default=())
    parser.add_argument("--rounded-cutoffs", action="store_true")
    parser.add_argument("--ef-cutoffs", nargs="?", type=int, choices=(8, 16, 32), const=32, default=False)
    parser.add_argument("--ef-bidirectional", action="store_true", help="Time both Elias–Fano scan directions")
    parser.add_argument("--ef-low-split", action="store_true", help="Compare nearby Elias–Fano low widths at matched storage")
    parser.add_argument("--bitmap-cutoffs", type=int, choices=(1, 2, 4, 7, 8, 9), nargs="+", default=())
    parser.add_argument("--local-cutoffs", type=int, choices=(128, 256), nargs="+", default=())
    parser.add_argument("--staged-local-rank", action="store_true")
    parser.add_argument("--local-combine-blocks", type=int, choices=(128, 512, 1024), nargs="+", default=())
    parser.add_argument("--local-combine-reuse", type=int, choices=(2, 4), nargs="+", default=())
    parser.add_argument("--tree-windows", type=int, choices=(2048, 16384), nargs="+", default=())
    parser.add_argument("--tree-rank-bits", type=int, choices=(2, 3), default=2)
    parser.add_argument("--tree-cutoff", choices=("ef16", "bitmap4", "smallest"), default="ef16")
    parser.add_argument("--tree-implicit-offsets", action="store_true", help="Use packed tree window and branch descriptors")
    parser.add_argument("--tree-budget-bits", type=float, help="Reserve this many assignment bits per slot")
    parser.add_argument("--checkpoint-windows", type=int, nargs="+", choices=(32, 64, 128, 256, 512), default=())
    parser.add_argument("--checkpoint-fused", action="store_true")
    parser.add_argument("--packed-checkpoints", action="store_true")
    parser.add_argument("--adaptive-checkpoints", action="store_true")
    parser.add_argument("--promotion-divisors", type=int, nargs="+", choices=(8, 16, 32), default=())
    parser.add_argument("--shared-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--tile-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--coverage-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--exchange-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--balanced-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--shifted-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--byte-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--tail-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--grouped-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--inline-anchor-groups", action="store_true",
                        help="Also compare inline group counts for 10 to 63 experts")
    parser.add_argument("--allocation-only", action="store_true", help="Check outputs and allocator peaks without timing")
    args = parser.parse_args()
    if args.inline_anchor_groups and not args.grouped_anchor_budget_eighths:
        parser.error("--inline-anchor-groups requires --grouped-anchor-budget-eighths")
    if args.ef_bidirectional and (not args.ef_cutoffs or not args.quotient_bits):
        parser.error("--ef-bidirectional requires --ef-cutoffs and --quotient-bits")
    if args.ef_low_split and (args.ef_cutoffs not in (8, 16) or not args.quotient_bits):
        parser.error("--ef-low-split requires --ef-cutoffs 8 or 16 and --quotient-bits")
    if args.tree_budget_bits is not None and (not args.tree_windows or not math.isfinite(args.tree_budget_bits)):
        parser.error("--tree-budget-bits requires a finite budget and --tree-windows")
    if args.checkpoint_fused and not (args.checkpoint_windows or args.packed_checkpoints or
                                     args.adaptive_checkpoints or args.promotion_divisors or args.shared_patch_divisors
                                     or args.tile_patch_divisors or args.coverage_patch_divisors or args.exchange_patch_divisors
                                     or args.anchor_budget_eighths or args.balanced_anchor_budget_eighths
                                     or args.shifted_anchor_budget_eighths or args.byte_anchor_budget_eighths
                                     or args.tail_anchor_budget_eighths or args.grouped_anchor_budget_eighths):
        parser.error("--checkpoint-fused requires a checkpoint layout")
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weights, cases = capture_checkpoint(args.model, args.corpus, args.sizes)
    torch.cuda.empty_cache()
    with args.output.open("w", newline="") as file:
        writer = None
        for (split, size), layers in cases.items():
            if size not in args.sizes:
                continue
            for layer, tensors in layers.items():
                for measured in compare(tensors, weights[layer], args.seed, args.upstream,
                                        args.combine_blocks, args.slot_output, args.slot_sweep, args.sample_words,
                                        args.rank_payload, args.bucket_list, staged_select=args.staged_select,
                                        rank_codes=args.rank_codes, ticket_tiles=args.ticket_tiles,
                                        batched_timing=args.batched_timing, ticket_output=args.ticket_output,
                                        inverse_only=args.inverse_only, packed_inverse=args.packed_inverse,
                                        ticket_byte_ends=args.ticket_byte_ends, windowed_inverse=args.windowed_inverse,
                                        quotient_bits=args.quotient_bits, quotient_directory=args.quotient_directory, quotient_leaf=args.quotient_leaf,
                                        quotient_forecast=args.quotient_forecast, quotient_slot=args.quotient_slot,
                                        quotient_relative=args.quotient_relative, rounded_cutoffs=args.rounded_cutoffs, ef_cutoffs=args.ef_cutoffs, bitmap_cutoffs=args.bitmap_cutoffs,
                                        local_cutoffs=args.local_cutoffs, staged_local_rank=args.staged_local_rank,
                                        local_combine_blocks=args.local_combine_blocks,
                                        local_combine_reuse=args.local_combine_reuse,
                                        ef_bidirectional=args.ef_bidirectional, ef_low_split=args.ef_low_split,
                                        tree_windows=args.tree_windows, tree_rank_bits=args.tree_rank_bits,
                                        tree_cutoff=args.tree_cutoff,
                                        allocation_only=args.allocation_only,
                                        tree_implicit_offsets=args.tree_implicit_offsets,
                                        tree_budget_bits=args.tree_budget_bits,
                                        checkpoint_windows=args.checkpoint_windows, checkpoint_fused=args.checkpoint_fused,
                                        packed_checkpoints=args.packed_checkpoints, adaptive_checkpoints=args.adaptive_checkpoints,
                                        promotion_divisors=args.promotion_divisors,
                                        shared_patch_divisors=args.shared_patch_divisors,
                                        tile_patch_divisors=args.tile_patch_divisors,
                                        coverage_patch_divisors=args.coverage_patch_divisors,
                                        exchange_patch_divisors=args.exchange_patch_divisors,
                                        anchor_budget_eighths=args.anchor_budget_eighths,
                                        balanced_anchor_budget_eighths=args.balanced_anchor_budget_eighths,
                                        shifted_anchor_budget_eighths=args.shifted_anchor_budget_eighths,
                                        byte_anchor_budget_eighths=args.byte_anchor_budget_eighths,
                                        tail_anchor_budget_eighths=args.tail_anchor_budget_eighths,
                                        grouped_anchor_budget_eighths=args.grouped_anchor_budget_eighths,
                                        inline_anchor_groups=args.inline_anchor_groups):
                    row = {"model": model, "split": split, "tokens": size, "layer": layer, **measured}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys(), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(f"{model}: {split}, {size} tokens, layer {layer}", flush=True)


if __name__ == "__main__":
    main()
