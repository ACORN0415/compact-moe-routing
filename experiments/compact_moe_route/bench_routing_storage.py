"""Compare physical route sizes, GPU preparation, and both mapping directions."""

import argparse
import csv
import random
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import _bitmap_token_select
from experiments.compact_moe_route.bench import bytes_used, capture
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.bitmap_route import BitmapRoute, _rank, prepare_bitmap, prepare_packed_inverse, prepare_rank_payload
from experiments.compact_moe_route.bucket_list import BucketListRoute, _coded_rank, _list_rank, _list_select, prepare_bucket_list
from experiments.compact_moe_route.checkpoint_route import CheckpointRoute, expand_checkpoints
from experiments.compact_moe_route.packed_inverse import PackedInverseRoute, expand_packed_inverse
from experiments.compact_moe_route.plane_route import PlaneRoute, expand_planes
from experiments.compact_moe_route.quotient_route import QuotientRoute, expand_quotients
from experiments.compact_moe_route.rank_payload import RankPayloadRoute, _payload_rank, _payload_select
from experiments.compact_moe_route.tile_ticket import TicketRoute, expand_tickets, prepare_tickets
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse, quotient_preparations
from moe_forward import Route, prepare_route


@triton.jit
def _copy_map(source, destination, size: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(source + index, index < size, 0)
    tl.store(destination + index, value, index < size)


@triton.jit
def _invert_map(inverse, destination, size: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = tl.load(inverse + index, valid, 0).to(tl.int32)
    tl.store(destination + row, index // top_k, valid)


@triton.jit
def _select_map(source, words, bases, ends, destination, size: tl.constexpr,
                word_count: tl.constexpr,
                sample_words: tl.constexpr, block: tl.constexpr, payload_tokens: tl.constexpr = 0,
                anchors=None, select_sample_rows: tl.constexpr = -1):
    expert = tl.program_id(0)
    start = tl.load(ends + expert - 1, expert > 0, 0)
    end = tl.load(ends + expert)
    for step in range(tl.cdiv(end - start, block)):
        row = start + step * block + tl.arange(0, block)
        if select_sample_rows >= 0:
            token = _list_select(words, bases, anchors, expert, row, row < end, word_count,
                                 payload_tokens, size, select_sample_rows)
        elif payload_tokens:
            token = _payload_select(words, bases, ends, expert, row, row < end, word_count, payload_tokens)
        elif source is None:
            token = _bitmap_token_select(words, bases, expert, row, row < end, word_count, sample_words)
        else:
            token = tl.load(source + row, row < end, 0)
        tl.store(destination + row, token, (row < end) & (row < size))


@triton.jit
def _rank_map(ids, words, bases, destination, size: tl.constexpr, top_k: tl.constexpr,
              word_count: tl.constexpr, sample_words: tl.constexpr, block: tl.constexpr,
              ends=None, payload_tokens: tl.constexpr = 0, list_route: tl.constexpr = False,
              code_mode: tl.constexpr = "", expert_bits: tl.constexpr = 0):
    index = tl.program_id(0) * block + tl.arange(0, block)
    expert = tl.load(ids + index, index < size, 0).to(tl.int32)
    if code_mode != "":
        row = _coded_rank(words, bases, ends, expert, index // top_k, index < size,
                          word_count, payload_tokens, expert_bits, code_mode)
    elif list_route:
        row = _list_rank(words, bases, ends, expert, index // top_k, index < size, word_count, payload_tokens)
    elif payload_tokens:
        row = _payload_rank(words, bases, ends, expert, index // top_k, index < size, word_count, payload_tokens)
    else:
        row = _rank(words, bases, expert, index // top_k, word_count, index < size, sample_words)
    tl.store(destination + index, row, index < size)


def checkpoint_layouts(experts, windows, *, packed=False, adaptive=False, promotion_divisors=(),
                       shared_patch_divisors=(), tile_patch_divisors=(), coverage_patch_divisors=(),
                       exchange_patch_divisors=(), anchor_budget_eighths=(), balanced_anchor_budget_eighths=(),
                       shifted_anchor_budget_eighths=(), byte_anchor_budget_eighths=(), tail_anchor_budget_eighths=(),
                       grouped_anchor_budget_eighths=(), inline_anchor_groups=False, tokens=None):
    for window in windows:
        yield str(window), dict(window_tokens=window)
    if packed:
        yield "packed_512", dict(window_tokens=512, packed=True)
    if adaptive:
        yield "adaptive_512", dict(window_tokens=512, adaptive=True)
    anchor_layouts = {}
    policies = (("predictive", anchor_budget_eighths), ("balanced", balanced_anchor_budget_eighths),
                ("shifted", shifted_anchor_budget_eighths), ("byte", byte_anchor_budget_eighths),
                ("tail", tail_anchor_budget_eighths), ("grouped", grouped_anchor_budget_eighths))
    if any(budgets for _, budgets in policies):
        blocks = triton.cdiv(tokens, 512)
        sampled = experts * triton.cdiv((blocks - 1) // 4, 2)
        for policy, budgets in policies:
            for eighths in budgets:
                budget = (2 * blocks * experts * eighths // 8 - 2 * experts) // 4
                name = f"{policy}_{eighths}of8"
                options = dict(anchor_budget_words=max(sampled, min(8192, budget)), balanced_anchors=policy != "predictive",
                               shifted_anchors=policy in ("shifted", "byte", "tail", "grouped"),
                               byte_anchors=policy in ("byte", "tail", "grouped"),
                               tail_scratch=policy in ("tail", "grouped"), grouped_anchors=policy == "grouped")
                anchor_layouts[name] = options
                yield name, dict(window_tokens=512, adaptive=True, **options)
                if policy == "grouped" and inline_anchor_groups and 10 <= experts <= 63:
                    inline_name = f"grouped_inline_{eighths}of8"
                    inline_options = dict(options, inline_anchor_groups=True)
                    anchor_layouts[inline_name] = inline_options
                    yield inline_name, dict(window_tokens=512, adaptive=True, **inline_options)
    for divisor in promotion_divisors:
        limit = min(31, triton.cdiv(experts, divisor))
        yield f"promoted_d{divisor}", dict(window_tokens=512, adaptive=True, promotion_limit=limit)
    for policy, divisors in (("shared", shared_patch_divisors), ("tile", tile_patch_divisors),
                             ("coverage", coverage_patch_divisors), ("exchange", exchange_patch_divisors)):
        for divisor in divisors:
            blocks = triton.cdiv(tokens, 512)
            capacity = min(blocks * min(31, experts), triton.cdiv(blocks * experts, divisor))
            name = f"{policy}_d{divisor}"
            options = dict(window_tokens=512, adaptive=True, shared_patch_capacity=capacity,
                           tile_aware=policy != "shared", coverage_aware=policy in ("coverage", "exchange"),
                           exchange_aware=policy == "exchange")
            yield name, options
            if policy == "exchange":
                for layout, anchor_options in anchor_layouts.items():
                    yield f"{name}_{layout}", dict(options, **anchor_options)


def maps(ids, route, *, output_dtype=torch.int32):
    size = ids.numel()
    block = 128
    grid = (triton.cdiv(size, block),)
    output = torch.empty(size, dtype=output_dtype, device=ids.device)
    if isinstance(route, CheckpointRoute):
        def select():
            return expand_checkpoints(ids, route, output, expert_order=True)

        def rank():
            return expand_checkpoints(ids, route, output, expert_order=False)
    elif isinstance(route, PackedInverseRoute):
        def select():
            return expand_packed_inverse(route, output, ids.shape[1], expert_order=True)

        def rank():
            return expand_packed_inverse(route, output, ids.shape[1], expert_order=False)
    elif isinstance(route, QuotientRoute):
        def select():
            return expand_quotients(route, output, ids.shape[1], expert_order=True, ids=ids)

        def rank():
            return expand_quotients(route, output, ids.shape[1], expert_order=False, ids=ids)
    elif isinstance(route, PlaneRoute):
        def select():
            return expand_planes(route, output, ids.shape[1], expert_order=True)

        def rank():
            return expand_planes(route, output, ids.shape[1], expert_order=False)
    elif isinstance(route, TicketRoute):
        def select():
            return expand_tickets(route, output, expert_order=True)

        def rank():
            return expand_tickets(route, output, expert_order=False)
    elif isinstance(route, (BitmapRoute, RankPayloadRoute, BucketListRoute)):
        list_route = isinstance(route, BucketListRoute)
        if list_route:
            words, word_count = route.positions, route.bases.shape[1]
            sample_words, payload_tokens = 1, route.tile_tokens
        elif isinstance(route, RankPayloadRoute):
            words, word_count = route.payload, route.bases.shape[1]
            sample_words, payload_tokens = 1, route.tile_tokens
        else:
            words, word_count = route.words, route.words.shape[1]
            sample_words, payload_tokens = route.sample_words, 0

        def select():
            _select_map[(route.offsets.numel(),)](
                None, words, route.bases, route.offsets, output, size,
                word_count, sample_words, block, payload_tokens,
                anchors=route.select_buckets if list_route else None,
                select_sample_rows=route.sample_rows if list_route else -1,
            )
            return output

        def rank():
            _rank_map[grid](
                route.codes if list_route and route.codes is not None else ids,
                words, route.bases, output, size, ids.shape[1], word_count,
                sample_words, block, ends=route.offsets, payload_tokens=payload_tokens, list_route=list_route,
                code_mode=route.code_mode if list_route else "", expert_bits=(route.offsets.numel() - 1).bit_length(),
            )
            return output
    else:
        def select():
            if route.tokens is None:
                _invert_map[grid](route.inverse, output, size, ids.shape[1], block)
            else:
                _select_map[(route.offsets.numel(),)](
                    route.tokens, None, None, route.offsets, output, size, 0, 1, block,
                )
            return output

        def rank():
            _copy_map[grid](route.inverse, output, size, block)
            return output
    return select, rank


def bucket_list_config(text):
    try:
        tokens, rows = map(int, text.split("/"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use TOKENS/ROWS for bucket-list sizes") from exc
    if tokens not in (32, 64, 128, 256) or rows not in (0, 8, 16, 32):
        raise argparse.ArgumentTypeError("Expected TOKENS in 32,64,128,256 and ROWS in 0,8,16,32")
    return tokens, rows


def capture_batched_timing(call, repeats):
    """Return a replay timer with events and all repeats inside the graph."""
    call()
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        start.record()
        for _ in range(repeats):
            call()
        end.record()

    def replay():
        graph.replay()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / repeats

    return replay


def time_batched(calls, seed, repeats=32):
    graphs = {name: capture_batched_timing(call, repeats) for name, call in calls.items()}
    samples = {name: [] for name in graphs}
    rng = random.Random(seed)
    for _ in range(9):
        replay_order = list(graphs)
        rng.shuffle(replay_order)
        for name in replay_order:
            samples[name].append(graphs[name]())
    return {name: statistics.median(values) for name, values in samples.items()}


def external_expert_id_bytes(ids, route):
    if isinstance(route, BucketListRoute) and route.codes is not None:
        return 0
    if isinstance(route, (BitmapRoute, BucketListRoute, RankPayloadRoute)):
        return ids.numel() * ids.element_size()
    return 0


def coded_route_metrics(ids, route, *, forecast_metrics=False):
    metadata = bytes_used(route)
    id_bytes = external_expert_id_bytes(ids, route)
    markers = None
    if isinstance(route, BucketListRoute) and route.code_mode in ("escape", "modulo"):
        expert_bits = (route.offsets.numel() - 1).bit_length()
        code = route.codes.to(torch.int32)
        if route.code_mode == "escape":
            misses = (code >> expert_bits) == (1 << (8 - expert_bits)) - 1
        else:
            tokens = torch.arange(ids.shape[0], device=ids.device)[:, None]
            base = route.bases.to(torch.int32)[ids.long(), tokens // route.tile_tokens]
            guessed = route.positions[(base + (code >> expert_bits)).long()]
            misses = guessed != tokens % route.tile_tokens
        markers = float(misses.float().mean())
    metrics = dict(resident_index_bytes=metadata + id_bytes,
                   compact_expert_id_bytes=id_bytes, overflow_fraction=markers)
    if forecast_metrics:
        fraction = None
        if isinstance(route, QuotientRoute) and route.slot_certificate:
            pos = torch.arange(ids.numel(), device=ids.device) * route.bits + route.bits - 1
            packed = route.words.to(torch.int64)[pos // 32]
            fraction = float((((packed >> (pos % 32)) & 1) == 0).float().mean())
        elif isinstance(route, QuotientRoute) and route.forecast_row_bits:
            group = torch.arange(ids.shape[0], device=ids.device)[:, None] // route.group_tokens
            entry = route.directory.to(torch.int64)[ids.long(), group]
            fraction = float(((entry & 0x80000000) == 0).float().mean())
        metrics["certified_fraction"] = fraction
    return metrics


def measure(ids, experts, samples, seed, payload_tiles, bucket_lists=(), *, batched_timing=False,
            materialized_bitmap=False, rank_codes=(), ticket_tiles=(), ticket_scan_blocks=(), ticket_compact_scans=(), bitmap_scan_block=0, ticket_narrow_scans=(), ticket_cutoff_scans=(), inverse_only=False, packed_inverse=False, ticket_byte_ends=False, windowed_inverse=(),
            quotient_bits=(), quotient_directory=(0,), quotient_leaf=(0,), quotient_forecast=(), quotient_slot=(), quotient_relative=(), rounded_cutoffs=False, ef_cutoffs=False, bitmap_cutoffs=(), vllm_scatter=False):
    calls = {"mixed_arrays": lambda: prepare_route(ids, experts, index_layout="mixed", kernel_sort=True)}
    native_name = "vllm_warm_scatter"
    if vllm_scatter:
        from vllm import __version__ as vllm_version
        from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import MoEPermuteScratch, moe_prepare_scatter

        native_ids = ids.to(torch.int32)
        scratch = MoEPermuteScratch(experts, experts, ids.device)
        scratch.reserve(ids.numel())
        scratch_bytes = sum(t.untyped_storage().nbytes() for t in vars(scratch).values() if isinstance(t, torch.Tensor))

        def native_route():
            ends, inverse = moe_prepare_scatter(native_ids, None, scratch)
            return Route(None, ends[1:], inverse.flatten())

        calls[native_name] = native_route
    if inverse_only:
        calls["inverse_sort"] = lambda: prepare_route(
            ids, experts, index_layout="mixed", kernel_sort=True, inverse_only=True,
        )
    word_count = triton.cdiv(ids.shape[0], 32)
    entries = word_count * experts
    bitmap_supported = word_count <= 512 and entries <= (131072 if bitmap_scan_block else 16384)
    if bitmap_supported:
        if packed_inverse:
            calls["packed_inverse"] = lambda: prepare_packed_inverse(ids, experts, scan_block=bitmap_scan_block)
        for scan in (0, bitmap_scan_block) if bitmap_scan_block and (entries <= 16384 or bitmap_scan_block != 512) else (0,):
            suffix = f"_scan_{scan}" if scan else ""
            if materialized_bitmap:
                calls["mixed_from_bitmap" + suffix] = (
                    lambda scan=scan: prepare_bitmap(ids, experts, materialize=True, scan_block=scan)
                )
            if inverse_only:
                calls["inverse_bitmap" + suffix] = (
                    lambda scan=scan: prepare_bitmap(ids, experts, materialize=True, scan_block=scan, inverse_only=True)
                )
            for sample in (1, *samples):
                name = ("bitmap" if sample == 1 else f"bitmap_sample_{sample}") + suffix
                calls[name] = (
                    lambda sample=sample, scan=scan: prepare_bitmap(
                        ids, experts, implicit_gather=True, sample_words=sample, scan_block=scan,
                    )
                )
        for tile in payload_tiles:
            calls[f"rank_payload_{tile}"] = lambda tile=tile: prepare_rank_payload(ids, experts, tile_tokens=tile)
    if experts <= 128 and ids.shape[0] <= 8192:
        for tile, rows in bucket_lists:
            for code in ("", *rank_codes):
                name = f"bucket_list_{tile}_{rows}" + (f"_{code}" if code else "")
                calls[name] = (
                    lambda tile=tile, rows=rows, code=code: prepare_bucket_list(
                        ids, experts, tile_tokens=tile, sample_rows=rows, code_mode=code,
                    )
                )
    for tile in ticket_tiles:
        interval_count = triton.cdiv(ids.shape[0], tile) * experts
        if tile * ids.shape[1] <= 256 and interval_count <= 131072:
            modes = ()
            if interval_count <= 16384:
                modes = ("bitmap", "packed", "direct") if experts <= 128 else ("direct",)
            for mode in modes:
                name = f"ticket_{tile}" + (f"_{mode}" if mode != "bitmap" else "")
                calls[name] = lambda tile=tile, mode=mode: prepare_tickets(
                    ids, experts, tile_tokens=tile, packed=mode == "packed", direct=mode == "direct",
                )
            if ticket_byte_ends and experts <= 16 and interval_count <= 16384:
                calls[f"ticket_{tile}_ends"] = lambda tile=tile: prepare_tickets(
                    ids, experts, tile_tokens=tile, direct=True, byte_ends=True,
                )
            for scan_block in ticket_scan_blocks:
                calls[f"ticket_{tile}_scan_{scan_block}"] = (
                    lambda tile=tile, scan_block=scan_block: prepare_tickets(
                        ids, experts, tile_tokens=tile, direct=True, scan_block=scan_block,
                    )
                )
            for scan_block in ticket_compact_scans:
                calls[f"ticket_{tile}_compact_{scan_block}"] = (
                    lambda tile=tile, scan_block=scan_block: prepare_tickets(
                        ids, experts, tile_tokens=tile, direct=True, scan_block=scan_block, compact_scan=True,
                    )
                )
            if 65536 < ids.numel() <= 262144:
                for scan_block in ticket_narrow_scans:
                    calls[f"ticket_{tile}_narrow_{scan_block}"] = (
                        lambda tile=tile, scan_block=scan_block: prepare_tickets(
                            ids, experts, tile_tokens=tile, direct=True, scan_block=scan_block,
                            compact_scan=True, narrow_deltas=True,
                        )
                    )
                for scan_block in ticket_cutoff_scans:
                    calls[f"ticket_{tile}_cutoff_{scan_block}"] = (
                        lambda tile=tile, scan_block=scan_block: prepare_tickets(
                            ids, experts, tile_tokens=tile, direct=True, scan_block=scan_block,
                            compact_scan=True, narrow_deltas=True, ticket_cutoff=True,
                        )
                    )
    if windowed_inverse:
        top_k = ids.shape[1]
        tile_tokens = 1 << ((256 // top_k).bit_length() - 1)
        bits = max(1, (ids.numel() - 1).bit_length())
        if tile_tokens * top_k * bits % 32 == 0:
            for window in windowed_inverse:
                calls[f"windowed_inverse_{window}"] = (
                    lambda window=window: prepare_windowed_inverse(ids, experts, tiles_per_window=window)
                )
    calls.update(quotient_preparations(ids, experts, quotient_bits, quotient_directory, quotient_leaf, quotient_forecast, quotient_slot, quotient_relative, rounded_cutoffs, ef_cutoffs, bitmap_cutoffs))
    coded_bench = bool(rank_codes or ticket_tiles or inverse_only or packed_inverse or windowed_inverse or quotient_bits or vllm_scatter)
    captured = {name: capture(call) for name, call in calls.items()}
    if batched_timing:
        for graph, _ in captured.values():
            graph.replay()
        prepare_us = time_batched(calls, seed)
    else:
        prepare_us = time_calls({name: graph for name, (graph, _) in captured.items()}, seed)
    reference = captured["mixed_arrays"][1]
    select_graphs, rank_graphs, select_calls, rank_calls = {}, {}, {}, {}
    rows = {}
    lookup_dtype = torch.uint8 if experts <= 256 else torch.uint16
    lookup_ids = ids.to(lookup_dtype) if coded_bench else ids
    for name, (_, route) in captured.items():
        torch.testing.assert_close(route.offsets.to(reference.offsets.dtype), reference.offsets, rtol=0, atol=0)
        select, rank = maps(lookup_ids, route)
        select_calls[name], rank_calls[name] = select, rank
        select_graphs[name], selected = capture(select)
        select_graphs[name].replay()
        torch.testing.assert_close(selected, reference.tokens.to(torch.int32), rtol=0, atol=0)
        rank_graphs[name], ranked = capture(rank)
        rank_graphs[name].replay()
        torch.testing.assert_close(ranked, reference.inverse.flatten().to(torch.int32), rtol=0, atol=0)
        rows[name] = dict(method=name, metadata_bytes=bytes_used(route), prepare_us=prepare_us[name],
                          prepare_peak_bytes=peak_bytes(calls[name]), maps_equal=True)
        if coded_bench:
            rows[name].update(coded_route_metrics(lookup_ids, route, forecast_metrics=bool(quotient_forecast or quotient_slot or quotient_relative)))
        if vllm_scatter:
            row = rows[name]
            warm_reserved = scratch_bytes if name == native_name else 0
            row.update(prepare_preallocated_bytes=warm_reserved,
                       prepare_peak_including_preallocated_bytes=row["prepare_peak_bytes"] + warm_reserved,
                       vllm_version=vllm_version)
            if name == native_name:
                # The comparison slices the leading offset for the common API,
                # but the native route keeps the whole tensor.
                leading_offset_bytes = route.offsets.element_size()
                row["metadata_bytes"] += leading_offset_bytes
                row["resident_index_bytes"] += leading_offset_bytes
    select_us = (time_batched(select_calls, seed + 1) if batched_timing
                 else time_calls(select_graphs, seed + 1))
    rank_us = (time_batched(rank_calls, seed + 2) if batched_timing else time_calls(rank_graphs, seed + 2))
    for name, row in rows.items():
        yield {**row, "select_us": select_us[name], "rank_us": rank_us[name]}


def synthetic_ids(tokens, experts, top_k, pattern, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, experts, device="cuda", generator=rng)
    if pattern == "clustered":
        token_blocks = torch.arange(tokens, device="cuda") // 128
        favored = token_blocks[:, None] * max(1, experts // 8) % experts
        distance = (torch.arange(experts, device="cuda")[None, :] - favored) % experts
        scores += (distance < min(experts, max(2 * top_k, experts // 4))).to(scores.dtype)
    return scores.topk(top_k).indices


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(33, 128, 513, 2048, 8192))
    parser.add_argument("--experts", type=int, nargs="+", default=(32, 64, 128))
    parser.add_argument("--top-k", type=int, nargs="+", default=(2, 4, 8))
    parser.add_argument("--patterns", nargs="+", choices=("uniform", "clustered"), default=("uniform", "clustered"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(47, 53))
    parser.add_argument("--sample-words", type=int, nargs="+", choices=(2, 4, 8), default=(2, 4, 8))
    parser.add_argument("--rank-payload", type=int, nargs="+", choices=(32, 64, 128, 256), default=())
    parser.add_argument("--bucket-list", type=bucket_list_config, nargs="+", default=())
    parser.add_argument("--batched-timing", action="store_true")
    parser.add_argument("--materialized-bitmap", action="store_true")
    parser.add_argument("--rank-codes", choices=("escape", "modulo", "exact"), nargs="+", default=())
    parser.add_argument("--ticket-tiles", choices=(8, 16, 32, 64, 128, 256), type=int, nargs="+", default=())
    parser.add_argument("--ticket-scan-blocks", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--ticket-compact-scans", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--bitmap-scan-block", type=int, choices=(128, 256, 512), default=0)
    parser.add_argument("--ticket-narrow-scans", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--ticket-cutoff-scans", type=int, choices=(128, 256, 512), nargs="+", default=())
    parser.add_argument("--inverse-only", action="store_true")
    parser.add_argument("--packed-inverse", action="store_true")
    parser.add_argument("--ticket-byte-ends", action="store_true")
    parser.add_argument("--windowed-inverse", type=int, choices=(2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-bits", type=int, choices=range(1, 9), nargs="+", default=())
    parser.add_argument("--quotient-directory", type=int, choices=(0, 1, 2, 4), nargs="+", default=(0,))
    parser.add_argument("--quotient-leaf", type=int, choices=(0, 2, 4, 8, 16), nargs="+", default=(0,))
    parser.add_argument("--quotient-forecast", type=int, choices=(1, 2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-slot", type=int, choices=(1, 2, 4, 8), nargs="+", default=())
    parser.add_argument("--quotient-relative", type=int, choices=(2, 4, 8, 16), nargs="+", default=())
    parser.add_argument("--vllm-scatter", action="store_true")
    parser.add_argument("--rounded-cutoffs", action="store_true")
    parser.add_argument("--ef-cutoffs", nargs="?", type=int, choices=(8, 16, 32), const=32, default=False)
    parser.add_argument("--bitmap-cutoffs", type=int, choices=(1, 2, 4, 7, 8, 9), nargs="+", default=())
    args = parser.parse_args()
    with args.output.open("w", newline="") as file:
        writer = None
        for tokens in args.tokens:
            for experts in args.experts:
                bitmap_limit = 131072 if args.bitmap_scan_block else 16384
                ticket_limit = 131072 if args.ticket_scan_blocks or args.ticket_compact_scans or args.ticket_narrow_scans or args.ticket_cutoff_scans else 16384
                bitmap_supported = triton.cdiv(tokens, 32) * experts <= bitmap_limit
                for top_k in args.top_k:
                    ticket_supported = any(
                        top_k * tile <= 256 and triton.cdiv(tokens, tile) * experts <= ticket_limit
                        for tile in args.ticket_tiles
                    )
                    if not (bitmap_supported or ticket_supported):
                        continue
                    for pattern in args.patterns:
                        for seed in args.seeds:
                            ids = synthetic_ids(tokens, experts, top_k, pattern, seed)
                            for row in measure(ids, experts, args.sample_words, seed, args.rank_payload,
                                               args.bucket_list, batched_timing=args.batched_timing,
                                               materialized_bitmap=args.materialized_bitmap, rank_codes=args.rank_codes,
                                               ticket_tiles=args.ticket_tiles, ticket_scan_blocks=args.ticket_scan_blocks,
                                               ticket_compact_scans=args.ticket_compact_scans,
                                               bitmap_scan_block=args.bitmap_scan_block,
                                               ticket_narrow_scans=args.ticket_narrow_scans,
                                               ticket_cutoff_scans=args.ticket_cutoff_scans, inverse_only=args.inverse_only, packed_inverse=args.packed_inverse,
                                               ticket_byte_ends=args.ticket_byte_ends,
                                               windowed_inverse=args.windowed_inverse, quotient_bits=args.quotient_bits,
                                               quotient_directory=args.quotient_directory, quotient_leaf=args.quotient_leaf,
                                               quotient_forecast=args.quotient_forecast, quotient_slot=args.quotient_slot,
                                               quotient_relative=args.quotient_relative, rounded_cutoffs=args.rounded_cutoffs, ef_cutoffs=args.ef_cutoffs, bitmap_cutoffs=args.bitmap_cutoffs,
                                               vllm_scatter=args.vllm_scatter):
                                row = dict(tokens=tokens, experts=experts, top_k=top_k, pattern=pattern,
                                           seed=seed, **row)
                                if writer is None:
                                    writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                                    writer.writeheader()
                                writer.writerow(row)
                            file.flush()


if __name__ == "__main__":
    main()
