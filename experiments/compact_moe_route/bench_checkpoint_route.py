"""Check checkpoint-only routing, with optional quiet-GPU timing."""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import triton

from experiments.compact_moe_route.alphabet_tree_builder import prepare_alphabet_tree
from experiments.compact_moe_route.bench import bytes_used, capture
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_checkpoint_anchors import (
    anchor_prediction, anchor_storage_plan, encode_anchors, encode_grouped_anchors,
)
from experiments.compact_moe_route.bench_routing_storage import checkpoint_layouts, maps, time_batched
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.bitmap_route import combine_bitmap, prepare_bitmap
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases
from experiments.compact_moe_route.checkpoint_route import CheckpointRoute, combine_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
from moe_forward import combine, prepare_route


def stable_maps(ids, experts):
    order = torch.argsort(ids.flatten(), stable=True)
    return (
        ids.flatten().long().bincount(minlength=experts).cumsum(0).int(),
        (order // ids.shape[1]).int(),
        torch.argsort(order).int(),
    )


def checkpoint_segment_counts(ids, experts):
    windows = triton.cdiv(len(ids), 512)
    section = np.arange(len(ids))[:, None] // 64
    counts = np.bincount((section * experts + ids).ravel(), minlength=windows * 8 * experts)
    return counts.astype(np.uint64).reshape(windows, 8, experts)


def packed_checkpoint_words(ids, experts):
    """Build reference 64-bit words from independent segment counts."""
    counts = checkpoint_segment_counts(ids, experts)
    total = counts.sum(axis=1, dtype=np.uint64)
    words = np.cumsum(total, axis=0) - total
    for i in range(5):
        words |= counts[:, i] << (16 + 7 * i)
    words |= (counts[:, 5] + 65 * counts[:, 6]) << 51
    return words


def odd_tile_presence(ids, wide):
    starts = np.arange(64, 512, 128)[:, None] + np.arange(0, 64, 8)
    tiles = starts.ravel()[:, None] + np.arange(8)
    present = np.zeros((32, len(wide)), dtype=np.int64)
    rows, columns = np.where(tiles < len(ids))
    if rows.size:
        present[rows[:, None], ids[tiles[rows, columns]]] = 1
    present[:, ~wide] = 0
    return present


def greedy_tile_experts(present, wide, queries, limit):
    remaining = present.sum(axis=1)
    eligible = wide & (queries > 0)
    for _ in range(limit):
        weights = 65536 // np.maximum(remaining, 1) ** 2
        priority = 512 * (weights @ present) + queries
        expert = int(np.argmax(np.where(eligible, priority, -1)))
        eligible[expert] = False
        remaining -= present[:, expert]
        yield expert, np.count_nonzero(remaining)


def select_tile_patches(ids, wide, queries, baseline):
    """Optimize the number of odd eight-token tiles completely covered by patches."""
    present = odd_tile_presence(ids, wide)
    remaining = present.sum(axis=1)
    baseline_recounts = (remaining > present[:, baseline].sum(axis=1)).sum()
    if not baseline_recounts or not np.any((remaining > 0) & (remaining <= len(baseline))):
        return baseline

    chosen, recounts = zip(*greedy_tile_experts(present, wide, queries, len(baseline)))
    return np.asarray(chosen) if recounts[-1] < baseline_recounts else baseline


def shared_patch_offsets(requested, capacity):
    quota = max(q for q in range(32) if np.minimum(requested, q).sum() <= capacity)
    assigned = np.minimum(requested, quota)
    remaining = capacity - assigned.sum()
    pending = np.flatnonzero(requested > quota)
    assigned[pending[:remaining]] += 1
    return np.r_[0, np.cumsum(assigned)]


def traffic_patch_curves(ids, wide, selected, valid):
    """Count complete odd tiles at every traffic-ranked prefix."""
    ranks = np.where(wide, 32, 0)
    block, slot = np.nonzero(valid)
    ranks[block, selected[block, slot]] = slot + 1
    starts = (np.arange(64, 512, 128)[:, None] + np.arange(0, 64, 8)).ravel()
    curves = np.empty((len(wide), 32), dtype=np.int32)
    for i in range(len(wide)):
        entries = ids[i * 512:(i + 1) * 512]
        tokens = starts[starts < len(entries), None] + np.arange(8)
        needed = ranks[i, entries[np.minimum(tokens, len(entries) - 1)]].max(axis=(1, 2))
        curves[i] = (needed[:, None] <= np.arange(32)).sum(axis=0)
    return curves


def priced_patch_grants(requested, capacity, curves):
    slots = np.arange(32)
    legal = slots <= requested[:, None]
    low, high = 0, 8193
    while low < high:
        price = (low + high) // 2
        grant = np.argmax(np.where(legal, 256 * curves - price * slots, -65536), axis=1)
        if grant.sum() <= capacity:
            high = price
        else:
            low = price + 1
    grant = np.argmax(np.where(legal, 256 * curves - low * slots, -65536), axis=1)
    for _ in range(8):
        remaining = capacity - grant.sum()
        if remaining == 0:
            break
        cost = slots - grant[:, None]
        gain = curves - np.take_along_axis(curves, grant[:, None], axis=1)
        score = np.where(legal & (cost > 0) & (cost <= remaining), 1024 * gain // np.maximum(cost, 1), -1)
        winner = np.unravel_index(score.argmax(), score.shape)
        if score[winner] <= 0:
            break
        grant[winner[0]] = winner[1]
    grant += np.diff(shared_patch_offsets(requested - grant, capacity - grant.sum()))
    return grant


def dual_patch_curves(ids, wide, queries, requested, traffic):
    result = traffic.copy()
    for block, limit in enumerate(requested):
        entries = ids[block * 512:(block + 1) * 512]
        present = odd_tile_presence(entries, wide[block])
        tiles = np.count_nonzero((np.arange(0, len(entries), 8) // 64) % 2)
        for slot, (_, recounts) in enumerate(greedy_tile_experts(present, wide[block], queries[block], int(limit)), 1):
            result[block, slot] = max(result[block, slot], tiles - recounts)
    return result


def exchange_patch_grants(curves, requested, grants):
    grants = grants.copy()
    blocks = np.arange(len(grants))
    for _ in range(4):
        complete = curves[blocks, grants]
        best_gain, best_move = 0, None
        for slots in range(1, 32):
            more, less = grants + slots, grants - slots
            increase = np.where(more <= requested, curves[blocks, np.minimum(more, 31)] - complete, -128)
            decrease = np.where(less >= 0, curves[blocks, np.maximum(less, 0)] - complete, -128)
            receiver = increase.argmax()
            donor = np.where(blocks != receiver, decrease, -128).argmax()
            other = np.where(blocks != receiver, increase, -128).argmax()
            any_donor = decrease.argmax()
            for take, give in ((receiver, donor), (other, any_donor)):
                gain = increase[take] + decrease[give]
                if take != give and gain > best_gain:
                    best_gain, best_move = gain, (take, give, slots)
        if best_move is None:
            break
        take, give, slots = best_move
        grants[take] += slots
        grants[give] -= slots
    return grants


def coverage_patch_offsets(requested, capacity, curves, dual=None):
    baseline = shared_patch_offsets(requested, capacity)
    if requested.sum() <= capacity:
        return baseline
    blocks = np.arange(len(requested))
    assigned = np.diff(baseline)
    priced = priced_patch_grants(requested, capacity, curves)
    if curves[blocks, priced].sum() > curves[blocks, assigned].sum():
        assigned = priced
    if dual is not None and len(blocks) > 1:
        priced = priced_patch_grants(requested, capacity, dual)
        if dual[blocks, priced].sum() > dual[blocks, assigned].sum():
            assigned = priced
        assigned = exchange_patch_grants(dual, requested, assigned)
    return np.r_[0, np.cumsum(assigned)]


def check_anchor_payload(ids, route, anchors, totals):
    if route.anchor_directory is None:
        np.testing.assert_array_equal(route.anchors.cpu().numpy(), anchors)
        return {}
    prediction = anchor_prediction(len(ids), totals)
    unit_bytes = route.anchor_unit_bytes
    tags, _, lengths, _, _ = anchor_storage_plan(anchors, prediction, shifted=route.shifted_anchors, unit_bytes=unit_bytes)
    if route.grouped_anchors:
        descriptors, packed = encode_grouped_anchors(anchors, prediction, inline=route.inline_anchor_groups)
        required = len(packed)
    else:
        required = int(lengths.sum())
    capacity = route.anchors.numel()
    directory = route.anchor_directory.cpu().numpy()
    assert directory[-1] == required
    required_bytes = required * unit_bytes
    fallback = required_bytes > route.anchors.nbytes
    groups = route.anchor_sample_groups
    sample_windows = np.arange(0, len(anchors), 4)
    if groups:
        assert groups == min(len(anchors), 1 + 2 * capacity // anchors.shape[1])
        sample_windows = np.arange(groups) * len(anchors) // groups
    if fallback:
        samples = anchors[sample_windows[1:]].astype(np.uint32)
        if groups:
            flat = samples.ravel()
            padded = np.pad(flat, (0, flat.size % 2))
            packed = padded[::2] | (padded[1::2] << 16)
        else:
            padded = np.pad(samples, ((0, len(samples) % 2), (0, 0)))
            packed = (padded[::2] | (padded[1::2] << 16)).ravel()
        np.testing.assert_array_equal(directory[:-1], 0)
    else:
        if not route.grouped_anchors:
            descriptors, packed = encode_anchors(anchors, prediction, shifted=route.shifted_anchors, unit_bytes=unit_bytes)
        np.testing.assert_array_equal(directory[:-1], descriptors)
    actual = route.anchors.view(torch.uint8) if not fallback and unit_bytes < 4 else route.anchors
    np.testing.assert_array_equal(actual[:len(packed)].cpu().numpy(), packed)
    # The fused eight-token combine recounts 128 tokens per omitted prior window.
    tile_windows = np.arange(0, len(ids), 8) // 512
    preceding = sample_windows[np.searchsorted(sample_windows, tile_windows, side="right") - 1]
    extra = 128 * int((tile_windows - preceding).sum()) if fallback else 0
    return dict(anchor_budget_words=capacity, anchor_required_words=triton.cdiv(required_bytes, 4),
                anchor_required_bytes=required_bytes, anchor_unit_bytes=unit_bytes, anchor_fallback=fallback,
                anchor_recount_tokens=extra, anchor_fallback_samples=len(sample_windows) - 1,
                anchor_shifted_experts=int(np.count_nonzero(tags == 7)) if not fallback else 0)


def check_adaptive_words(ids, route, *, tile_aware=False, coverage_aware=False, exchange_aware=False):
    """Check both stored widths and count the tiles that need a wider recount."""
    counts = checkpoint_segment_counts(ids, route.offsets.numel())
    totals = counts.sum(axis=1, dtype=np.uint64)
    anchors = np.cumsum(totals, axis=0) - totals
    fine_counts = counts[:, :7]
    frame = np.minimum(fine_counts.min(axis=1) // 8, 7)
    offsets = fine_counts - 8 * frame[:, None]
    wide = offsets.max(axis=1) > 15
    fine = frame << 28
    for i in range(7):
        fine |= (offsets[:, i] & 15) << (4 * i)
    prefix = counts.cumsum(axis=1)
    promoted = np.zeros_like(wide)
    patch_slots = 0
    reranked = 0
    if route.patches is not None:
        shared = route.patch_offsets is not None
        limit = min(31, route.offsets.numel()) if shared else route.patches.shape[1]
        score = counts[:, 1::2].sum(axis=1).astype(np.int64)
        eligible = wide & (score > 0)
        selected = np.argsort(np.where(eligible, -score, 1), axis=1, kind="stable")[:, :limit]
        valid = np.take_along_axis(eligible, selected, axis=1)
        if shared:
            if coverage_aware:
                curves = traffic_patch_curves(ids, wide, selected, valid)
                requested = valid.sum(axis=1)
                dual = dual_patch_curves(ids, wide, score, requested, curves) if exchange_aware else None
                expected_offsets = coverage_patch_offsets(requested, route.patches.numel(), curves, dual)
            else:
                expected_offsets = shared_patch_offsets(valid.sum(axis=1), route.patches.numel())
            assigned = np.diff(expected_offsets)
            valid &= np.arange(limit)[None, :] < assigned[:, None]
            np.testing.assert_array_equal(route.patch_offsets.cpu().numpy(), expected_offsets)
            if tile_aware:
                for i in np.flatnonzero((assigned > 0) & (wide.sum(axis=1) > assigned)):
                    baseline = selected[i, :assigned[i]]
                    chosen = select_tile_patches(ids[i * 512:(i + 1) * 512], wide[i], score[i], baseline)
                    reranked += not np.array_equal(baseline, chosen)
                    selected[i, :assigned[i]] = chosen
        tags = np.zeros(wide.shape, dtype=np.uint64)
        # Reranking can move an expert ahead of its old position in the unused suffix.
        block, slot = np.nonzero(valid)
        tags[block, selected[block, slot]] = slot + 1
        promoted = tags != 0
        coarse = (1 << 31) | (tags << 26) | prefix[:, 1] | (prefix[:, 3] << 8) | (prefix[:, 5] << 17)
        even_counts = counts[:, ::2]
        source = np.bitwise_or.reduce(even_counts << (7 * np.arange(4, dtype=np.uint64)[None, :, None]), axis=1)
        expected_patches = np.where(valid, np.take_along_axis(source, selected, axis=1), 0)
        if shared:
            np.testing.assert_array_equal(route.patches[:expected_offsets[-1]].cpu().numpy(), expected_patches[valid])
        else:
            np.testing.assert_array_equal(route.patches.cpu().numpy(), expected_patches)
        patch_slots = route.patches.numel()
    else:
        coarse = (1 << 31) | prefix[:, 1] | (prefix[:, 3] << 9) | (prefix[:, 5] << 18)
    expected = np.where(wide, coarse, fine).astype(np.uint32)
    anchor_stats = check_anchor_payload(ids, route, anchors.astype(np.int64), totals.sum(axis=0).astype(np.int64))
    np.testing.assert_array_equal(route.checkpoints.cpu().numpy(), expected)

    starts = np.arange(0, len(ids), 8)
    odd_starts = starts[(starts // 64) % 2 != 0]
    tile_tokens = np.minimum(odd_starts[:, None] + np.arange(8), len(ids) - 1)
    coarse_only = wide & ~promoted
    extra = np.any(coarse_only[(odd_starts // 512)[:, None, None], ids[tile_tokens]], axis=(1, 2)).sum()
    recount = (starts % 64).sum() + 64 * extra
    return dict(coarse_entries=int(wide.sum()), entries=wide.size, extra_recount_tiles=int(extra),
                combine_tiles=len(starts), recount_tokens=int(recount),
                promoted_entries=int(promoted.sum()), patch_slots=patch_slots, reranked_blocks=reranked, **anchor_stats)


def check_route(ids, route, expected, *, tile_aware=False, coverage_aware=False, exchange_aware=False):
    select, rank = maps(ids, route)
    torch.testing.assert_close(route.offsets, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(select(), expected[1], rtol=0, atol=0)
    torch.testing.assert_close(rank(), expected[2], rtol=0, atol=0)
    stats = {}
    if isinstance(route, CheckpointRoute):
        windows = triton.cdiv(ids.shape[0], route.window_tokens)
        anchor_bytes = 0
        if route.anchors is not None:
            body = 4 * windows
            anchor_bytes = route.anchors.nbytes
            if route.anchor_directory is not None:
                anchor_bytes += route.anchor_directory.nbytes
            stats = check_adaptive_words(ids.cpu().numpy(), route, tile_aware=tile_aware, coverage_aware=coverage_aware,
                                         exchange_aware=exchange_aware)
        else:
            body = 8 * windows if route.packed else 2 * (windows - 1)
        patch_bytes = 4 * route.patches.numel() if route.patches is not None else 0
        range_bytes = 2 * (windows + 1) if route.patch_offsets is not None else 0
        assert bytes_used(route) == (body + 4) * route.offsets.numel() + patch_bytes + range_bytes + anchor_bytes
        if route.packed:
            np.testing.assert_array_equal(route.checkpoints.cpu().numpy(),
                                          packed_checkpoint_words(ids.cpu().numpy(), route.offsets.numel()))
    return select, rank, stats


def preparations(ids, experts, windows, packed_checkpoints=False, adaptive_checkpoints=False, promotion_divisors=(),
                 shared_patch_divisors=(), tile_patch_divisors=(), coverage_patch_divisors=(), exchange_patch_divisors=(),
                 anchor_budget_eighths=(), balanced_anchor_budget_eighths=(), shifted_anchor_budget_eighths=(),
                 byte_anchor_budget_eighths=(), tail_anchor_budget_eighths=(), grouped_anchor_budget_eighths=(), inline_anchor_groups=False):
    residue_words = triton.cdiv(ids.numel() * 2, 32)
    calls = {
        "mixed_arrays": partial(prepare_route, ids, experts, index_layout="mixed", kernel_sort=True),
        "sampled_bidir": partial(prepare_bitmap, ids, experts, implicit_gather=True, sample_words=8),
        "cutoff_rounded": partial(prepare_windowed_inverse, ids, experts, rank_bits=2, rounded_cutoffs=True),
        "cutoff_ef16": partial(prepare_windowed_inverse, ids, experts, rank_bits=2, ef_cutoffs=16,
                               ef_bidirectional=True, ef_count_samples=True, ef_low_probes=8),
        "borrowed_residue": partial(prepare_alphabet_tree, ids, experts, rank_bits=2, bounded=True, fused=True,
                                    cutoff="smallest", implicit_offsets=True, window=2048,
                                    assignment_budget_words=residue_words),
    }
    layouts = checkpoint_layouts(experts, windows, packed=packed_checkpoints, adaptive=adaptive_checkpoints,
                                 promotion_divisors=promotion_divisors, shared_patch_divisors=shared_patch_divisors,
                                 tile_patch_divisors=tile_patch_divisors, coverage_patch_divisors=coverage_patch_divisors,
                                 exchange_patch_divisors=exchange_patch_divisors, anchor_budget_eighths=anchor_budget_eighths,
                                 balanced_anchor_budget_eighths=balanced_anchor_budget_eighths,
                                 shifted_anchor_budget_eighths=shifted_anchor_budget_eighths,
                                 byte_anchor_budget_eighths=byte_anchor_budget_eighths,
                                 tail_anchor_budget_eighths=tail_anchor_budget_eighths,
                                 grouped_anchor_budget_eighths=grouped_anchor_budget_eighths,
                                 inline_anchor_groups=inline_anchor_groups, tokens=ids.shape[0])
    calls.update({f"checkpoint_{name}": partial(prepare_checkpoints, ids, experts, **opts) for name, opts in layouts})
    return calls


def compare(ids, experts, windows, timing, packed_checkpoints=False, adaptive_checkpoints=False,
            promotion_divisors=(), shared_patch_divisors=(), tile_patch_divisors=(), coverage_patch_divisors=(),
            exchange_patch_divisors=(), anchor_budget_eighths=(), balanced_anchor_budget_eighths=(), shifted_anchor_budget_eighths=(),
            byte_anchor_budget_eighths=(), tail_anchor_budget_eighths=(), grouped_anchor_budget_eighths=(), inline_anchor_groups=False):
    expected = stable_maps(ids, experts)
    calls = preparations(ids, experts, windows, packed_checkpoints, adaptive_checkpoints, promotion_divisors,
                         shared_patch_divisors, tile_patch_divisors, coverage_patch_divisors, exchange_patch_divisors,
                         anchor_budget_eighths, balanced_anchor_budget_eighths, shifted_anchor_budget_eighths,
                         byte_anchor_budget_eighths, tail_anchor_budget_eighths, grouped_anchor_budget_eighths, inline_anchor_groups)
    reranked = tile_patch_divisors or coverage_patch_divisors or exchange_patch_divisors
    patched = promotion_divisors or shared_patch_divisors or reranked
    uses_anchors = any((anchor_budget_eighths, balanced_anchor_budget_eighths,
                        shifted_anchor_budget_eighths, byte_anchor_budget_eighths, tail_anchor_budget_eighths, grouped_anchor_budget_eighths))
    selects, ranks, rows = {}, {}, {}
    for name, prepare in calls.items():
        route = prepare()
        lookup = ids.to(torch.uint8) if name == "sampled_bidir" else ids
        exchange_aware = name.startswith("checkpoint_exchange_")
        coverage_aware = exchange_aware or name.startswith("checkpoint_coverage_")
        selects[name], ranks[name], stats = check_route(
            lookup, route, expected, tile_aware=coverage_aware or name.startswith("checkpoint_tile_"),
            coverage_aware=coverage_aware, exchange_aware=exchange_aware,
        )
        dependency = lookup.nbytes if name in ("sampled_bidir", "borrowed_residue") or isinstance(route, CheckpointRoute) else 0
        rows[name] = dict(metadata_bytes=bytes_used(route), lookup_id_bytes=dependency,
                          prepare_peak_bytes=peak_bytes(prepare), maps_equal=True)
        if adaptive_checkpoints or patched or uses_anchors:
            rows[name].update({key: stats.get(key) for key in
                               ("coarse_entries", "entries", "extra_recount_tiles", "combine_tiles", "recount_tokens")})
        if patched:
            rows[name].update({key: stats.get(key) for key in ("promoted_entries", "patch_slots")})
        if reranked:
            rows[name]["reranked_blocks"] = stats.get("reranked_blocks")
        if uses_anchors:
            rows[name].update({key: stats.get(key) for key in
                               ("anchor_budget_words", "anchor_required_words", "anchor_required_bytes", "anchor_unit_bytes",
                                "anchor_fallback", "anchor_recount_tokens",
                                "anchor_fallback_samples", "anchor_shifted_experts")})
    stages = (time_batched(calls, 41), time_batched(selects, 43), time_batched(ranks, 47)) if timing else None
    for name, row in rows.items():
        prepare_us, select_us, rank_us = (stage[name] for stage in stages) if timing else (None, None, None)
        yield dict(method=name, **row, select_us=select_us, rank_us=rank_us, prepare_us=prepare_us)


def compare_combine(ids, experts, windows, hidden, packed_checkpoints=False, adaptive_checkpoints=False,
                    promotion_divisors=(), shared_patch_divisors=(), tile_patch_divisors=(), coverage_patch_divisors=(),
                    exchange_patch_divisors=(), anchor_budget_eighths=(), balanced_anchor_budget_eighths=(), shifted_anchor_budget_eighths=(),
                    byte_anchor_budget_eighths=(), tail_anchor_budget_eighths=(), grouped_anchor_budget_eighths=(), inline_anchor_groups=False):
    """Measure ordered combine in two independently interleaved passes."""
    device = ids.device
    rng = torch.Generator(device=device).manual_seed(17)
    values = torch.randn((ids.numel(), hidden), device=device, dtype=torch.float16, generator=rng)
    probs = torch.rand(ids.shape, device=device, dtype=torch.float16, generator=rng)
    expected = combine(values, stable_maps(ids, experts)[2], probs, token_tiles=True)
    calls, routes = {}, {}
    for name, prepare in preparations(ids, experts, windows, packed_checkpoints, adaptive_checkpoints,
                                      promotion_divisors, shared_patch_divisors, tile_patch_divisors,
                                      coverage_patch_divisors, exchange_patch_divisors, anchor_budget_eighths,
                                      balanced_anchor_budget_eighths, shifted_anchor_budget_eighths, byte_anchor_budget_eighths,
                                      tail_anchor_budget_eighths, grouped_anchor_budget_eighths, inline_anchor_groups).items():
        route = prepare()
        routes[name] = route
        if isinstance(route, CheckpointRoute):
            def staged(route=route):
                _, rank = maps(ids, route)
                return combine(values, rank(), probs, token_tiles=True)

            fused = name.replace("checkpoint_", "checkpoint_fused_", 1)
            routes[fused] = route
            calls[name] = staged
            calls[fused] = partial(combine_checkpoints, values, ids, probs, route)
        elif name == "mixed_arrays":
            calls[name] = partial(combine, values, route.inverse, probs, token_tiles=True)
        elif name == "sampled_bidir":
            calls[name] = partial(combine_bitmap, values, ids.to(torch.uint8), probs, route)
        else:
            lookup = ids if route.uses_router_ids else None
            calls[name] = partial(combine_bitmap, values, lookup, probs, route, schedule="parallel_ranks")
    peaks = {}
    for name, call in calls.items():
        torch.testing.assert_close(call().view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
        peaks[name] = peak_bytes(call)
    first = time_batched(calls, 41, repeats=8)
    second = time_batched(calls, 83, repeats=8)
    for name in calls:
        yield dict(method=name, hidden=hidden, metadata_bytes=bytes_used(routes[name]),
                   combine_peak_bytes=peaks[name], combine_us_1=first[name], combine_us_2=second[name])


def graph_check(ids, experts, windows, fused_combine=False, packed_checkpoints=False, adaptive_checkpoints=False,
                promotion_divisors=(), shared_patch_divisors=(), tile_patch_divisors=(),
                coverage_patch_divisors=(), constant_variant=False, *, exchange_patch_divisors=(), anchor_budget_eighths=(),
                balanced_anchor_budget_eighths=(), shifted_anchor_budget_eighths=(), byte_anchor_budget_eighths=(), tail_anchor_budget_eighths=(), grouped_anchor_budget_eighths=(), inline_anchor_groups=False):
    """Build and consume each checkpoint layout as the capture input changes."""
    if constant_variant:
        variant = torch.arange(ids.shape[1], dtype=ids.dtype, device=ids.device).expand_as(ids).contiguous()
    else:
        variant = ((ids.flip((0,)) + 1) % experts).contiguous()
    live = ids.clone()
    rng = torch.Generator(device=ids.device).manual_seed(17)
    values = torch.randn((ids.numel(), 64), device=ids.device, dtype=torch.float16, generator=rng)
    probs = torch.full(ids.shape, 1 / ids.shape[1], device=ids.device, dtype=torch.float16)
    reference = []
    for source in (ids, variant):
        ends, selected, ranked = stable_maps(source, experts)
        reference.append((ends, selected, ranked, combine(values, ranked, probs, token_tiles=True)))
    layouts = checkpoint_layouts(experts, windows, packed=packed_checkpoints, adaptive=adaptive_checkpoints,
                                 promotion_divisors=promotion_divisors, shared_patch_divisors=shared_patch_divisors,
                                 tile_patch_divisors=tile_patch_divisors, coverage_patch_divisors=coverage_patch_divisors,
                                 exchange_patch_divisors=exchange_patch_divisors, anchor_budget_eighths=anchor_budget_eighths,
                                 balanced_anchor_budget_eighths=balanced_anchor_budget_eighths,
                                 shifted_anchor_budget_eighths=shifted_anchor_budget_eighths,
                                 byte_anchor_budget_eighths=byte_anchor_budget_eighths,
                                 tail_anchor_budget_eighths=tail_anchor_budget_eighths,
                                 grouped_anchor_budget_eighths=grouped_anchor_budget_eighths,
                                 inline_anchor_groups=inline_anchor_groups, tokens=ids.shape[0])
    uses_shared = shared_patch_divisors or tile_patch_divisors or coverage_patch_divisors or exchange_patch_divisors
    uses_anchors = any((anchor_budget_eighths, balanced_anchor_budget_eighths,
                        shifted_anchor_budget_eighths, byte_anchor_budget_eighths, tail_anchor_budget_eighths, grouped_anchor_budget_eighths))
    for name, opts in layouts:
        def replay():
            route = prepare_checkpoints(live, experts, **opts)
            select, rank = maps(live, route)
            selected = select().clone()
            ranked = rank()
            mixed = (combine_checkpoints(values, live, probs, route) if fused_combine
                     else combine(values, ranked, probs, token_tiles=True))
            patch_used = route.patch_offsets[-1:] if route.patch_offsets is not None else None
            anchor_used = route.anchor_directory[-1:] if route.anchor_directory is not None else None
            return route.offsets, selected, ranked, mixed, patch_used, anchor_used, route.anchor_unit_bytes

        graph, observed = capture(replay)
        for replay_index, i in enumerate((0, 1, 0, 1), start=1):
            live.copy_((ids, variant)[i])
            graph.replay()
            for a, b in zip(observed[:4], reference[i], strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            result = dict(window=opts["window_tokens"], replay=replay_index, variant=i, exact=True)
            if packed_checkpoints:
                result["packed"] = opts.get("packed", False)
            if adaptive_checkpoints:
                result["adaptive"] = opts.get("adaptive", False)
            if promotion_divisors or uses_shared or uses_anchors:
                result["layout"] = name
                result["promotion_limit"] = opts.get("promotion_limit", 0)
            if uses_shared:
                result["shared_patch_capacity"] = opts.get("shared_patch_capacity", 0)
                result["used_patch_slots"] = int(observed[4].item()) if observed[4] is not None else None
            if uses_anchors:
                budget = opts.get("anchor_budget_words")
                unit = observed[6] if budget is not None else None
                required = int(observed[5].item()) * unit if observed[5] is not None else None
                result.update(anchor_budget_words=budget, anchor_required_bytes=required, anchor_unit_bytes=unit,
                              anchor_required_words=triton.cdiv(required, 4) if required is not None else None,
                              anchor_fallback=required > 4 * budget if required is not None else None)
            yield result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--windows", nargs="+", type=int, choices=(32, 64, 128, 256, 512), default=(64, 128, 256, 512))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true")
    mode.add_argument("--graph", action="store_true")
    mode.add_argument("--combine-timing", action="store_true")
    parser.add_argument("--fused-combine", action="store_true", help="Use fused combine in graph validation")
    parser.add_argument("--packed-checkpoints", action="store_true", help="Include packed 64-token checkpoints")
    parser.add_argument("--adaptive-checkpoints", action="store_true", help="Include adaptive 64-/128-token checkpoints")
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
    args = parser.parse_args()
    if args.inline_anchor_groups and not args.grouped_anchor_budget_eighths:
        parser.error("--inline-anchor-groups requires --grouped-anchor-budget-eighths")
    if args.fused_combine and not args.graph:
        parser.error("--fused-combine requires --graph")
    options = dict(packed_checkpoints=args.packed_checkpoints, adaptive_checkpoints=args.adaptive_checkpoints,
                   promotion_divisors=args.promotion_divisors, shared_patch_divisors=args.shared_patch_divisors,
                   tile_patch_divisors=args.tile_patch_divisors, coverage_patch_divisors=args.coverage_patch_divisors,
                   exchange_patch_divisors=args.exchange_patch_divisors, anchor_budget_eighths=args.anchor_budget_eighths,
                   balanced_anchor_budget_eighths=args.balanced_anchor_budget_eighths,
                   shifted_anchor_budget_eighths=args.shifted_anchor_budget_eighths, byte_anchor_budget_eighths=args.byte_anchor_budget_eighths,
                   tail_anchor_budget_eighths=args.tail_anchor_budget_eighths,
                   grouped_anchor_budget_eighths=args.grouped_anchor_budget_eighths,
                   inline_anchor_groups=args.inline_anchor_groups)
    uses_shared = bool(args.shared_patch_divisors or args.tile_patch_divisors
                       or args.coverage_patch_divisors or args.exchange_patch_divisors)
    uses_anchors = any((args.anchor_budget_eighths, args.balanced_anchor_budget_eighths,
                        args.shifted_anchor_budget_eighths, args.byte_anchor_budget_eighths, args.tail_anchor_budget_eighths, args.grouped_anchor_budget_eighths))
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    cases.extend(count_sample_density_cases())
    if args.graph:
        cases.extend((
            ("synthetic", "single_token", 0, 0, np.zeros((1, 1), dtype=np.int32), 1),
            ("synthetic", "short_tail_top9", 0, 0,
             (np.arange(513)[:, None] + np.arange(9)) % 25, 33),
            ("synthetic", "uint16_boundary", 0, 0, np.zeros((65536, 1), dtype=np.int32), 2),
        ))
        if args.adaptive_checkpoints or args.promotion_divisors or uses_shared:
            bursts = (np.arange(1089)[:, None] // 64 % 4) * 8 + np.arange(8)
            cases.append(("synthetic", "alternating_expert_runs", 0, 0, bursts, 48))
        if uses_anchors:
            switch = (np.arange(4096)[:, None] // 2048) * 8 + np.arange(8)
            cases.append(("synthetic", "anchor_capacity_switch", 0, 0, switch, 16))
        if args.balanced_anchor_budget_eighths or args.shifted_anchor_budget_eighths or args.byte_anchor_budget_eighths or args.tail_anchor_budget_eighths or args.grouped_anchor_budget_eighths:
            switch = (np.arange(3583)[:, None] // 1792) * 8 + np.arange(8)
            cases.append(("synthetic", "anchor_odd_tail_switch", 0, 0, switch, 17))
        if args.shifted_anchor_budget_eighths or args.byte_anchor_budget_eighths or args.tail_anchor_budget_eighths or args.grouped_anchor_budget_eighths:
            error = np.r_[0, -160 + 37 * (np.arange(1, 24) % 2), 0]
            counts = 256 + np.diff(error)
            shifted = (np.arange(512)[None, :] >= counts[:, None]).reshape(-1, 1)
            cases.append(("synthetic", "shifted_anchor_switch", 0, 0, shifted, 2))
        if args.byte_anchor_budget_eighths or args.tail_anchor_budget_eighths or args.grouped_anchor_budget_eighths:
            counts = ((144, 144, 112, 112), (128, 128, 128, 128), (128, 128, 128, 128), (112, 112, 144, 144))
            groups = np.concatenate([np.repeat(np.arange(4), row) for row in counts])
            cases.append(("synthetic", "byte_anchor_switch", 0, 0, 2 * groups[:, None] + np.arange(2), 8))
        if args.grouped_anchor_budget_eighths:
            errors = np.zeros((25, 3), dtype=np.int64)
            errors[1:-1] = -96 + (np.arange(23)[:, None] % 2) * np.array((0, 7, 37))
            counts = 256 + np.diff(errors, axis=0)
            second = np.arange(512)[None, :, None] >= counts[:, None, :]
            shifted = 2 * np.arange(3) + second.reshape(-1, 3)
            cases.append(("synthetic", "grouped_shifted_ranges", 0, 0, shifted, 7))

            errors[1:-1] = -40 + (np.arange(23)[:, None] % 2) * 7
            counts = np.diff(errors, axis=0) + np.array((100, 72, 69))
            counts = np.column_stack((counts, 512 - counts.sum(axis=1)))
            odd_nibbles = np.concatenate([np.repeat(np.arange(4), row) for row in counts])[:, None]
            cases.append(("synthetic", "grouped_odd_nibble", 0, 0, odd_nibbles, 5))
    writer = None
    for model, sample, offset, layer, array, experts in cases:
        ids = torch.as_tensor(array.copy(), device="cuda", dtype=torch.int32)
        if args.graph:
            constant = ((uses_shared and sample == "alternating_expert_runs")
                        or sample in ("anchor_capacity_switch", "anchor_odd_tail_switch", "shifted_anchor_switch", "byte_anchor_switch"))
            results = graph_check(ids, experts, args.windows, args.fused_combine,
                                  constant_variant=constant, **options)
        elif args.combine_timing:
            results = compare_combine(ids, experts, args.windows, 2048 if model == "qwen" else 1024, **options)
        else:
            results = compare(ids, experts, args.windows, args.timing, **options)
        for result in results:
            row = dict(model=model, sample=sample, offset=offset, layer=layer, tokens=len(ids), experts=experts, **result)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
