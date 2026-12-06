"""Measure the tile-count headroom of expert-affinity token grouping before runtime integration."""

import argparse
from itertools import accumulate
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.compact_moe_route.bench_checkpoint import capture_checkpoint
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.workspace_output import plan_workspace, round_allocation


def counts_by_group(route, order, sizes, experts):
    starts = tuple(accumulate((0, *sizes)))
    return np.stack([np.bincount(route[group].ravel(), minlength=experts)
                     for group in (order[first:last] for first, last in zip(starts, starts[1:]))])


def signature_order(route, experts, frequency_order=False):
    if frequency_order:
        histogram = np.bincount(route.ravel(), minlength=experts)
        sorted_experts = np.argsort(histogram, kind="stable")
        expert_order = np.argsort(sorted_experts, kind="stable")
    else:
        expert_order = np.arange(experts)
    masks = np.bitwise_or.reduce(np.left_shift(np.uint64(1), expert_order[route].astype(np.uint64)), axis=1)
    return np.argsort(masks, kind="stable")


def greedy_affinity(route, sizes, experts, tile):
    # Pick the next row that opens the fewest new expert tiles. Increment score
    # for an expert exactly when its running count crosses a tile boundary.
    tokens = len(route)
    available = np.ones(tokens, dtype=np.bool_)
    incidence = np.zeros((experts, tokens), dtype=np.bool_)
    incidence[route.reshape(-1), np.repeat(np.arange(tokens), route.shape[1])] = True
    permutation = np.empty(tokens, dtype=np.int32)
    pos = 0
    for size in sizes:
        histogram = np.zeros(experts, dtype=np.int32)
        incremental = np.full(tokens, route.shape[1], dtype=np.int16)
        new_experts = incremental.copy()
        for _ in range(size):
            score = incremental * (route.shape[1] + 1) + new_experts
            choice = int(np.argmin(np.where(available, score, 32767)))
            selected_experts = route[choice]
            permutation[pos] = choice
            available[choice] = False
            pos += 1
            for expert in selected_experts:
                count = histogram[expert]
                if count == 0:
                    new_experts[incidence[expert]] -= 1
                histogram[expert] = count + 1
                if count % tile == 0:
                    incremental[incidence[expert]] -= 1
                if (count + 1) % tile == 0:
                    incremental[incidence[expert]] += 1
    assert not available.any()
    return permutation



def pair_affinity(route, sizes, experts, tile, mirror):
    """Choose a subset of disjoint, shape-known swaps while tracking tile counts."""
    tokens = len(route)
    order = np.arange(tokens)
    rows = np.arange(tokens // 2)
    peers = tokens - 1 - rows if mirror else rows + (tokens + 1) // 2
    groups = np.repeat(np.arange(len(sizes)), sizes)
    hist = counts_by_group(route, order, sizes, experts)
    # One byte per expert and token for this CPU oracle, with no dense activation data.
    incidence = np.zeros((tokens, experts), dtype=np.int8)
    incidence[np.repeat(np.arange(tokens), route.shape[1]), route.reshape(-1)] = 1
    swaps = 0
    for left, right in zip(rows, peers, strict=True):
        a, b = groups[left], groups[right]
        if a == b:
            continue
        left_hist, right_hist = hist[a], hist[b]
        change = incidence[right] - incidence[left]
        old_tiles = np.sum((left_hist + tile - 1) // tile + (right_hist + tile - 1) // tile)
        new_left, new_right = left_hist + change, right_hist - change
        new_tiles = np.sum((new_left + tile - 1) // tile + (new_right + tile - 1) // tile)
        if new_tiles < old_tiles:
            hist[a], hist[b] = new_left, new_right
            order[left], order[right] = right, left
            swaps += 1
    assert np.array_equal(order[order], np.arange(tokens))
    assert np.array_equal(hist, counts_by_group(route, order, sizes, experts))
    return order, swaps




def independent_pairs(route, sizes, experts, tile):
    """Propose pairs in parallel and accept the mask only after recounting all tiles."""
    tokens = len(route)
    order = np.arange(tokens)
    left = np.arange(tokens // 2)
    right = left + (tokens + 1) // 2
    groups = np.repeat(np.arange(len(sizes)), sizes)
    hist = counts_by_group(route, order, sizes, experts)
    incidence = np.zeros((tokens, experts), dtype=np.int8)
    incidence[np.repeat(np.arange(tokens), route.shape[1]), route.reshape(-1)] = 1
    delta = incidence[right] - incidence[left]
    before_left, before_right = hist[groups[left]], hist[groups[right]]
    baseline = ((before_left + tile - 1) // tile + (before_right + tile - 1) // tile).sum(1)
    optimistic = ((before_left + delta + tile - 1) // tile
                  + (before_right - delta + tile - 1) // tile).sum(1)
    use = (groups[left] != groups[right]) & (optimistic < baseline)
    order[left[use]], order[right[use]] = right[use], left[use]
    exact_counts = counts_by_group(route, order, sizes, experts)
    if (((exact_counts + tile - 1) // tile).sum() < ((hist + tile - 1) // tile).sum()):
        return order
    return np.arange(tokens)



def involutions(destinations):
    tokens = len(destinations)
    seen = np.zeros(tokens, dtype=np.bool_)
    first = np.empty(tokens, dtype=np.int32)
    second = np.empty_like(first)
    max_cycle = 0
    for begin in range(tokens):
        if seen[begin]:
            continue
        cycle = []
        node = begin
        while not seen[node]:
            seen[node] = True
            cycle.append(node)
            node = destinations[node]
        assert node == begin
        size = len(cycle)
        max_cycle = max(max_cycle, size)
        for position, row in enumerate(cycle):
            first[row] = cycle[-position % size]
            second[row] = cycle[(1 - position) % size]
    identity = np.arange(tokens)
    assert np.array_equal(first[first], identity) and np.array_equal(second[second], identity)
    assert np.array_equal(second[first], destinations)
    return first, second, max_cycle


def candidate_rows(route, sizes, experts, hidden, intermediate, tile, seed, *, bit_only=False, foreign=None, work_per_chunk=None):
    identity = np.arange(len(route))
    methods = {
        "contiguous": lambda: identity,
        "mask": lambda: signature_order(route, experts),
        "frequency_mask": lambda: signature_order(route, experts, True),
        "greedy_affinity": lambda: greedy_affinity(route, sizes, experts, tile),
    }
    if bit_only:
        methods = {"contiguous": methods["contiguous"]}
    else:
        for random_trial in range(8):
            methods[f"random_{random_trial}"] = np.random.default_rng(seed + random_trial).permutation
    methods["pair_halves"] = lambda: pair_affinity(route, sizes, experts, tile, False)[0]
    methods["pair_mirror"] = lambda: pair_affinity(route, sizes, experts, tile, True)[0]
    methods["pair_independent"] = lambda: independent_pairs(route, sizes, experts, tile)
    if foreign is not None:
        methods["pair_halves_foreign"] = lambda: pair_affinity(foreign, sizes, experts, tile, False)[0]
        methods["pair_mirror_foreign"] = lambda: pair_affinity(foreign, sizes, experts, tile, True)[0]
    lower_bound = ((np.bincount(route.ravel(), minlength=experts) + tile - 1) // tile).sum()
    for name, solve in methods.items():
        start = perf_counter()
        order = solve(identity) if name.startswith("random_") else solve()
        plan_ms = (perf_counter() - start) * 1000
        assert np.array_equal(np.sort(order), identity)
        counts = counts_by_group(route, order, sizes, experts)
        tiles_by_chunk = ((counts + tile - 1) // tile).sum(axis=1)
        active_tiles = int(tiles_by_chunk.sum())
        weighted_work = int(tiles_by_chunk @ work_per_chunk) if work_per_chunk is not None else ""
        expert_group_touches = int(np.count_nonzero(counts))
        start = perf_counter()
        first, second, max_cycle = involutions(order)
        swap_plan_ms = (perf_counter() - start) * 1000
        touches = int(np.count_nonzero(first != identity) + np.count_nonzero(second != identity))
        yield dict(method=name, active_tiles=active_tiles, weighted_tile_work=weighted_work,
                   unconstrained_tile_lower_bound=int(lower_bound),
                   expert_group_touches=expert_group_touches,
                   fc2_weight_bytes_if_no_cross_group_reuse=expert_group_touches*intermediate*hidden*2,
                   permute_memory_traffic_bytes=touches * hidden * 4,
                   max_cycle=max_cycle, swap_plan_ms=swap_plan_ms, token_plan_ms=plan_ms)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget-mib", required=True, type=float)
    parser.add_argument("--panel-cols", required=True, type=int)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weights, cases = capture_checkpoint(args.model, args.corpus)
    rows = []
    for (split, tokens), layers in cases.items():
        if tokens not in (512, 2048):
            continue
        for index, (_, decisions, _, _) in layers.items():
            experts, intermediate, hidden = weights[index][1].shape
            assert experts <= 64
            route = decisions.cpu().numpy().astype(np.int32)
            assert (route >= 0).all() and (route < experts).all()
            assert np.all(np.diff(np.sort(route, axis=1), axis=1) != 0)
            other = "validation" if split == "development" else "development"
            foreign = cases[other, tokens][index][1].cpu().numpy().astype(np.int32)
            budget = int(args.budget_mib * 2**20)
            # Reserve the permutation and inverse before the shape-based plan.
            # The measured epilogue would gather from the inverse while writing the live residual.
            maps = 2 * round_allocation(2 * tokens)
            bit_bytes = (tokens // 2 + 7) // 8
            bits = round_allocation(bit_bytes)
            for placement, metadata in (("external", 0), ("output_reuse", 0),
                                        ("output_reuse_charged", maps), ("output_reuse_bits", bits)):
                plan = plan_workspace(tokens, hidden, intermediate, experts, route.shape[1],
                                      args.panel_cols, budget - metadata, reuse=placement != "external")
                sizes = [chunk.stop - chunk.start for chunk in plan.chunks]
                # Ceil separately for the last panel. FC1 has both the gate and up projections.
                work = np.array([
                    2 * ((intermediate + 127) // 128) * ((hidden + 31) // 32)
                    + sum((min(chunk.panel_cols, hidden - start) + 127) // 128
                          for start in range(0, hidden, chunk.panel_cols)) * ((intermediate + 31) // 32)
                    for chunk in plan.chunks
                ])
                for tile in (16, 32):
                    for r in candidate_rows(route, sizes, experts, hidden, intermediate, tile, 972 + index,
                                             bit_only=placement == "output_reuse_bits",
                                             foreign=foreign, work_per_chunk=work):
                        rows.append(dict(model=model, split=split, tokens=tokens, layer=index, placement=placement,
                                         block_m=tile, chunks=len(sizes), planned_peak_bytes=plan.allocated_bytes + metadata,
                                         charged_map_bytes=metadata, residual_restore_map_bytes=maps, packed_swap_bits_bytes=bit_bytes,
                                         standalone_restore_map_bytes=3 * round_allocation(2 * tokens), **r))
            write_csv(args.output, rows)


if __name__ == "__main__":
    main()
