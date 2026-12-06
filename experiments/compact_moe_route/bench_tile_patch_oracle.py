"""Find the exact minimum number of recounts for captured Qwen patch budgets on CPU."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.bench_checkpoint_route import (
    checkpoint_segment_counts, coverage_patch_offsets, dual_patch_curves, select_tile_patches, shared_patch_offsets,
    traffic_patch_curves,
)
from experiments.compact_moe_route.bench_routing_storage import checkpoint_layouts
from experiments.compact_moe_route.check_cutoffs import qwen_cases


def expert_mask(experts):
    return sum(1 << int(expert) for expert in experts)


def maximum_complete_tiles(requirements, budget, incumbent):
    """Branch on an expert, bounding the result by tiles still feasible."""
    best = incumbent
    nodes = 0

    def visit(edges, remaining, complete):
        nonlocal best, nodes
        nodes += 1
        candidates = {mask: count for mask, count in edges.items() if mask.bit_count() <= remaining}
        complete += candidates.pop(0, 0)
        best = max(best, complete)
        upper_bound = complete + sum(candidates.values())
        if upper_bound <= best:
            return
        union = 0
        for mask in candidates:
            union |= mask
        if union.bit_count() <= remaining:
            best = upper_bound
            return
        incidence = Counter()
        for mask, count in candidates.items():
            while mask:
                bit = mask & -mask
                incidence[bit] += count
                mask ^= bit
        bit = max(incidence, key=lambda candidate: (incidence[candidate], -candidate))
        admitted = Counter()
        for mask, count in candidates.items():
            admitted[mask & ~bit] += count
        visit(admitted, remaining - 1, complete)
        if upper_bound - incidence[bit] > best:
            visit({mask: count for mask, count in candidates.items() if not mask & bit}, remaining, complete)

    visit(Counter(requirements), budget, 0)
    return best, nodes


def maximum_route_tiles(curves, budget):
    """Choose one exact tile-completion count per block under a shared slot budget."""
    best = np.zeros(budget + 1, dtype=np.int32)
    for curve in curves:
        updated = best + curve[0]
        for slots in range(1, min(len(curve) - 1, budget) + 1):
            if curve[slots] > curve[slots - 1]:
                np.maximum(updated[slots:], best[:-slots] + curve[slots], out=updated[slots:])
        best = updated
    return int(best[-1])


def compare(ids, experts, divisor, *, route_oracle=False, exchange_oracle=False):
    counts = checkpoint_segment_counts(ids, experts).astype(np.int64)
    fine = counts[:, :7]
    wide = fine.max(axis=1) - 8 * np.minimum(fine.min(axis=1) // 8, 7) > 15
    queries = counts[:, 1::2].sum(axis=1)
    eligible = wide & (queries > 0)
    order = np.argsort(np.where(eligible, -queries, 1), axis=1, kind="stable")
    _, options = next(checkpoint_layouts(experts, (), shared_patch_divisors=(divisor,), tokens=len(ids)))
    capacity = options["shared_patch_capacity"]
    limits = np.minimum(eligible.sum(axis=1), 31)
    grants = np.diff(shared_patch_offsets(limits, capacity))
    recounts = np.zeros(3, dtype=np.int64)
    nodes = 0
    route_nodes = 0
    total_tiles = 0
    curves = []
    if route_oracle or exchange_oracle:
        ranked = order[:, :min(31, experts)]
        valid = np.take_along_axis(eligible, ranked, axis=1)
        traffic_curves = traffic_patch_curves(ids, wide, ranked, valid)
        coverage_grants = np.diff(coverage_patch_offsets(limits, capacity, traffic_curves))
        coverage_complete = 0
    for i, budget in enumerate(grants):
        entries = ids[i * 512:(i + 1) * 512]
        starts = (np.arange(64, 512, 128)[:, None] + np.arange(0, 64, 8)).ravel()
        requirements = []
        for start in starts[starts < len(entries)]:
            routed = np.unique(entries[start:start + 8])
            requirements.append(expert_mask(routed[wide[i, routed]]))
        baseline = order[i, :budget]
        greedy = select_tile_patches(entries, wide[i], queries[i], baseline)
        base_mask, greedy_mask = expert_mask(baseline), expert_mask(greedy)
        base_complete = sum((mask & ~base_mask) == 0 for mask in requirements)
        greedy_complete = sum((mask & ~greedy_mask) == 0 for mask in requirements)
        exact, visits = maximum_complete_tiles(requirements, int(budget), greedy_complete)
        recounts += len(requirements) - np.array((base_complete, greedy_complete, exact))
        nodes += visits
        if route_oracle or exchange_oracle:
            curve = []
            best = 0
            for slots in range(limits[i] + 1):
                if slots == budget:
                    best = exact
                elif best < len(requirements):
                    best, visits = maximum_complete_tiles(requirements, slots, best)
                    route_nodes += visits
                curve.append(best)
            curves.append(curve)
            total_tiles += len(requirements)
            coverage_baseline = order[i, :coverage_grants[i]]
            coverage_chosen = expert_mask(select_tile_patches(entries, wide[i], queries[i], coverage_baseline))
            coverage_complete += sum((mask & ~coverage_chosen) == 0 for mask in requirements)
    fixed = (capacity, *map(int, recounts), nodes)
    if route_oracle or exchange_oracle:
        traffic_complete = traffic_curves[np.arange(len(limits)), coverage_grants].sum()
        traffic_maximum = maximum_route_tiles([curve[:limit + 1] for curve, limit in zip(traffic_curves, limits)],
                                              capacity)
        fixed_coverage_maximum = sum(curve[grant] for curve, grant in zip(curves, coverage_grants))
        fixed += (total_tiles - maximum_route_tiles(curves, capacity), route_nodes + nodes,
                  total_tiles - traffic_complete, total_tiles - traffic_maximum,
                  total_tiles - coverage_complete, total_tiles - fixed_coverage_maximum)
        if exchange_oracle:
            dual = dual_patch_curves(ids, wide, queries, limits, traffic_curves)
            exchanged = np.diff(coverage_patch_offsets(limits, capacity, traffic_curves, dual))
            dual_maximum = maximum_route_tiles([curve[:limit + 1] for curve, limit in zip(dual, limits)], capacity)
            fixed += (total_tiles - int(dual[np.arange(len(limits)), exchanged].sum()), total_tiles - dual_maximum)
    return fixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--divisor", type=int, choices=(8, 12, 16, 24, 32), default=16)
    parser.add_argument("--route-oracle", action="store_true", help="Also optimize the grants across blocks")
    parser.add_argument("--exchange-oracle", action="store_true", help="Compare slot exchange to optimal dual-prefix grants")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("sample", "offset", "layer", "tokens", "experts", "patch_slots",
              "traffic_recounts", "tile_recounts", "minimum_recounts", "search_nodes")
    if args.route_oracle or args.exchange_oracle:
        fields += ("route_minimum_recounts", "route_search_nodes", "coverage_traffic_recounts",
                   "minimum_traffic_recounts", "coverage_tile_recounts", "coverage_grants_minimum_recounts")
    if args.exchange_oracle:
        fields += ("exchange_recounts", "minimum_dual_recounts")
    writer.writerow(fields)
    for _, sample, offset, layer, ids, experts in qwen_cases(args.qwen_trace):
        if len(ids) == 12288:
            row = compare(ids, experts, args.divisor, route_oracle=args.route_oracle, exchange_oracle=args.exchange_oracle)
            writer.writerow((sample, offset, layer, len(ids), experts, *row))


if __name__ == "__main__":
    main()
