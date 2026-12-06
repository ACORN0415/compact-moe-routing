"""Find the exact minimum number of recounts for captured Qwen patch budgets on CPU."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.bench_checkpoint_route import (
    checkpoint_segment_counts, select_tile_patches, shared_patch_offsets,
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


def compare(ids, experts, divisor):
    counts = checkpoint_segment_counts(ids, experts).astype(np.int64)
    fine = counts[:, :7]
    wide = fine.max(axis=1) - 8 * np.minimum(fine.min(axis=1) // 8, 7) > 15
    queries = counts[:, 1::2].sum(axis=1)
    eligible = wide & (queries > 0)
    order = np.argsort(np.where(eligible, -queries, 1), axis=1, kind="stable")
    _, options = next(checkpoint_layouts(experts, (), shared_patch_divisors=(divisor,), tokens=len(ids)))
    capacity = options["shared_patch_capacity"]
    grants = np.diff(shared_patch_offsets(np.minimum(eligible.sum(axis=1), 31), capacity))
    recounts = np.zeros(3, dtype=np.int64)
    nodes = 0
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
    return (capacity, *map(int, recounts), nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--divisor", type=int, choices=(8, 12, 16, 24, 32), default=16)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("sample", "offset", "layer", "tokens", "experts", "patch_slots",
                     "traffic_recounts", "tile_recounts", "minimum_recounts", "search_nodes"))
    for _, sample, offset, layer, ids, experts in qwen_cases(args.qwen_trace):
        if len(ids) == 12288:
            writer.writerow((sample, offset, layer, len(ids), experts, *compare(ids, experts, args.divisor)))


if __name__ == "__main__":
    main()
