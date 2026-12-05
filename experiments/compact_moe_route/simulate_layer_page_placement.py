"""Bound the potential FIFO gain of eliminating layer-page fragmentation."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, lcm, prod
from pathlib import Path

from experiments.compact_moe_route.indexed_kv_extents import ExtentPool, extent_budget


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    heads: int
    head_dim: int
    intermediate: int


MODELS = (Model("granitemoe", 24, 8, 64, 512), Model("olmoe", 16, 16, 128, 1024))
WINDOW = 24
SLOTS = 8
SHORT_LIMIT = 1024
QUANTUM_ELEMENTS = 128
REFERENCE_LONGS = 2
TRACE_HASH = "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"


def workloads(source):
    if sha256(source.read_bytes()).hexdigest() != TRACE_HASH:
        raise ValueError("Use the published Splitwise Azure Code trace")
    with source.open(newline="") as file:
        eligible = [
            (index, 256 * ceil(int(row["ContextTokens"]) / 256), int(row["GeneratedTokens"]))
            for index, row in enumerate(csv.DictReader(file))
            if 512 <= int(row["ContextTokens"]) <= 2048 and 2 <= int(row["GeneratedTokens"]) <= 32
        ]
    return [eligible[start:start + WINDOW] for start in range(0, len(eligible) - WINDOW + 1, WINDOW)]


def shape_budget(model, lengths, steps):
    def shape(length):
        return model.layers, 2, 1, model.heads, length + steps, model.head_dim

    _, budget = extent_budget(SLOTS, shape(SHORT_LIMIT), shape(max(lengths)), REFERENCE_LONGS, QUANTUM_ELEMENTS)
    alignment = lcm(QUANTUM_ELEMENTS, model.intermediate, 256)
    widths = {length: ceil(prod(shape(length)[1:]) / alignment) * alignment // QUANTUM_ELEMENTS for length in lengths}
    return budget, widths


def plan(pool, parts, width, limit):
    total = parts * width
    for start, length in pool.free:
        if length >= total:
            return ((start, total),)
    if limit == 1:
        return ()
    holes = sorted(((start, length // width) for start, length in pool.free if length >= width),
                   key=lambda extent: (-extent[1], extent[0]))
    found = []
    for start, capacity in holes[:limit]:
        count = min(parts, capacity)
        found.append((start, count * width))
        parts -= count
        if parts == 0:
            return tuple(found)
    return ()


def simulate(entries, model, layout):
    lengths = [length for _, length, _ in entries]
    max_steps = max(tokens for _, _, tokens in entries) - 1
    budget, pages = shape_budget(model, lengths, max_steps)
    ideal = layout == "ideal"
    if layout == "half_layer":
        if any(size % 2 for size in pages.values()):
            raise ValueError("The half-layer sensitivity requires page-aligned K and V")
        parts = 2 * model.layers
        pages = {length: size // 2 for length, size in pages.items()}
    else:
        parts = model.layers
    limit = {"one_run": 1, "two_runs": 2}.get(layout, parts)

    pool = ExtentPool(budget)
    active = {}
    active_cost = 0
    admission_rounds = []
    blocked_runs = blocked_layer_fit = rounds = max_runs = index = 0
    while index < len(entries) or active:
        survivors = tuple(active)
        if index < len(entries) and len(active) < SLOTS:
            _, length, tokens = entries[index]
            width = pages[length]
            needed = parts * width
            leases = () if ideal else plan(pool, parts, width, limit)
            can_admit = active_cost + needed <= budget if ideal else bool(leases)
            if can_admit:
                for start, count in leases:
                    pool.reserve(start, count)
                active[index] = tokens - 1, needed, leases
                active_cost += needed
                admission_rounds.append(rounds)
                max_runs = max(max_runs, len(leases))
                index += 1
            elif not ideal and active_cost + needed <= budget:
                if sum(count // width for _, count in pool.free) >= parts:
                    blocked_runs += 1
                else:
                    blocked_layer_fit += 1
        for request in survivors:
            remaining, cost, leases = active[request]
            if remaining == 1:
                for start, count in leases:
                    pool.release(start, count)
                active_cost -= cost
                del active[request]
            else:
                active[request] = remaining - 1, cost, leases
        rounds += 1
    if pool.used or active_cost:
        raise RuntimeError("The queue did not release every request")
    return {"rounds": rounds, "run_limit_blocked_rounds": blocked_runs, "layer_fit_blocked_rounds": blocked_layer_fit,
            "largest_runs": max_runs, "admission_rounds": "|".join(map(str, admission_rounds))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for index, entries in enumerate(workloads(args.source)):
        for model in MODELS:
            for layout in ("one_run", "two_runs", "all_runs", "half_layer", "ideal"):
                rows.append({"window": index, "first_source_row": entries[0][0], "last_source_row": entries[-1][0],
                             "model": model.name, "layout": layout, **simulate(entries, model, layout)})
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
