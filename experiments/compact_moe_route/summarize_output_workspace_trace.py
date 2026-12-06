"""Extract ordered-combine GPU durations from annotated Nsight Systems captures."""

import argparse
from bisect import bisect_left
import csv
from pathlib import Path
import sqlite3
from statistics import median


def trace_rows(database, expert_stages=False):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        requests = connection.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND (COALESCE(n.text, s.value) LIKE 'output-workspace/%'
                                        OR COALESCE(n.text, s.value) LIKE 'kv-arena/%')
            ORDER BY n.start
        """).fetchall()
        kernels = connection.execute("""
            SELECT k.start, k.end
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
            WHERE s.value = '_combine_kernel'
            ORDER BY k.start
        """).fetchall()
        if expert_stages:
            all_kernels = connection.execute("""
                SELECT k.start, k.end, s.value
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
                ORDER BY k.start
            """).fetchall()
    if not requests:
        raise ValueError(f"No output workspace prefill ranges in {database}")

    starts = [start for start, _ in kernels]
    accounted = 0
    if expert_stages:
        from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
        from experiments.compact_moe_route.summarize_serving_overlap import union
        all_starts = [start for start, _, _ in all_kernels]
    for start, end, label in requests:
        parts = label.split("/")
        _, model, split, tokens, seed, repeat, policy, *counts, layers = parts
        if parts[0] == "kv-arena":
            expected = int(counts[0])
            chunks_per_layer = panels_per_layer = None
        else:
            chunks, panels = counts
            chunks_per_layer = int(chunks)
            # Old captures used a constant number of panels per chunk.
            panels_per_layer = int(panels[:-1]) if panels.endswith("p") else chunks_per_layer * int(panels)
            expected = panels_per_layer * int(layers)
        first = bisect_left(starts, start)
        last = bisect_left(starts, end)
        events = kernels[first:last]
        if len(events) != expected or any(finish > end for _, finish in events):
            raise ValueError(f"Expected {expected} enclosed combine launches for {label} in {database}")
        accounted += len(events)
        durations = [finish - begin for begin, finish in events]
        row = {
            "capture": database.stem, "model": model, "split": split, "tokens": int(tokens),
            "seed": int(seed), "repeat": int(repeat), "policy": policy, "layers": int(layers),
            "chunks_per_layer": chunks_per_layer, "panels_per_layer": panels_per_layer,
            "combine_launches": len(events), "combine_sum_ns": sum(durations),
            "combine_median_launch_ns": median(durations),
        }
        if expert_stages:
            first, last = bisect_left(all_starts, start), bisect_left(all_starts, end)
            events = all_kernels[first:last]
            stages = expert_stage_intervals(events, label)
            active = union([(begin, stop) for begin, stop, _ in events])
            active_ns = sum(stop - begin for begin, stop in active)
            span_ns = active[-1][1] - active[0][0]
            row.update(gpu_kernel_launches=len(events), gpu_kernel_active_ns=active_ns, gpu_kernel_span_ns=span_ns,
                       gpu_interkernel_gap_ns=span_ns - active_ns)
            for stage in ("route_metadata", "fc1", "fc2"):
                intervals = stages[stage]
                row[f"{stage}_launches"] = len(intervals)
                row[f"{stage}_sum_ns"] = sum(stop - begin for begin, stop in intervals)
        yield row
    if accounted != len(kernels):
        raise ValueError(f"{len(kernels) - accounted} unaccounted combine launches in {database}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sqlite", nargs="+", type=Path)
    parser.add_argument("--expert-stages", action="store_true")
    args = parser.parse_args()
    rows = [row for database in args.sqlite for row in trace_rows(database, args.expert_stages)]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
