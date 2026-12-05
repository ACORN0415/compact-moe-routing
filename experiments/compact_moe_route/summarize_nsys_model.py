"""Extract full-model NVTX ranges, kernel times and device allocations from nsys SQLite."""

import argparse
import csv
import sqlite3
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from pathlib import Path


def trace_rows(database):
    with sqlite3.connect(database) as connection:
        ranges = connection.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND
                  (COALESCE(n.text, s.value) LIKE '%/prefill' OR COALESCE(n.text, s.value) LIKE '%/decode')
            ORDER BY n.start
        """).fetchall()
        kernels = connection.execute("""
            SELECT k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
        """).fetchall()
        events = connection.execute("""
            SELECT start, bytes, memoryOperationType
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS
            WHERE memKind = 2 AND memoryOperationType IN (0, 1)
            ORDER BY start, rowid
        """).fetchall()

    timestamps = [start for start, _, _ in events]
    # Nsight emits allocations already active when capture starts at timestamp zero.
    live_bytes = [0, *accumulate(size if op == 0 else -size for _, size, op in events)]
    for start, end, label in ranges:
        model, split, prompt, layout, allocator, stage = label.split("/")
        first_event, last_event = bisect_right(timestamps, start), bisect_right(timestamps, end)
        active = [(b - a, name) for a, b, name in kernels if start <= a and b <= end]
        durations = Counter()
        counts = Counter()
        for duration, name in active:
            durations[name] += duration
            counts[name] += 1
        yield {
            "model": model, "split": split, "prompt_tokens": int(prompt), "layout": layout,
            "allocator": allocator, "stage": stage, "range_ms": (end - start) / 1e6,
            "kernel_count": len(active), "kernel_sum_ms": durations.total() / 1e6,
            "route_kernel_ms": (durations["_route_small"] + durations["_route_metadata"]) / 1e6,
            "grouped_gemm_ms": durations["grouped_gemm_direct_kernel"] / 1e6,
            "combine_ms": durations["_combine_kernel"] / 1e6,
            "combine_launches": counts["_combine_kernel"],
            "device_live_at_start_bytes": live_bytes[first_event],
            "device_live_peak_bytes": max(live_bytes[first_event:last_event + 1]),
            "device_alloc_events": sum(op == 0 for _, _, op in events[first_event:last_event]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sqlite", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row for database in args.sqlite for row in trace_rows(database)]
    if not rows:
        parser.error("No annotated model stages were found")
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
