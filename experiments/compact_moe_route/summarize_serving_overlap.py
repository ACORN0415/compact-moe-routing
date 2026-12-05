"""Compute the intersection of actual GPU kernel intervals from two serving streams."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


def union(intervals):
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def intersection(left, right):
    common = 0
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        common += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return common


def trace_rows(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) LIKE 'serving-overlap/%' AND n.end IS NOT NULL
            ORDER BY n.start
        """).fetchall()
        kernels = db.execute("""
            SELECT start, end, deviceId, contextId, streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start
        """).fetchall()
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        api_tables = [table for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
                      if table in tables]
        if not ranges or not api_tables:
            raise ValueError(f"Expected serving NVTX ranges and CUDA launches in {database}")
        launch_ranges = db.execute("""
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) IN ('serving_incumbent_launch', 'serving_arrival_launch')
            ORDER BY n.start
        """).fetchall()
        launches = defaultdict(list)
        for table in api_tables:
            hits = db.execute(f"""
                SELECT a.globalTid, a.start, k.start, k.end, k.deviceId, k.contextId, k.streamId
                FROM {table} a
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = a.correlationId
            """)
            for thread, host_start, *kernel in hits:
                launches[thread].append((host_start, *kernel))
        launch_starts = {}
        for thread, records in launches.items():
            records.sort()
            launch_starts[thread] = [r[0] for r in records]
        branch_starts = [r[0] for r in launch_ranges]
        starts = [row[0] for row in kernels]
        for start, end, label in ranges:
            _, model, split, seed, repeat, policy, execution = label.split("/")
            request_kernels = kernels[bisect_left(starts, start):bisect_left(starts, end)]
            if not request_kernels or any(row[1] > end for row in request_kernels):
                raise ValueError(f"Incomplete kernel interval {label}")
            record = {"capture": database.stem, "model": model, "split": split, "seed": int(seed),
                      "repeat": int(repeat), "policy": policy, "execution": execution, "trace_label": label}
            if execution == "prefill_first":
                if len({row[2:] for row in request_kernels}) != 1:
                    raise ValueError(f"Prefill-first reference used multiple kernel streams for {label}")
                yield {**record, "incumbent_kernels": None, "arrival_kernels": None,
                       "incumbent_active_ns": None, "arrival_active_ns": None, "overlap_ns": 0,
                       "fraction_shorter_active": None}
                continue
            branches = []
            destinations = []
            request_branches = launch_ranges[bisect_left(branch_starts, start):bisect_left(branch_starts, end)]
            branches_by_name = {r[3]: r for r in request_branches}
            expected = ("serving_incumbent_launch", "serving_arrival_launch")
            if len(request_branches) != 2 or branches_by_name.keys() != set(expected):
                raise ValueError(f"Expected one launch range for each branch in {label}")
            for region in expected:
                range_start, range_end, thread, _ = branches_by_name[region]
                first = bisect_left(launch_starts[thread], range_start)
                last = bisect_left(launch_starts[thread], range_end)
                branch_launches = [(a, b, tuple(stream)) for _, a, b, *stream in launches[thread][first:last]
                                   if start <= a and b <= end]
                descendants = {stream for _, _, stream in branch_launches}
                if len(descendants) != 1:
                    raise ValueError(f"Expected a unique CUDA device, context and stream in {region} for {label}")
                destination = descendants.pop()
                destinations.append(destination)
                begin, finish = min(r[0] for r in branch_launches), max(r[1] for r in branch_launches)
                branches.append([(a, b) for a, b, *stream in request_kernels
                                 if tuple(stream) == destination and begin <= a and b <= finish])
            if destinations[0][:2] != destinations[1][:2] or destinations[0] == destinations[1]:
                raise ValueError(f"Expected two launch streams in the same CUDA context for {label}")
            bg, fg = (union(items) for items in branches)
            common = intersection(bg, fg)
            if execution.startswith("streams_serial") and common:
                raise ValueError(f"Unexpected intersection in serialized control {label}")
            bg_ns, fg_ns = (sum(b - a for a, b in area) for area in (bg, fg))
            yield {**record, "incumbent_kernels": len(branches[0]), "arrival_kernels": len(branches[1]),
                   "incumbent_active_ns": bg_ns, "arrival_active_ns": fg_ns, "overlap_ns": common,
                   "fraction_shorter_active": common / min(bg_ns, fg_ns)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sqlite", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for p in args.sqlite for row in trace_rows(p)])


if __name__ == "__main__":
    main()
