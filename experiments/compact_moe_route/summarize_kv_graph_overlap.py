"""Measure real CUDA kernel overlap during a set of independent Graph replays."""

import argparse
from collections import defaultdict
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def overlap_metrics(grouped_intervals):
    changes = defaultdict(int)
    for intervals in grouped_intervals.values():
        for start, end in union(intervals):
            changes[start] += 1
            changes[end] -= 1
    active = peak = common = total = 0
    previous = min(changes)
    for stamp, change in sorted(changes.items()):
        span = stamp - previous
        if active:
            total += span
        if active > 1:
            common += span
        active += change
        peak = max(peak, active)
        previous = stamp
    return total, common, peak


def trace_rows(database):
    url = database.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(url, uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-graph-prefill/%'
            ORDER BY n.start
        """).fetchall()
        if not ranges:
            raise ValueError(f"No graph prefill range in {database}")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        api_tables = [name for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
                      if name in tables]
        for start, end, label in ranges:
            _, model, policy, schedule, slots, *case = label.split("/")
            offset, repeat = map(int, case) if case else (None, None)
            kernels = db.execute("""
                SELECT start, end, deviceId, contextId, streamId, correlationId, globalPid
                FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE start >= ? AND start < ? ORDER BY start
            """, (start, end)).fetchall()
            if not kernels or len({(k[2], k[3], k[6]) for k in kernels}) != 1 or any(k[1] > end for k in kernels):
                raise ValueError(f"Incomplete GPU kernel trace in {label}")
            launches = {}
            for table in api_tables:
                for correlation, timestamp in db.execute(f"""
                    SELECT a.correlationId, a.start FROM {table} a JOIN StringIds s ON a.nameId = s.id
                    WHERE a.start >= ? AND a.end <= ? AND lower(s.value) LIKE '%graphlaunch%'
                """, (start, end)):
                    launches[correlation] = min(timestamp, launches.get(correlation, timestamp))
            non_graph_kernels = 0
            if policy == "indexed_lane":
                # Input copies and slot selection precede each graph on its own stream.
                graph_kernels = [kernel for kernel in kernels if kernel[5] in launches]
                non_graph_kernels = len(kernels) - len(graph_kernels)
                kernels = graph_kernels
            graphs = defaultdict(list)
            streams = defaultdict(list)
            for first, last, _, _, stream, correlation, _ in kernels:
                graphs[correlation].append((first, last))
                streams[stream].append((first, last))
            if len(graphs) != int(slots) or not graphs.keys() <= launches.keys():
                raise ValueError(f"Expected one reconstructible Graph launch per slot in {label}")
            active, concurrent, peak_graphs = overlap_metrics(graphs)
            _, stream_overlap, peak_streams = overlap_metrics(streams)
            head = min(graphs, key=launches.__getitem__)
            others = sorted(event for graph, events in graphs.items() if graph != head for event in events)
            head_overlap = intersection(union(graphs[head]), union(others))
            if schedule in ("single_stream", "serialized_streams") and concurrent:
                raise ValueError(f"Serialized control unexpectedly overlapped Graphs in {label}")
            if schedule == "front_then_overlap" and head_overlap:
                raise ValueError(f"Priority head overlapped later Graphs in {label}")
            yield {"capture": database.stem, "model": model, "mode": policy, "replay": schedule,
                   "slots": int(slots), "offset": offset, "repeat": repeat,
                   "graph_launches": len(graphs), "gpu_streams": len(streams),
                   "kernel_launches": len(kernels), "non_graph_kernels": non_graph_kernels,
                   "active_union_ns": active, "graph_overlap_ns": concurrent,
                   "max_concurrent_graphs": peak_graphs, "first_graph_overlap_ns": head_overlap,
                   "stream_overlap_ns": stream_overlap,
                   "max_concurrent_streams": peak_streams}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for database in args.databases for row in trace_rows(database)])


if __name__ == "__main__":
    main()
