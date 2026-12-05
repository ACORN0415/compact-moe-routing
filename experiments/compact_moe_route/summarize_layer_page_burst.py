"""Attribute concurrent layer-page bursts to two prefill graphs and eager decode."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def intersect_intervals(left, right):
    i = j = 0
    result = []
    while i < len(left) and j < len(right):
        begin = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if begin < end:
            result.append((begin, end))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as file:
        (reference,) = csv.DictReader(file)
    if reference["status"] != "ok" or reference["exact_swaps"] != "3":
        raise ValueError(f"Unverified burst in {database.name}")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-layer-page-burst/%'
        """).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"Expected one measured burst in {database.name}")
        begin, end, label = ranges[0]
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        launches = {}
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if table in tables:
                for start, correlation in db.execute(f"""
                    SELECT a.start, a.correlationId FROM {table} a JOIN StringIds s ON s.id = a.nameId
                    WHERE a.start >= ? AND a.end <= ? AND lower(s.value) LIKE '%graphlaunch%'
                """, (begin, end)):
                    launches[correlation] = min(start, launches.get(correlation, start))
        events = db.execute("""
            SELECT k.start, k.end, k.streamId, k.correlationId, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE k.start >= ? AND k.start < ? ORDER BY k.start
        """, (begin, end)).fetchall()
    launch_count = int(reference.get("graphs_per_prefill_lane", 1))
    used = {event[3] for event in events if event[3] in launches}
    if len(used) != 2 * launch_count or not events or any(event[1] > end for event in events):
        raise ValueError(f"Expected two complete prefill graph replays in {database.name}")
    graphs = [[event for event in events if event[3] == launch]
              for launch in sorted(used, key=launches.__getitem__)]
    if launch_count > 1:
        by_stream = {}
        for group in graphs:
            stream = group[0][2]
            if any(event[2] != stream for event in group):
                raise ValueError(f"A prefill group uses multiple streams in {database.name}")
            by_stream.setdefault(stream, []).append(group)
        if sorted(map(len, by_stream.values())) != [launch_count, launch_count]:
            raise ValueError(f"Missing a prefill group in {database.name}")
        graphs = [[event for group in groups for event in group] for groups in by_stream.values()]
    graph_streams = {event[2] for graph in graphs for event in graph}
    decode = [event for event in events if event[2] not in graph_streams]
    if len(graph_streams) != int(reference["prefill_graphs"]) or len({event[2] for event in decode}) != 1:
        raise ValueError(f"Unexpected stream assignment in {database.name}")
    first, second, peer = (union([(start, end) for start, end, *_ in category])
                           for category in (*graphs, decode))
    _, model, policy, order, offset = label.split("/")
    if (model, policy, order, offset) != tuple(reference[key] for key in ("model", "policy", "order", "offset")):
        raise ValueError(f"Capture and manifest differ in {database.name}")
    row = {"capture": database.stem, "model": model, "policy": policy, "order": order, "offset": offset,
           "prefill_graphs": len(graph_streams), "decode_kernels": len(decode),
           "graphs_per_prefill_lane": launch_count,
           "incumbent_steps": int(reference.get("incumbent_steps", 1)),
           "prefill_overlap_ns": intersection(first, second),
           "prefill0_decode_overlap_ns": intersection(first, peer),
           "prefill1_decode_overlap_ns": intersection(second, peer),
           "three_way_overlap_ns": intersection(intersect_intervals(first, second), peer),
           "kernel_span_ns": max(event[1] for event in events) - min(event[0] for event in events)}
    if len(graph_streams) == 1 and row["prefill_overlap_ns"]:
        raise ValueError(f"Serial prefills overlap in {database.name}")
    if order == "lead" and row["incumbent_steps"] == 1 and (
        row["prefill0_decode_overlap_ns"] or row["prefill1_decode_overlap_ns"]
    ):
        raise ValueError(f"Lead decode overlaps a prefill in {database.name}")
    for i, graph in enumerate(graphs):
        row[f"prefill{i}_kernels"] = len(graph)
        stages = expert_stage_intervals([(a, b, name) for a, b, _, _, name in graph], database.name)
        for stage, intervals in stages.items():
            row[f"prefill{i}_{stage}_launches"] = len(intervals)
            row[f"prefill{i}_{stage}_kernel_ns"] = sum(b - a for a, b in intervals)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(db) for db in args.databases])


if __name__ == "__main__":
    main()
