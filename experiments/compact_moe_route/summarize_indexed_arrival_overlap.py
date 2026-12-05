"""Measure overlap between one indexed prefill graph and the other lane's eager decode."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as file:
        (reference,) = csv.DictReader(file)
    if reference["status"] != "ok" or reference["live_kv_unchanged"] != "True":
        raise ValueError(f"Unverified replacement in {database.name}")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-indexed-arrival/%'
        """).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"Expected one measured arrival in {database.name}")
        begin, end, label = ranges[0]
        names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        launches = set()
        for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            if name not in names:
                continue
            launches.update(correlation for (correlation,) in db.execute(f"""
                SELECT a.correlationId FROM {name} a JOIN StringIds s ON s.id = a.nameId
                WHERE a.start >= ? AND a.end <= ? AND lower(s.value) LIKE '%graphlaunch%'
            """, (begin, end)))
        events = db.execute("""
            SELECT start, end, streamId, correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE start >= ? AND start < ? ORDER BY start
        """, (begin, end)).fetchall()
    graph = [(a, b, stream, correlation) for a, b, stream, correlation in events if correlation in launches]
    graph_streams = {event[2] for event in graph}
    if len({event[3] for event in graph}) != 1 or len(graph_streams) != 1 or any(row[1] > end for row in events):
        raise ValueError(f"Expected one complete prefill graph in {database.name}")
    decode = [(a, b, stream) for a, b, stream, correlation in events
              if stream not in graph_streams and correlation not in launches]
    if len({row[2] for row in decode}) != 1:
        raise ValueError(f"Expected decode on one peer stream in {database.name}")

    prefill_intervals = union([(first, last) for first, last, _, _ in graph])
    decode_intervals = union([(first, last) for first, last, _ in decode])
    overlap = intersection(prefill_intervals, decode_intervals)
    _, model, replay, wave = label.split("/")
    if model != reference["model"] or replay != reference["survivor_decode"] or (replay == "serial" and overlap):
        raise ValueError(f"Inconsistent replacement control in {database.name}")
    return {"capture": database.stem, "model": model, "replay": replay, "wave": int(wave),
            "offset": int(reference["offset"]), "prefill_kernels": len(graph), "decode_kernels": len(decode),
            "prefill_active_ns": sum(last - first for first, last in prefill_intervals),
            "decode_active_ns": sum(last - first for first, last in decode_intervals), "overlap_ns": overlap,
            "kernel_span_ns": max(row[1] for row in events) - min(row[0] for row in events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(database) for database in args.databases])


if __name__ == "__main__":
    main()
