"""Measure overlap between one indexed prefill graph and the other lane's eager decode."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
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
            SELECT k.start, k.end, k.streamId, k.correlationId, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE k.start >= ? AND k.start < ? ORDER BY k.start
        """, (begin, end)).fetchall()
    graph = [event for event in events if event[3] in launches]
    graph_streams = {event[2] for event in graph}
    if len({event[3] for event in graph}) != 1 or len(graph_streams) != 1 or any(row[1] > end for row in events):
        raise ValueError(f"Expected one complete prefill graph in {database.name}")
    decode = [(a, b, stream) for a, b, stream, correlation, _ in events
              if stream not in graph_streams and correlation not in launches]
    if len({row[2] for row in decode}) != 1:
        raise ValueError(f"Expected decode on one peer stream in {database.name}")

    prefill_intervals = union([(first, last) for first, last, *_ in graph])
    decode_intervals = union([(first, last) for first, last, _ in decode])
    overlap = intersection(prefill_intervals, decode_intervals)
    _, model, replay, wave = label.split("/")
    if model != reference["model"] or replay != reference["survivor_decode"]:
        raise ValueError(f"Inconsistent replacement control in {database.name}")
    if replay in ("serial", "decode_first") and overlap:
        raise ValueError(f"Overlapping kernels in serial capture {database.name}")
    row = {"capture": database.stem, "model": model, "replay": replay, "wave": int(wave),
           "prefill_policy": reference["prefill_policy"], "slots": int(reference["requested_slots"]),
           "tokens": int(reference.get("arrival_tokens", reference["tokens"]).split("|")[int(wave)]),
           "lead_count": int(reference.get("decode_lead_count", 0)),
           "prefill_fc1_block_n": int(reference.get("prefill_fc1_block_n", 128)),
           "prefill_route_store": reference.get("prefill_route_store", "sorted"),
           "offset": int(reference["offset"]), "prefill_kernels": len(graph), "decode_kernels": len(decode),
           "prefill_active_ns": sum(last - first for first, last in prefill_intervals),
           "decode_active_ns": sum(last - first for first, last in decode_intervals), "overlap_ns": overlap,
           "kernel_span_ns": max(item[1] for item in events) - min(item[0] for item in events)}
    stages = expert_stage_intervals([(a, b, name) for a, b, _, _, name in graph], database.name)
    for stage, intervals in stages.items():
        row[f"{stage}_launches"] = len(intervals)
        row[f"{stage}_kernel_ns"] = sum(b - a for a, b in intervals)
        row[f"{stage}_decode_overlap_ns"] = intersection(union(intervals), decode_intervals)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(database) for database in args.databases])


if __name__ == "__main__":
    main()
