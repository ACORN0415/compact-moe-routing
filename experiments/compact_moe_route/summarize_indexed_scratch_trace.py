"""Measure expert operations inside a verified request replacement graph."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


def expert_stage_intervals(events, label):
    stages = {stage: [] for stage in ("indexed_kv_write", "route_metadata", "fc1", "fc2", "combine")}
    next_fc1 = False
    for start, stop, name in events:
        if name.startswith("_route_") or name == "_joint_route_maps":
            if next_fc1:
                raise ValueError(f"Expected FC1 after routing in {label}")
            stages["route_metadata"].append((start, stop))
            next_fc1 = True
        elif name == "grouped_gemm_direct_kernel":
            stages["fc1" if next_fc1 else "fc2"].append((start, stop))
            next_fc1 = False
        elif name == "_combine_kernel":
            stages["combine"].append((start, stop))
        elif name == "_write_slot":
            stages["indexed_kv_write"].append((start, stop))
    if (next_fc1 or not stages["fc1"] or len(stages["fc1"]) != len(stages["route_metadata"])
            or len(stages["fc2"]) != len(stages["combine"])):
        raise ValueError(f"FC1/FC2 and combine launches failed verification in {label}")
    return stages


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as file:
        (reference,) = csv.DictReader(file)
    if reference["status"] != "ok" or reference["live_kv_unchanged"] != "True":
        raise ValueError(f"Replacement in {database.name} did not pass verification")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-expert-scratch/%'
        """).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"Expected one replacement range in {database.name}")
        begin, end, label = ranges[0]
        events = db.execute("""
            SELECT k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            WHERE k.start >= ? AND k.start < ? ORDER BY k.start
        """, (begin, end)).fetchall()
    if not events or any(stop > end for _, stop, _ in events):
        raise ValueError(f"Incomplete GPU work in {database.name}")

    _, model, mode, policy = label.split("/")
    if (model, mode, policy) != tuple(reference[key] for key in ("model", "mode", "prefill_policy")):
        raise ValueError(f"Profile label does not match its manifest in {database.name}")
    row = {"capture": database.stem, "model": model, "mode": mode, "prefill_policy": policy,
           "offset": int(reference["offset"]), "gpu_span_ns": max(stop for _, stop, _ in events) - events[0][0]}
    for stage, intervals in expert_stage_intervals(events, database.name).items():
        row[f"{stage}_launches"] = len(intervals)
        row[f"{stage}_kernel_ns"] = sum(last - first for first, last in intervals)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(database) for database in args.databases])


if __name__ == "__main__":
    main()
