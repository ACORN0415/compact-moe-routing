"""Measure actual overlap across the independent replays in a cached serving wave."""

import argparse
import csv
import gzip
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def summarize(path, raw_dir=None):
    with path.with_suffix(".csv").open(newline="") as file:
        (run,) = csv.DictReader(file)
    if run["exact_waves"] != "3" or run["profiled"] != "True":
        raise ValueError(f"Expected a verified profiled wave in {path.name}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        labels = db.execute("""
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-turn-wave/%'
            ORDER BY n.start
        """).fetchall()
        count = int(run["decode_steps"])
        request_chunks = (run["chunks"].split("|"), run.get("peer_chunks", run["chunks"]).split("|"))
        append_count = sum(map(len, request_chunks))
        if len(labels) != count + append_count:
            raise ValueError(f"Missing Graph launches in {path.name}")
        events = {"append": [], "decode": []}
        streams = {"append": set(), "decode": set()}
        prelude_end = None
        seen = set()
        intermediate = {}
        raw = {}
        for begin, end, thread, label in labels:
            _, model, schedule, policy, offset, stage = label.split("/")
            if ((model, schedule, policy, offset) != (run["model"], run["schedule"], run["policy"],
                                                       run["offsets"].split("|")[1]) or stage in seen):
                raise ValueError(f"Profile label does not match the run manifest in {path.name}")
            seen.add(stage)
            descendants = db.execute("""
                SELECT k.start, k.end, k.deviceId, k.contextId, k.streamId, names.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME a
                JOIN StringIds apis ON apis.id = a.nameId
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = a.correlationId
                JOIN StringIds names ON names.id = k.shortName
                WHERE a.start >= ? AND a.end <= ? AND a.globalTid = ? AND apis.value LIKE 'cudaGraphLaunch%'
                ORDER BY k.start
            """, (begin, end, thread)).fetchall()
            if not descendants:
                raise ValueError(f"No CUDA Graph kernels for {stage} in {path.name}")
            lane = stage.split("_")[0]
            streams[lane].update(tuple(row[2:5]) for row in descendants)
            if stage == "decode_0":
                prelude_end = descendants[-1][1]
            else:
                events[lane].extend((start, stop, name) for start, stop, *_, name in descendants)
            if lane == "append":
                _, request, chunk = stage.split("_")
                if int(chunk) + 1 < len(request_chunks[int(request)]):
                    intermediate[stage] = descendants
            if raw_dir is not None and stage in intermediate:
                raw[stage] = descendants

    if raw_dir is not None:
        with gzip.open(raw_dir / f"{path.stem}.csv.gz", "wt", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("stage", "start_ns", "end_ns", "device", "context", "stream", "kernel"))
            for stage, descendants in raw.items():
                writer.writerows((stage, *row) for row in descendants)

    prefill_stream, = streams["append"]
    decode_stream, = streams["decode"]
    if prefill_stream[:2] != decode_stream[:2] or prefill_stream == decode_stream:
        raise ValueError(f"Expected distinct execution streams on one GPU in {path.name}")
    active = {lane: union(sorted((a, b) for a, b, _ in values)) for lane, values in events.items()}
    if prelude_end is None or min(intervals[0][0] for intervals in active.values()) < prelude_end:
        raise ValueError(f"Wave kernels preceded the incumbent prelude in {path.name}")
    duration = {lane: sum(b - a for a, b in intervals) for lane, intervals in active.items()}
    common = intersection(active["append"], active["decode"])
    if run["schedule"] not in ("overlap", "paired_overlap") and common:
        raise ValueError(f"Serialized control has overlapping kernels in {path.name}")
    row = {
        "capture": path.stem, "model": run["model"], "policy": run["policy"], "schedule": run["schedule"],
        "intermediate_commit": run.get("intermediate_commit", "full"),
        "stable_tiled_route": run.get("stable_tiled_route", "False"),
        "append_stream": prefill_stream[2], "decode_stream": decode_stream[2], "append_active_ns": duration["append"],
        "decode_active_ns": duration["decode"], "overlap_ns": common,
        "fraction_decode_overlap": common / duration["decode"],
        "gpu_span_ns": max(i[-1][1] for i in active.values()) - min(i[0][0] for i in active.values()),
    }
    stages = expert_stage_intervals(sorted(events["append"]), path.name)
    for label, prefixes in (
        ("radix_sort", ("DeviceRadixSort",)),
        ("tiled_route", ("_joint_route_",)),
        ("route_prepare", ("DeviceRadixSort", "_joint_route_", "_route_")),
    ):
        selected = [(begin, end) for begin, end, name in events["append"] if name.startswith(prefixes)]
        row[f"{label}_launches"] = len(selected)
        row[f"{label}_kernel_ns"] = sum(end - begin for begin, end in selected)
    for name in ("route_metadata", "fc1", "fc2", "combine"):
        intervals = stages[name]
        row[f"{name}_launches"] = len(intervals)
        row[f"{name}_kernel_ns"] = sum(b - a for a, b in intervals)
        row[f"{name}_decode_overlap_ns"] = intersection(union(intervals), active["decode"])
    for stage, intervals in intermediate.items():
        row[f"{stage}_span_ns"] = intervals[-1][1] - intervals[0][0]
        row[f"{stage}_kernel_ns"] = sum(end - start for start, end, *_ in intervals)
        row[f"{stage}_kernel_launches"] = len(intervals)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    parser.add_argument("--raw-dir", type=Path, help="Write kernel events for nonterminal append chunks")
    args = parser.parse_args()
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
    rows = [summarize(path, args.raw_dir) for path in args.databases]
    fields = dict.fromkeys(field for row in rows for field in row)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
