"""Pair incumbent decode kernels and measure their temporal overlap with prefill."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
from experiments.compact_moe_route.summarize_serving_overlap import union


def read_capture(path):
    with path.with_suffix(".csv").open(newline="") as file:
        (manifest,) = csv.DictReader(file)
    if manifest["exact_waves"] != "3" or manifest["profiled"] != "True":
        raise ValueError(f"Unverified wave {path.name}")

    launches = {}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-turn-wave/%'
        """).fetchall()
        for first, last, thread, label in ranges:
            rows = db.execute("""
                SELECT k.start, k.end, names.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
                FROM CUPTI_ACTIVITY_KIND_RUNTIME a
                JOIN StringIds apis ON apis.id = a.nameId
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = a.correlationId
                JOIN StringIds names ON names.id = k.shortName
                WHERE a.start >= ? AND a.end <= ? AND a.globalTid = ? AND apis.value LIKE 'cudaGraphLaunch%'
                ORDER BY k.start
            """, (first, last, thread)).fetchall()
            name = label.rsplit("/", 1)[-1]
            if name in launches or not rows:
                raise ValueError(f"Unexpected kernels for {name} in {path.name}")
            launches[name] = rows
    count = int(manifest["decode_steps"])
    if any(f"decode_{step}" not in launches for step in range(count)):
        raise ValueError(f"Incomplete decode steps in {path.name}")
    return manifest, launches


class Intervals:
    def __init__(self, events):
        self.intervals = union(sorted(events))
        self.ends = [end for _, end in self.intervals]

    def duration(self, start, end):
        if start >= end:
            return 0
        total = 0
        for first, last in self.intervals[bisect_right(self.ends, start):]:
            if first >= end:
                break
            total += min(last, end) - max(first, start)
        return total


def compare(concurrent, serial):
    overlap, overlap_launches = read_capture(concurrent)
    control, control_launches = read_capture(serial)
    fields = ("model", "policy", "chunks", "peer_chunks", "prefix", "incumbent_prefixes",
              "decode_steps", "offsets", "panel_cols", "block_m", "graph_peak_reserved_bytes")
    if any(overlap[key] != control[key] for key in fields):
        raise ValueError("Pair the same serving geometry, inputs and reserved peak")
    if overlap["schedule"] != "paired_overlap" or control["schedule"] != "drain_decode_first":
        raise ValueError("Expected the concurrent and decode-first schedules")

    prefill = sorted((start, end, name) for launch, events in overlap_launches.items() if launch.startswith("append")
                     for start, end, name, *_ in events)
    active = Intervals((start, end) for start, end, _ in prefill)
    phases = expert_stage_intervals(prefill, concurrent.name)
    fc1, fc2 = (Intervals(phases[stage]) for stage in ("fc1", "fc2"))
    count = int(overlap["decode_steps"])
    for step in range(1, count):
        name = f"decode_{step}"
        previous_end = None
        for ordinal, (concurrent_row, serial_row) in enumerate(zip(overlap_launches[name], control_launches[name],
                                                                    strict=True)):
            first, last, kernel, *shape = concurrent_row
            control_first, control_last, control_kernel, *control_shape = serial_row
            if (kernel, shape) != (control_kernel, control_shape):
                raise ValueError(f"Decode kernel mismatch in wave {concurrent.name}, {step}, {ordinal}")
            if previous_end is not None and previous_end > first:
                raise ValueError(f"Expected ordered decode kernels in {concurrent.name}")
            gap = first if previous_end is None else previous_end
            yield dict(capture=concurrent.stem, model=overlap["model"], step=step, ordinal=ordinal, kernel=kernel,
                       active_ns=last-first, control_ns=control_last-control_first, between_kernel_ns=first-gap,
                       prefill_active_overlap_ns=active.duration(first,last), fc1_overlap_ns=fc1.duration(first,last),
                       fc2_overlap_ns=fc2.duration(first,last), gap_fc1_overlap_ns=fc1.duration(gap,first),
                       gap_fc2_overlap_ns=fc2.duration(gap,first))
            previous_end = last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("concurrent", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row for path in args.concurrent
            for row in compare(path, path.with_name(path.name.replace("paired_overlap", "drain_decode_first")))]
    with gzip.open(args.raw, "wt", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    by_category = defaultdict(list)
    for row in rows:
        category = ("fc1" if row["fc1_overlap_ns"] >= row["fc2_overlap_ns"] else "fc2")
        if not row["prefill_active_overlap_ns"]:
            category = "no_prefill"
        elif not (row["fc1_overlap_ns"] or row["fc2_overlap_ns"]):
            category = "other_prefill"
        by_category[row["capture"], row["model"], category].append(row)
    summed = ("active_ns", "control_ns", "between_kernel_ns", "prefill_active_overlap_ns", "fc1_overlap_ns",
              "fc2_overlap_ns", "gap_fc1_overlap_ns", "gap_fc2_overlap_ns")
    write_csv(args.output, [dict(capture=capture, model=model, category=category, kernels=len(group),
                                 **{field: sum(row[field] for row in group) for field in summed})
                            for (capture, model, category), group in sorted(by_category.items())])


if __name__ == "__main__":
    main()
