"""Attribute one real FIFO decode round to model and expert stages."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


LAYERS = {"granitemoe": 24, "olmoe": 16}
PROJECTIONS = {"_slot_project", "_expert_project", "grouped_gemm_direct_kernel"}


def summarize(path):
    with path.with_suffix(".csv").open(newline="") as file:
        measured, = csv.DictReader(file)
    if measured["status"] != "timed":
        raise ValueError(f"Expected a completed timed queue in {path.name}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        capture = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-queue-decode/%'
        """).fetchall()
        if len(capture) != 1:
            raise ValueError(f"Expected a single profiled round in {path.name}")
        begin, end, label = capture[0]
        events = db.execute("""
            SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id = k.shortName
            WHERE k.start >= ? AND k.end <= ? ORDER BY k.start
        """, (begin, end)).fetchall()
    _, model, plan, offset, round_index, width = label.split("/")
    if (model, plan, offset) != tuple(measured[key] for key in ("model", "queue_decode_plan", "offset")):
        raise ValueError(f"Trace and manifest disagree in {path.name}")
    names = [name for _, _, name in events]
    widths = int(width)
    expected_layer_calls = LAYERS[model] * widths
    expected_projections = 2 * (expected_layer_calls if plan in ("serial", "layerwise") else LAYERS[model])
    projections = [event for event in events if event[2] in PROJECTIONS]
    combine = [event for event in events if event[2] == "_combine_kernel"]
    attention = [event for event in events if event[2].startswith(("fmha", "flash_fwd", "_flash_fwd"))]
    if len(projections) != expected_projections or len(combine) != expected_projections // 2:
        raise ValueError(f"Unexpected expert launch count in {path.name}")
    attention_reductions = [event for event in attention if "combine" in event[2]]
    attention_calls = len(attention) - len(attention_reductions)
    if attention_calls != expected_layer_calls:
        raise ValueError(f"Unexpected independent attention launch count in {path.name}")
    for fc1, fc2, merged in zip(projections[::2], projections[1::2], combine, strict=True):
        if not fc1[0] < fc2[0] < merged[0]:
            raise ValueError(f"Unexpected stage order in {path.name}")
    row = {"capture": path.stem, "model": model, "plan": plan, "offset": int(offset),
           "round_index": int(round_index), "width": widths, "kernel_launches": len(events),
           "gpu_span_ns": events[-1][1] - events[0][0], "profiled_host_span_ns": end - begin,
           "attention_calls": attention_calls, "attention_reduction_launches": len(attention_reductions)}
    for name, stage in (("fc1", projections[::2]), ("fc2", projections[1::2]), ("combine", combine),
                        ("attention", attention)):
        row[f"{name}_launches"] = len(stage)
        row[f"{name}_kernel_ns"] = sum(last - first for first, last, _ in stage)
    counts = Counter(names)
    row["fused_pack_launches"] = counts["_pack_queue_rows"]
    row["torch_cat_launches"] = sum(count for name, count in counts.items() if name.startswith("CatArrayBatchedCopy"))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(path) for path in args.databases])


if __name__ == "__main__":
    main()
