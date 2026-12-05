"""Extract verified suffix prefill expert stages from a single Graph replay."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals


def summarize(path):
    with path.with_suffix(".csv").open(newline="") as file:
        checked, = csv.DictReader(file)
    if checked["captured_final_suffix_and_decode_exact"] != "3" or checked["profiled"] != "True":
        raise ValueError(f"Expected a verified profiled suffix run in {path.name}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        (begin, end, label), = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-suffix-prefill/%'
        """).fetchall()
        kernels = db.execute("""
            SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id = k.shortName
            WHERE k.start >= ? AND k.end <= ? ORDER BY k.start
        """, (begin, end)).fetchall()
    _, model, policy, prefix, suffix, offset = label.split("/")
    if (model, policy, prefix, suffix) != tuple(checked[key] for key in ("model", "policy", "prefix", "suffix")):
        raise ValueError(f"Capture and run manifest disagree in {path.name}")
    if offset != checked["offsets"].split("|")[1]:
        raise ValueError(f"Capture and input manifest disagree in {path.name}")
    stages = expert_stage_intervals(kernels, path.name)
    if len(stages["fc1"]) != len(stages["route_metadata"]) or len(stages["fc2"]) != len(stages["combine"]):
        raise ValueError(f"Capture has incomplete expert stage pairs in {path.name}")
    result = {"capture": path.stem, "model": model, "policy": policy, "prefix": prefix, "suffix": suffix, "offset": offset,
              "gpu_span_ns": kernels[-1][1] - kernels[0][0]}
    for name, intervals in stages.items():
        if name == "indexed_kv_write":
            continue
        result[f"{name}_launches"] = len(intervals)
        result[f"{name}_kernel_ns"] = sum(end - start for start, end in intervals)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(path) for path in args.inputs])


if __name__ == "__main__":
    main()
