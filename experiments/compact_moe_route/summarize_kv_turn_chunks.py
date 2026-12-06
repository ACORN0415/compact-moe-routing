"""Extract expert kernel spans from verified chunk and incumbent Graph replays."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals


def summarize(path):
    with path.with_suffix(".csv").open(newline="") as file:
        (run,) = csv.DictReader(file)
    if run["graph_replay_exact"] != "3" or run["profiled"] != "True":
        raise ValueError(f"Expected a verified profiled turn in {path.name}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-turn-chunk/%'
            ORDER BY n.start
        """).fetchall()
        if len(ranges) != len(run["chunks"].split("|")) + 1:
            raise ValueError(f"Expected one range per append chunk and incumbent in {path.name}")
        for begin, end, label in ranges:
            _, model, policy, offset, stage = label.split("/")
            if (model, policy, offset) != (run["model"], run["policy"], run["offsets"].split("|")[1]):
                raise ValueError(f"Profile label does not match its manifest in {path.name}")
            events = db.execute("""
                SELECT k.start, k.end, s.value
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
                WHERE k.start >= ? AND k.start < ? ORDER BY k.start
            """, (begin, end)).fetchall()
            if not events or any(stop > end for _, stop, _ in events):
                raise ValueError(f"Stage {stage} has incomplete GPU work in {path.name}")
            row = {"capture": path.stem, "model": model, "policy": policy, "offset": offset, "stage": stage,
                   "gpu_span_ns": max(stop for _, stop, _ in events) - events[0][0]}
            stages = expert_stage_intervals(events, label)
            if stage == "first_chunk_ready_ms" and len(stages["fc1"]) != int(run["chunk_0_fc1_calls"]):
                raise ValueError(f"First-chunk FC1 coverage disagrees with the launch plan in {path.name}")
            for name in ("route_metadata", "fc1", "fc2", "combine"):
                row[f"{name}_launches"] = len(stages[name])
                row[f"{name}_kernel_ns"] = sum(stop - start for start, stop in stages[name])
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for path in args.databases for row in summarize(path)])


if __name__ == "__main__":
    main()
