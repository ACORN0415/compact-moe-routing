"""Export kernel durations from synchronized Nsight expert-pair ranges."""

import argparse
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


def trace_rows(database):
    uri = database.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) LIKE 'joint-experts/%' AND n.end IS NOT NULL
            ORDER BY n.start
        """).fetchall()
        if not ranges:
            raise ValueError(f"No expert-pair ranges in {database}")
        for start, end, label in ranges:
            _, model, split, layer, mode = label.split("/")
            launches = db.execute("""
                SELECT k.start, k.end, k.streamId, s.value
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
                WHERE k.start >= ? AND k.start < ? ORDER BY k.start
            """, (start, end)).fetchall()
            expert = [i for i, r in enumerate(launches) if "_slot_project" in r[3] or "_expert_project" in r[3]]
            if len(expert) != 2 or len({r[2] for r in launches}) != 1 or any(r[1] > end for r in launches):
                raise ValueError(f"Incomplete expert-pair trace {label}")
            first, second = expert
            combine = second + 1
            if second != first + 1 or combine >= len(launches) or "_combine_kernel" not in launches[combine][3]:
                raise ValueError(f"Unexpected expert-pair launches {label}")
            if mode not in ("virtual.eager_residual", "virtual.postadd") and len(launches) != combine + 1:
                raise ValueError(f"Unexpected kernel after combine in {label}")
            for i, (gpu_start, gpu_end, stream, name) in enumerate(launches):
                if i < first:
                    phase = "pack"
                elif i > combine:
                    phase = "postadd"
                else:
                    phase = ("fc1", "fc2", "combine")[i - first]
                yield {"model": model, "split": split, "layer": int(layer), "mode": mode,
                       "launch": i, "phase": phase, "kernel": name, "stream": stream,
                       "gpu_ns": gpu_end - gpu_start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for database in args.databases for row in trace_rows(database)])


if __name__ == "__main__":
    main()
