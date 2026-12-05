"""Measure routing, expert GEMMs, and ordered combine inside mixed model requests."""

import argparse
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_serving_overlap import union


PROJECTIONS = {"grouped_gemm_direct_kernel", "_hybrid_project", "_expert_project", "_slot_project"}


def summarize(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'hybrid-moe/%'
            ORDER BY n.start
        """).fetchall()
        if not ranges:
            raise ValueError(f"No mixed model request in {database}")
        for start, end, label in ranges:
            _, mode, offset, repeat = label.split("/")
            events = db.execute("""
                SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName=s.id WHERE k.start >= ? AND k.start < ? ORDER BY k.start
            """, (start, end)).fetchall()
            if any(last > end for _, last, _ in events):
                raise ValueError(f"Expected completed GPU work in {label}")
            durations = [(name, last - first) for first, last, name in events]
            routing = [ns for name, ns in durations if name.startswith(("DeviceRadixSort", "_route_"))]
            projects = [ns for name, ns in durations if name in PROJECTIONS]
            merge = [ns for name, ns in durations if name == "_combine_kernel"]
            packs = [ns for name, ns in durations if name.startswith("CatArrayBatchedCopy")]
            if not merge or len(projects) != 2 * len(merge):
                raise ValueError(f"Expected FC1 and FC2 followed by combine in {label}")
            active = sum(last - first for first, last in union([(a, b) for a, b, _ in events]))
            yield {"capture": database.stem, "mode": mode, "offset": int(offset), "repeat": int(repeat),
                   "all_kernel_launches": len(events), "gpu_kernel_active_ns": active,
                   "routing_launches": len(routing), "routing_kernel_ns": sum(routing),
                   "packing_launches": len(packs), "packing_kernel_ns": sum(packs),
                   "fc1_launches": len(projects[::2]), "fc1_kernel_ns": sum(projects[::2]),
                   "fc2_launches": len(projects[1::2]), "fc2_kernel_ns": sum(projects[1::2]),
                   "combine_launches": len(merge), "combine_kernel_ns": sum(merge)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for database in args.databases for row in summarize(database)])


if __name__ == "__main__":
    main()
