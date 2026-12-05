"""Correlate layered prefill and decode graph launches with CUDA kernel intervals."""

import argparse
from collections import defaultdict
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def summarize(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        groups = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-layered/%'
            ORDER BY n.start
        """).fetchall()
        if not groups:
            raise ValueError(f"No measured layered workload in {database}")
        tables = {t[0] for t in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        api = [name for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if name in tables]
        for start, end, label in groups:
            _, model, policy, layers, mode, offset, repeat = label.split("/")
            bounds = db.execute("""
                SELECT n.start, n.end, COALESCE(n.text, s.value)
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
                WHERE n.start >= ? AND n.end <= ? AND
                      (COALESCE(n.text, s.value) LIKE 'kv-layered-prefill/%'
                       OR COALESCE(n.text, s.value) LIKE 'kv-layered-decode/%')
            """, (start, end)).fetchall()
            launch_labels = {}
            for launch_start, launch_end, child in bounds:
                for table in api:
                    launch_labels.update((corr, child) for (corr,) in db.execute(f"""
                        SELECT a.correlationId FROM {table} a JOIN StringIds s ON a.nameId = s.id
                        WHERE a.start >= ? AND a.end <= ? AND lower(s.value) LIKE '%graphlaunch%'
                    """, (launch_start, launch_end)))
            graphs = defaultdict(list)
            ignored = 0
            kernels = db.execute("""
                SELECT start, end, correlationId
                FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start >= ? AND start < ?
            """, (start, end)).fetchall()
            for first, last, corr in kernels:
                if last > end:
                    raise ValueError(f"GPU activity crossed the completed range in {label}")
                if corr in launch_labels:
                    graphs[launch_labels[corr]].append((first, last))
                else:
                    ignored += 1
            if graphs.keys() != {child for _, _, child in bounds}:
                raise ValueError(f"Missing launch or GPU kernel correlation in {label}")
            prefill = {name: intervals for name, intervals in graphs.items() if name.startswith("kv-layered-prefill/")}
            decode = {name: intervals for name, intervals in graphs.items() if name.startswith("kv-layered-decode/")}
            prefill_events = union([event for intervals in prefill.values() for event in intervals])
            decode_events = union([event for intervals in decode.values() for event in intervals])
            overlap = intersection(prefill_events, decode_events)
            if mode in ("prefill_first", "decode_first", "alternate") and overlap:
                raise ValueError(f"Serialized execution overlapped in {label}")
            yield {"capture": database.stem, "model": model, "prefill_mode": policy, "layers_per_graph": int(layers),
                   "schedule": mode, "offset": int(offset), "repeat": int(repeat), "prefill_graph_launches": len(prefill),
                   "decode_graph_launches": len(decode), "prefill_kernel_active_ns": sum(b-a for a, b in prefill_events),
                   "decode_kernel_active_ns": sum(b-a for a, b in decode_events), "overlap_ns": overlap,
                   "non_graph_kernels": ignored}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for database in args.databases for row in summarize(database)])


if __name__ == "__main__":
    main()
