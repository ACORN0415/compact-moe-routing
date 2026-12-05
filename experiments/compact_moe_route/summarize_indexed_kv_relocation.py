"""Summarize a verified incumbent KV move and identify its GPU copy mechanism."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as file:
        (reference,) = csv.DictReader(file)
    if reference["status"] != "ok" or reference["live_kv_unchanged"] != "True":
        raise ValueError(f"Unverified relocation in {database.name}")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-indexed-relocation/%'
        """).fetchall()
        if len(ranges) != 1:
            raise ValueError(f"Expected one relocation range in {database.name}")
        begin, end, label = ranges[0]
        _, model, wave_id = label.split("/")
        wave = int(wave_id)
        names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        kernels, copies = [], []
        if "CUPTI_ACTIVITY_KIND_KERNEL" in names:
            kernels = db.execute("""
                SELECT a.start, a.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL a
                JOIN StringIds s ON a.shortName = s.id WHERE a.start >= ? AND a.start < ?
            """, (begin, end)).fetchall()
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in names:
            copies = db.execute("""
                SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE start >= ? AND start < ?
            """, (begin, end)).fetchall()
    events = kernels + copies
    size = int(reference["kv_relocation_each_bytes"].split("|")[wave])
    if size <= 0 or model != reference["model"] or not events or any(event[1] > end for event in events):
        raise ValueError(f"Invalid relocation in {database.name}")
    return {"capture": database.stem, "model": model, "offset": int(reference["offset"]), "wave": wave,
            "whole_slab_copy": reference["copy_whole_kv"], "relocated_bytes": size,
            "copy_event_ms": float(reference["kv_relocation_gpu_each_ms"].split("|")[wave]),
            "copy_wall_ms": float(reference["kv_relocation_wall_each_ms"].split("|")[wave]),
            "kernel_count": len(kernels), "kernel_names": "|".join(sorted({event[2] for event in kernels})),
            "memcpy_count": len(copies), "memcpy_bytes": sum(event[2] for event in copies),
            "memcpy_kinds": "|".join(map(str, sorted({event[3] for event in copies}))),
            "gpu_span_ns": max(event[1] for event in events) - min(event[0] for event in events)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [summarize(database) for database in args.databases])


if __name__ == "__main__":
    main()
