"""Aggregate CUDA kernels launched inside each model combine NVTX range."""

import argparse
import csv
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import median


def rows(database):
    with sqlite3.connect(database) as connection:
        requests = connection.execute("""
            SELECT text, start, end FROM NVTX_EVENTS
            WHERE text LIKE '%/prefill' ORDER BY start
        """).fetchall()
        repeats = Counter()
        for label, start, end in requests:
            durations = [item[0] for item in connection.execute("""
                SELECT (k.end - k.start) / 1000.0
                FROM NVTX_EVENTS sub
                JOIN CUPTI_ACTIVITY_KIND_RUNTIME a
                    ON a.globalTid = sub.globalTid AND a.start BETWEEN sub.start AND sub.end
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = a.correlationId
                WHERE sub.text = 'route_combine' AND sub.start BETWEEN ? AND ?
            """, (start, end))]
            if not durations:
                raise ValueError(f"No combine kernels under {label} in {database}")
            yield {
                "capture": database.stem, "nvtx_range": label, "repeat": repeats[label],
                "gpu_kernels": len(durations), "sum_us": sum(durations),
                "median_us": median(durations), "min_us": min(durations), "max_us": max(durations),
            }
            repeats[label] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sqlite", nargs="+", type=Path)
    args = parser.parse_args()
    output = [row for database in args.sqlite for row in rows(database)]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
