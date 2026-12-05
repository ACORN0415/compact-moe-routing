"""Summarize exact-output workspace comparisons under an optional memory cap."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--cap-bytes", type=int)
    args = parser.parse_args()
    rows = defaultdict(list)
    with args.results.open(newline="") as file:
        for record in csv.DictReader(file):
            rows[int(record["tokens"]), record["method"]].append(record)

    print("tokens, method, cases, median_gpu_us, max_peak_bytes, waves, under_cap")
    for (tokens, method), records in sorted(rows.items()):
        peak = max(int(row["memory_bytes"]) for row in records)
        latency = median(float(row["gpu_us"]) for row in records)
        print(f"{tokens}, {method}, {len(records)}, {latency:.2f}, {peak}, {records[0]['waves']}, "
              f"{peak <= args.cap_bytes if args.cap_bytes is not None else ''}")


if __name__ == "__main__":
    main()
