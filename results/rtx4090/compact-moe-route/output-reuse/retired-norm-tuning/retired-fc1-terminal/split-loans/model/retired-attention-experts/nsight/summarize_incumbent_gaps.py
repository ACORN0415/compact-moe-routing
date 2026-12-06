"""Classify overlaps between decode-kernel gaps and prefill kernels in held captures."""

import argparse
import csv
import gzip
from pathlib import Path


def intersect(first, second):
    i = j = total = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def profile(path):
    with gzip.open(path, "rt", newline="") as file:
        rows = list(csv.DictReader(file))
    decode = [(int(r["start_ns"]), int(r["end_ns"])) for r in rows if r["role"] != "prefill"]
    gaps = [(left[1], right[0]) for left, right in zip(decode, decode[1:]) if left[1] < right[0]]
    phases = dict(fc1=[], fc2=[], other=[])
    first_projection = False
    for row in rows:
        if row["role"] != "prefill":
            continue
        symbol = row["symbol"]
        if symbol == "_joint_route_maps":
            first_projection = True
        phase = "other"
        if symbol == "grouped_gemm_direct_kernel":
            phase = "fc1" if first_projection else "fc2"
            first_projection = False
        phases[phase].append((int(row["start_ns"]), int(row["end_ns"])))
    case = path.parent.name
    mode = path.name.removeprefix(case+"-").removesuffix("-kernels.csv.gz")
    return dict(case=case, mode=mode, decode_span_ns=decode[-1][1]-decode[0][0],
                decode_active_ns=sum(b-a for a, b in decode),
                **{f"decode_idle_during_{name}_ns": intersect(times, gaps) for name, times in phases.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [profile(path) for path in sorted(args.root.glob("*/*-kernels.csv.gz"))]
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
