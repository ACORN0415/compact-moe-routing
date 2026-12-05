"""Summarize all-layer route structure and paired latency across processes."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    trace = torch.load(args.trace, weights_only=True)
    experts = trace["experts"]

    print("Captured routes; ELL slots / true assignments across all layers")
    for case, layers in trace["batches"].items():
        counts = [torch.bincount(ids.flatten(), minlength=experts) for ids, _ in layers]
        ratios = [experts * count.max().item() / ids.numel()
                  for count, (ids, _) in zip(counts, layers, strict=True)]
        occupied = [(count > 0).sum().item() for count in counts]
        print(case, f"ELL median {statistics.median(ratios):.2f}, max {max(ratios):.2f};",
              f"active experts {min(occupied)}–{max(occupied)}")

    by_run = defaultdict(dict)
    for path in args.results:
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                key = row["case"], int(row["layer"]), int(row["seed"])
                by_run[key][row["layout"]] = row

    print("\nLatency change versus int32; median of paired percentage changes")
    by_group = defaultdict(list)
    for (case, _, _), methods in by_run.items():
        base = methods["int32"]
        for layout, row in methods.items():
            if layout == "int32":
                continue
            by_group[case, layout].append([
                *(100 * (float(row[metric]) / float(base[metric]) - 1)
                  for metric in ("route_us", "prepared_us", "total_us")),
                float(row["max_abs"]), float(row["relative_l2"]),
            ])
    for (case, layout), values in sorted(by_group.items()):
        route, prepared, total, abs_error, relative_error = zip(*values, strict=True)
        print(case, layout, f"n={len(values)}:",
              f"route {statistics.median(route):+.1f}%,",
              f"prepared {statistics.median(prepared):+.1f}%,",
              f"total {statistics.median(total):+.1f}% [{min(total):+.1f}, {max(total):+.1f}],",
              f"faster {sum(value < 0 for value in total)}/{len(total)},",
              f"max abs {max(abs_error):.6g}, max relative L2 {max(relative_error):.6g}")


if __name__ == "__main__":
    main()
