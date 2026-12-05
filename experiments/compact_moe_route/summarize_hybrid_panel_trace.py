"""Separate per-window expert operations in captured CUDA Graph replays."""

import argparse
import csv
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.summarize_hybrid_moe_trace import PROJECTIONS


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as file:
        verified = {(row["model"], row["mode"], int(row["offset"])): row
                    for row in csv.DictReader(file) if row["bitwise_equal"] == "True"}
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'hybrid-panel-graph/%'
            ORDER BY n.start
        """).fetchall()
        if not ranges:
            raise ValueError(f"No hybrid graph replay in {database}")
        for start, end, label in ranges:
            _, model, mode, offset = label.split("/")
            events = db.execute("""
                SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName = s.id WHERE k.start >= ? AND k.start < ? ORDER BY k.start
            """, (start, end)).fetchall()
            route, first, second, merge = [], [], [], []
            first_pending = False
            for begin, finish, name in events:
                if finish > end:
                    raise ValueError(f"Incomplete replay in {label}")
                if name.startswith("_route_"):
                    if first_pending:
                        raise ValueError(f"Route was not followed by FC1 in {label}")
                    route.append(finish - begin)
                    first_pending = True
                elif name in PROJECTIONS:
                    (first if first_pending else second).append(finish - begin)
                    first_pending = False
                elif name == "_combine_kernel":
                    merge.append(finish - begin)
            if not first or len(second) != len(merge) or len(first) > len(second) or first_pending:
                raise ValueError(f"Expected one FC1 and one or more FC2/combine pairs per route in {label}")
            reference = verified[model, mode, int(offset)]
            tokens, hidden = int(reference["prefill_tokens"]), int(reference["hidden_size"])
            windows = reference["window_by_layer"]
            sizes = list(map(int, windows.split("|"))) if windows else [tokens] * int(reference["decoder_layers"])
            panel = int(reference["fc2_panel"]) if reference["fc2_panel"] else hidden
            layer_panels = reference.get("panel_by_layer")
            widths = list(map(int, layer_panels.split("|"))) if layer_panels else [panel] * len(sizes)
            rows = [tokens] * int(reference["decoder_layers"])
            if reference.get("final_token_experts_only") == "True":
                rows[-1] = 1
            layer_windows = [(count + window - 1) // window for count, window in zip(rows, sizes, strict=True)]
            fc1_expected = sum(layer_windows)
            fc2_expected = sum(count * ((hidden + width - 1) // width)
                               for count, width in zip(layer_windows, widths, strict=True))
            if (len(first), len(second)) != (fc1_expected, fc2_expected):
                raise ValueError(f"Observed FC1/FC2 counts differ from the verified graph geometry in {label}")
            yield {"capture": database.stem, "model": model, "mode": mode, "offset": int(offset),
                   "route_metadata_launches": len(route), "route_metadata_kernel_ns": sum(route),
                   "fc1_launches": len(first), "fc1_kernel_ns": sum(first),
                   "fc2_launches": len(second), "fc2_kernel_ns": sum(second),
                   "combine_launches": len(merge), "combine_kernel_ns": sum(merge),
                   "combine_max_kernel_ns": max(merge),
                   "gpu_kernel_span_ns": max(event[1] for event in events) - events[0][0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    write_csv(args.output, [row for database in args.databases for row in summarize(database)])


if __name__ == "__main__":
    main()
