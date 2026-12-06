"""Attribute prefill Graph kernels to sorting, routing, experts and the residual."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import sqlite3


SORT = "sort_expert_signatures"
ROUTE = "_route_small"
GEMM = "grouped_gemm_direct_kernel"
COMBINE = "_combine_kernel"
RESIDUAL = "_write_residual"


def observations(database):
    with database.with_suffix(".csv").open(newline="") as source:
        rows = {(r["model"], r["offset"], r["method"], r["repeat"]): r for r in csv.DictReader(source)}
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        ranges = db.execute("""
            SELECT start, end, globalTid, coalesce(n.text, s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND coalesce(n.text, s.value) LIKE 'affinity-model/%'
            ORDER BY n.start
        """)
        seen = set()
        for start, stop, thread, label in ranges:
            _, model, offset, method, repeat = label.split("/")
            key = model, offset, method, repeat
            expected = rows[key]
            if key in seen or expected["exact"] != "1":
                raise ValueError(f"Expected a unique verified model result for {label}")
            seen.add(key)
            calls = db.execute("""
                SELECT correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON s.id = r.nameId
                WHERE r.start >= ? AND r.end <= ? AND r.globalTid = ? AND s.value LIKE 'cudaGraphLaunch%'
            """, (start, stop, thread)).fetchall()
            if len(calls) != 1:
                raise ValueError(f"Expected one Graph replay for {label}")
            kernels = db.execute("""
                SELECT k.start AS start_ns, k.end AS end_ns, k.streamId AS stream, s.value AS kernel,
                       k.gridX AS grid_x, k.gridY AS grid_y, k.blockX AS block_x, k.blockY AS block_y
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
                WHERE k.correlationId = ? ORDER BY k.start
            """, calls[0]).fetchall()
            if not kernels or len({row["stream"] for row in kernels}) != 1:
                raise ValueError(f"Expected one GPU stream for {label}")
            phases = defaultdict(list)
            use_next_as_fc1 = False
            for item in kernels:
                name = item["kernel"]
                if name == ROUTE:
                    phase, use_next_as_fc1 = "route", True
                elif name == GEMM:
                    phase, use_next_as_fc1 = ("fc1" if use_next_as_fc1 else "fc2"), False
                else:
                    phase = {SORT: "sort", COMBINE: "combine", RESIDUAL: "residual"}.get(name, "other")
                phases[phase].append(item)
            layers = int(expected["layers"])
            counts = Counter({p:len(t) for p,t in phases.items()})
            if (not counts["fc1"] or counts["fc1"] != counts["route"] or counts["fc2"] != counts["combine"]
                    or counts["sort"] != (layers if method == "affinity" else 0)
                    or counts["residual"] != (0 if method == "retired_prefix" else layers)):
                raise ValueError(f"Unexpected expert stage counts for {label}")
            identity = dict(model=model, offset=offset, method=method, repeat=repeat)
            total = kernels[-1]["end_ns"] - kernels[0]["start_ns"]
            for phase, items in phases.items():
                summary = dict(**identity, phase=phase, calls=len(items), span_ns=total,
                               sum_kernel_ns=sum(k["end_ns"]-k["start_ns"] for k in items))
                yield summary, [dict(**identity, phase=phase, **dict(k)) for k in items]
        if seen != rows.keys():
            raise ValueError(f"Missing profile observations in {database}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phases", type=Path)
    cli.add_argument("kernels", type=Path)
    cli.add_argument("databases", type=Path, nargs="+")
    args = cli.parse_args()
    data = [observation for db in args.databases for observation in observations(db)]
    collection = ([x[0] for x in data], [row for _, kernels in data for row in kernels])
    for path, rows in zip((args.phases, args.kernels), collection, strict=True):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
