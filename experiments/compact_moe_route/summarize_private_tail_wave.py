"""Extract Graph stages and penultimate expert kernel records from Nsight Systems."""

import argparse
import csv
from math import ceil
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


def union(intervals):
    merged = []
    for begin, end in sorted(intervals):
        if merged and begin <= merged[-1][1]:
            earlier, previous = merged[-1]
            merged[-1] = earlier, max(previous, end)
        else:
            merged.append((begin, end))
    return merged


def intersection(first, second):
    total = 0
    left = right = 0
    while left < len(first) and right < len(second):
        a, b = first[left]
        c, d = second[right]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            left += 1
        else:
            right += 1
    return total


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as input_csv:
        verified = {(row["scenario"], row["policy"], row["offset"], row["order"], row["repeat"]): row
                    for row in csv.DictReader(input_csv) if row["exact"] == "True"}
    if not verified:
        raise ValueError(f"No verified execution CSV beside {database}")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, n.globalTid, coalesce(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND coalesce(n.text, s.value) LIKE 'tail-%'
            ORDER BY n.start
        """).fetchall()
        outer = [r for r in ranges if r[-1].startswith("tail-wave/")]
        stages = [r for r in ranges if r[-1].startswith("tail-stage/")]
        if len(outer) != len(verified) or len(stages) != 6 * len(outer):
            raise ValueError(f"Incomplete Graph replay markers in {database}")
        for begin, end, thread, tag in outer:
            _, scenario, policy, offset, order, repeat = tag.split("/")
            source = verified[scenario, policy, offset, order, repeat]
            panel = int(source["panel_cols"])
            hidden = 1024 if scenario.startswith("granite_") else 1536 if scenario.startswith("granite31_") else 2048
            captured = {}
            for start, stop, owner, label in stages:
                if not (owner == thread and begin <= start <= stop <= end):
                    continue
                correlations = db.execute("""
                    SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                    JOIN StringIds s ON r.nameId = s.id
                    WHERE r.start >= ? AND r.end <= ? AND r.globalTid = ? AND s.value LIKE 'cudaGraphLaunch%'
                """, (start, stop, owner)).fetchall()
                if len(correlations) != 1:
                    raise ValueError(f"Expected one Graph launch in {tag} {label}")
                kernels = db.execute("""
                    SELECT k.start, k.end, k.streamId, s.value, k.gridX, k.gridY, k.gridZ, k.registersPerThread,
                           coalesce(k.contextId, 0), coalesce(k.greenContextId, 0)
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
                    WHERE k.correlationId = ? ORDER BY k.start
                """, correlations[0]).fetchall()
                if not kernels or len({k[2] for k in kernels}) != 1:
                    raise ValueError(f"Expected one GPU stream in {tag} {label}")
                captured[label.removeprefix("tail-stage/")] = kernels
            if len(captured) != 6:
                raise ValueError(f"Expected all six GPU stages at {tag}")
            expert = captured["prefill_expert"]
            projections = [i for i, k in enumerate(expert) if k[3] == "grouped_gemm_direct_kernel"]
            combines = [i for i, k in enumerate(expert) if k[3] == "_combine_kernel"]
            if len(projections) != 1 + ceil(hidden / panel) or len(combines) != len(projections) - 1:
                raise ValueError(f"Profile differs from the reported panel geometry at {tag}")
            first = projections[0]
            phases = {
                "metadata": list(range(first)),
                "fc1": [first], "fc2": projections[1:],
                "combine": combines, "return": [i for i, k in enumerate(expert) if k[3] == "_return_loan"],
            }
            label = {index: phase for phase, indices in phases.items() for index in indices}
            identity = dict(profile=database.stem, scenario=scenario, policy=policy, offset=offset,
                            order=order, repeat=repeat, panel_cols=panel)
            raw = [dict(**identity, ordinal=i, phase=label.get(i, "other"), begin_ns=k[0], end_ns=k[1],
                        stream=k[2], kernel=k[3], grid_x=k[4], grid_y=k[5], grid_z=k[6], registers=k[7],
                        context_id=k[8], green_context_id=k[9])
                   for i, k in enumerate(expert)]

            def active(kernels):
                return union((k[0], k[1]) for k in kernels)

            stage_rows = []
            for stage, kernels in captured.items():
                intervals = active(kernels)
                stage_rows.append(dict(**identity, stage=stage, kernel_count=len(kernels),
                                       kernel_start_ns=intervals[0][0], kernel_end_ns=intervals[-1][1],
                                       context_ids="|".join(map(str, sorted({k[8] for k in kernels}))),
                                       green_context_ids="|".join(map(str, sorted({k[9] for k in kernels}))),
                                       sum_kernel_ns=sum(k[1]-k[0] for k in kernels),
                                       active_ns=sum(b-a for a,b in intervals),
                                       overlaps_prefill_expert_ns=intersection(intervals, active(expert)),
                                       **{f"expert_{name}_ns": sum(expert[i][1]-expert[i][0] for i in indices)
                                          if stage == "prefill_expert" else ""
                                          for name, indices in phases.items()}))
            yield raw, stage_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage_output", type=Path)
    parser.add_argument("kernel_output", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    kernels, stages = [], []
    for database in args.databases:
        for kernel_rows, stage_rows in summarize(database):
            kernels.extend(kernel_rows)
            stages.extend(stage_rows)
    write_csv(args.stage_output, stages)
    write_csv(args.kernel_output, kernels)


if __name__ == "__main__":
    main()
