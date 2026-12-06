"""Summarize two-stream prefill and incumbent decode from Nsight Systems exports."""

import argparse
from collections import namedtuple
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import sqlite3


Kernel = namedtuple("Kernel", "symbol start_ns end_ns stream grid_x grid_y grid_z")
ROUTE_KERNELS = {"_joint_route_histogram", "_joint_route_prefix", "_joint_route_maps"}


def duration(rows):
    return sum(row.end_ns - row.start_ns for row in rows)


def overlap(first, second):
    i = j = total = 0
    while i < len(first) and j < len(second):
        a, b = first[i], second[j]
        total += max(0, min(a.end_ns, b.end_ns) - max(a.start_ns, b.start_ns))
        if a.end_ns < b.end_ns:
            i += 1
        else:
            j += 1
    return total


def timeline(path):
    with path.with_suffix(".csv").open(newline="") as source:
        observations = {row["address"]: row for row in csv.DictReader(source)}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        (begin, end, thread, label), = db.execute("""
            SELECT n.start, n.end, n.globalTid, coalesce(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end IS NOT NULL AND coalesce(n.text,s.value) LIKE 'output-workspace/%/validation/%'
        """).fetchall()
        _, model, _, tokens, _, _, mode, _, _, layers = label.split("/")
        obs = observations["1"]
        if (obs["model"], obs["mode"], obs["profiled"]) != (model, mode, "True"):
            raise ValueError(f"Timing row and captured range disagree for {path}")
        launches = db.execute("""
            SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId
            WHERE r.start>=? AND r.end<=? AND r.globalTid=? AND s.value LIKE 'cudaGraphLaunch%'
            ORDER BY r.start
        """, (begin, end, thread)).fetchall()
        if len(launches) != 1 + int(obs["incumbent_decode_steps"]):
            raise ValueError(f"Expected one prefill and all decode graphs in {path}")
        groups = []
        for launch in launches:
            rows = db.execute("""
                SELECT n.value,k.start,k.end,k.streamId,k.gridX,k.gridY,k.gridZ
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.shortName
                WHERE k.correlationId=? ORDER BY k.start,k.end
            """, launch)
            groups.append([Kernel(*row) for row in rows])
    prefill, *decodes = groups
    decode = [row for group in decodes for row in group]
    prefill_streams = {row.stream for row in prefill}
    decode_streams = {row.stream for row in decode}
    if len(prefill_streams) != 1 or len(decode_streams) != 1 or prefill_streams & decode_streams:
        raise ValueError(f"Expected distinct prefill and decode streams in {path}")
    for group in (prefill, decode):
        if any(a.end_ns > b.start_ns for a, b in zip(group, group[1:])):
            raise ValueError(f"Unexpected within-stream overlap in {path}")
    stages = dict(route=[], fc1=[], fc2=[], combine=[])
    needs_fc1 = False
    for row in prefill:
        if row.symbol in ROUTE_KERNELS:
            stages["route"].append(row)
            needs_fc1 |= row.symbol == "_joint_route_maps"
        elif row.symbol == "grouped_gemm_direct_kernel":
            stages["fc1" if needs_fc1 else "fc2"].append(row)
            needs_fc1 = False
        elif row.symbol == "_combine_kernel":
            stages["combine"].append(row)
    for stage in ("fc1", "fc2", "combine"):
        if len(stages[stage]) != int(layers) * int(obs[f"{stage}_launches_per_layer"]):
            raise ValueError(f"Unexpected {stage} launch count in {path}")
    signature = sha256(repr([(row.symbol, *row[4:]) for row in decode]).encode()).hexdigest()
    result = dict(model=model, tokens=tokens, offset=obs["offset"], mode=mode,
                  prefill_kernel_calls=len(prefill), prefill_active_ns=duration(prefill),
                  prefill_kernel_span_ns=prefill[-1].end_ns-prefill[0].start_ns,
                  decode_kernel_calls=len(decode), decode_active_ns=duration(decode),
                  decode_kernel_span_ns=decode[-1].end_ns-decode[0].start_ns,
                  decode_launch_signature=signature, overlap_ns=overlap(prefill, decode))
    for stage, rows in stages.items():
        result.update({f"{stage}_calls": len(rows), f"{stage}_active_ns": duration(rows),
                       f"{stage}_overlap_ns": overlap(rows, decode)})
    kernels = [dict(role=role, **row._asdict())
               for role, group in zip(["prefill", *(f"decode_{i}" for i in range(1, len(groups)))],
                                      groups, strict=True)
               for row in group]
    return result, kernels


def save(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as destination:
        writer = csv.DictWriter(destination, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("profiles", type=Path, nargs="+")
    args = parser.parse_args()
    summaries, signatures = [], {}
    for profile in args.profiles:
        result, kernels = timeline(profile)
        key = (result["model"], result["tokens"], result["offset"])
        signature = signatures.setdefault(key, result["decode_launch_signature"])
        if signature != result["decode_launch_signature"]:
            raise ValueError(f"Incumbent graph launches differ within {key}")
        summaries.append(result)
        save(args.output / f"{profile.stem}-kernels.csv.gz", kernels)
    save(args.output / "summary.csv", summaries)


if __name__ == "__main__":
    main()
