"""Check overlap and the actual donor-layer fence in a peer workspace trace."""

import argparse
import csv
import gzip
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def summarize(path, raw_dir=None):
    with path.with_suffix(".csv").open(newline="") as file:
        (run,) = csv.DictReader(file)
    if run["profiled"] != "True" or any(run[key] != "3" for key in
                                       ("same_shape_exact", "midpoint_exact", "timed_reference_exact")):
        raise ValueError(f"Unverified peer wavefront in {path.name}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        regions = db.execute("""
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-peer-wavefront/%'
            ORDER BY n.start
        """).fetchall()
        if len(regions) != 3:
            raise ValueError(f"Expected the three verified Graph launches in {path.name}")
        intervals, kernels, stream = {}, {}, {}
        for begin, end, thread, label in regions:
            _, model, policy, order, cut, offset, phase = label.split("/")
            if (model, policy, order, cut, offset) != (run["model"], run["policy"], run["order"], run["cut"],
                                                       run["offsets"].split("|")[1]) or phase in kernels:
                raise ValueError(f"Unexpected phase label {label} in {path.name}")
            rows = db.execute("""
                SELECT k.start, k.end, k.deviceId, k.contextId, k.streamId, names.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME api
                JOIN StringIds call ON call.id = api.nameId
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = api.correlationId
                JOIN StringIds names ON names.id = k.shortName
                WHERE api.start >= ? AND api.end <= ? AND api.globalTid = ? AND call.value LIKE 'cudaGraphLaunch%'
                ORDER BY k.start
            """, (begin, end, thread)).fetchall()
            if not rows:
                raise ValueError(f"No CUDA kernels for {phase} in {path.name}")
            stream[phase], = {tuple(row[2:5]) for row in rows}
            intervals[phase] = union([(a, b) for a, b, *_ in rows])
            kernels[phase] = [(a, b, name) for a, b, *_, name in rows]
    a, early, late = (intervals[name] for name in ("borrower", "peer_early", "peer_late"))
    sa, sb, sc = (stream[name] for name in ("borrower", "peer_early", "peer_late"))
    shared = run.get("shared_serial_pool") == "True"
    if shared:
        if run["order"] != "serial" or sa != sb or sb != sc:
            raise ValueError(f"Expected one serial stream in {path.name}")
    elif sa[:2] != sb[:2] or sa == sb or sb != sc:
        raise ValueError(f"Expected two distinct streams on a single GPU in {path.name}")
    overlap_early, overlap_late = intersection(a, early), intersection(a, late)
    if (run["order"] != "unfenced" and late[0][0] < a[-1][1]
            or run["order"] == "serial" and early[0][0] < a[-1][1]):
        raise ValueError(f"Donor ran through its promised fence in {path.name}")
    row = {
        "capture": path.stem, "model": run["model"], "policy": run["policy"], "order": run["order"],
        "cut": run["cut"], "borrower_stream": sa[2], "peer_stream": sb[2], "early_overlap_ns": overlap_early,
        "panel_placement": run.get("panel_placement"), "activation_placement": run.get("activation_placement"),
        "shared_serial_pool": shared,
        "late_overlap_ns": overlap_late, "peer_idle_ns": late[0][0] - early[-1][1],
        "span_ns": max(a[-1][1], late[-1][1]) - min(a[0][0], early[0][0]),
    }
    for phase, values in kernels.items():
        for name, spans in expert_stage_intervals(values, phase).items():
            if name != "indexed_kv_write":
                row[f"{phase}_{name}_calls"] = len(spans)
                row[f"{phase}_{name}_ns"] = sum(end - begin for begin, end in spans)
        if raw_dir is not None:
            with gzip.open(raw_dir / f"{path.stem}-{phase}.csv.gz", "wt", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("start_ns", "end_ns", "device", "context", "stream", "kernel"))
                writer.writerows((begin, end, *stream[phase], name) for begin, end, name in values)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
    rows = [summarize(path, raw_dir=args.raw_dir) for path in args.traces]
    fields = dict.fromkeys(field for row in rows for field in row)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
