"""Attribute actual kernel intervals to the three handoff graphs."""

import argparse
import csv
import gzip
from pathlib import Path
import sqlite3

from experiments.compact_moe_route.summarize_indexed_scratch_trace import expert_stage_intervals
from experiments.compact_moe_route.summarize_serving_overlap import intersection, union


def validate_handoff(path, policy, kernels, streams):
    order = ("first_front", "second", "first_tail")
    front, donor, tail = (union([(begin, end) for begin, end, _ in kernels[stage]]) for stage in order)
    stream_front, stream_donor, stream_tail = (streams[stage] for stage in order)
    if len({stream[:2] for stream in streams.values()}) != 1:
        raise ValueError(f"Graphs did not use the same CUDA context in {path.name}")
    if policy == "serial":
        if stream_front != stream_donor or stream_front != stream_tail or front[0][0] < donor[-1][1]:
            raise ValueError(f"Invalid serial replay sequence in {path.name}")
    else:
        expected_tail = stream_front if policy in ("private", "private_ordered") else stream_donor
        if stream_front == stream_donor or stream_tail != expected_tail:
            raise ValueError(f"Invalid concurrent replay streams in {path.name}")
    if tail[0][0] < front[-1][1] or (policy != "private" and tail[0][0] < donor[-1][1]):
        raise ValueError(f"First tail entered before its dependency in {path.name}")
    return {
        "front_stream": stream_front[2], "donor_stream": stream_donor[2], "tail_stream": stream_tail[2],
        "front_donor_overlap_ns": intersection(front, donor), "tail_donor_overlap_ns": intersection(tail, donor),
        "donor_finish_relative_to_front_ns": donor[-1][1] - front[-1][1],
        "front_to_tail_ns": tail[0][0] - front[-1][1],
        "span_ns": max(tail[-1][1], donor[-1][1]) - min(front[0][0], donor[0][0]),
    }


def summarize(path, raw_dir):
    with path.with_suffix(".csv").open(newline="") as file:
        run, = csv.DictReader(file)
    if any(run[key] != expected for key, expected in (("profiled", "True"), ("same_shape_exact", "3"),
                                                     ("timed_reference_exact", "3"), ("profile_exact", "1"))):
        raise ValueError(f"Expected a verified profile of {path.name}")
    kernels, streams, signatures = {}, {}, {}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND COALESCE(n.text, s.value) LIKE 'kv-scratch-handoff/%'
            ORDER BY n.start
        """).fetchall()
        expected = 1 if run["policy"].startswith("joint") else 3
        if len(ranges) != expected:
            raise ValueError(f"Expected {expected} captured Graph launches in {path.name}")
        for begin, end, thread, label in ranges:
            _, model, policy, cut, offset, stage = label.split("/")
            if (model, policy, cut, offset) != (run["model"], run["policy"], run["cut"] or "-",
                                                run["offsets"].split("|")[1]) or stage in kernels:
                raise ValueError(f"Unexpected launch label {label} in {path.name}")
            records = db.execute("""
                SELECT k.start, k.end, k.deviceId, k.contextId, k.streamId, names.value, signatures.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME api
                JOIN StringIds call ON call.id = api.nameId
                JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = api.correlationId
                JOIN StringIds names ON names.id = k.shortName
                JOIN StringIds signatures ON signatures.id = k.demangledName
                WHERE api.start >= ? AND api.end <= ? AND api.globalTid = ? AND call.value LIKE 'cudaGraphLaunch%'
                ORDER BY k.start
            """, (begin, end, thread)).fetchall()
            if not records:
                raise ValueError(f"No kernel intervals for {stage} in {path.name}")
            streams[stage], = {tuple(row[2:5]) for row in records}
            kernels[stage] = [(begin, end, name) for begin, end, _, _, _, name, _ in records]
            signatures[stage] = [row[-1] for row in records]
    row = {"capture": path.stem, "model": run["model"], "policy": run["policy"], "cut": run["cut"]}
    if run["policy"].startswith("joint"):
        joint = kernels["joint"]
        row["span_ns"] = joint[-1][1] - joint[0][0]
        row["joint_stream"] = streams["joint"][2]
        packing = [(begin, end) for begin, end, name in joint if name == "_pack_routed_rows"]
        if not packing and run["policy"] == "joint":
            raise ValueError(f"Missing joint expert input packing in {path.name}")
        row["joint_pack_calls"] = len(packing)
        row["joint_pack_ns"] = sum(end - begin for begin, end in packing)
        for label, match in (
            ("concat", lambda name, signature: "CatArrayBatchedCopy" in name),
            ("concat_64bit", lambda name, signature: "CatArrayBatchedCopy" in name
             and "OpaqueType<(unsigned int)8>" in signature),
            ("stable_sort", lambda name, signature: "sort" in name.lower() and not name.startswith("_joint_route")),
            ("radix_sort", lambda name, signature: name.startswith("DeviceRadixSort")),
            ("packed_route_metadata", lambda name, signature: name == "_route_metadata"),
            ("segmented_route", lambda name, signature: name.startswith("_joint_route_")),
            ("fp16_add", lambda name, signature: "CUDAFunctor_add<c10::Half>" in signature),
            ("fp16_scalar_mul", lambda name, signature: "AUnaryFunctor<c10::Half" in signature
             and "MulFunctor<float>" in signature),
        ):
            selected = [(begin, end) for (begin, end, name), signature in zip(joint, signatures["joint"], strict=True)
                        if match(name, signature)]
            row[f"joint_{label}_calls"] = len(selected)
            row[f"joint_{label}_ns"] = sum(end - begin for begin, end in selected)
    else:
        row.update(validate_handoff(path, run["policy"], kernels, streams))
    for stage, pairs in kernels.items():
        for name, intervals in expert_stage_intervals(pairs, stage).items():
            row[f"{stage}_{name}_calls"] = len(intervals)
            row[f"{stage}_{name}_ns"] = sum(end - begin for begin, end in intervals)
        if raw_dir is not None:
            with gzip.open(raw_dir / f"{path.stem}-{stage}.csv.gz", "wt", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("start_ns", "end_ns", "device", "context", "stream", "kernel", "signature"))
                writer.writerows((begin, end, *streams[stage], name, signature)
                                 for (begin, end, name), signature in zip(pairs, signatures[stage], strict=True))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    if args.raw_dir is not None:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
    rows = [summarize(path, args.raw_dir) for path in args.traces]
    fields = dict.fromkeys(field for row in rows for field in row)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
