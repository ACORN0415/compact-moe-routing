"""Measure real kernel overlap between producer upper and follower lower layer bands."""

import argparse
import csv
import gzip
from pathlib import Path
import sqlite3


SUBMISSION_ORDER = ("producer_lower", "producer_upper", "follower_lower",
                    "follower_upper", "follower_head", "producer_head")


def active_intervals(rows):
    merged = []
    for start, end, _ in rows:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def intersect_ns(left, right):
    a = b = total = 0
    while a < len(left) and b < len(right):
        first, second = left[a], right[b]
        total += max(0, min(first[1], second[1]) - max(first[0], second[0]))
        if first[1] < second[1]:
            a += 1
        else:
            b += 1
    return total


def active_ns(intervals):
    return sum(end - start for start, end in intervals)


def measure(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end IS NOT NULL AND coalesce(n.text,s.value) LIKE 'prefix-wave/%'
            ORDER BY n.start
        """).fetchall()
        if not ranges:
            raise ValueError(f"No prefix wave was profiled in {path}")
        waves, detail = [], []
        for index, (start, end, thread, label) in enumerate(ranges):
            _, model, prefix, suffix, cut, scenario, mode = label.split("/")
            launches = db.execute("""
                SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON s.id=r.nameId
                WHERE r.start>=? AND r.end<=? AND r.globalTid=? AND s.value LIKE 'cudaGraphLaunch%'
                ORDER BY r.start
            """, (start, end, thread)).fetchall()
            if len(launches) != len(SUBMISSION_ORDER):
                raise ValueError(f"Expected six Graph launches in wave {index} of {path}")
            kernel_rows = {}
            for role, launch in zip(SUBMISSION_ORDER, launches, strict=True):
                kernel_rows[role] = db.execute("""
                    SELECT k.start,k.end,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k
                    WHERE k.correlationId=? ORDER BY k.start,k.end
                """, launch).fetchall()
            a = {row[2] for role, rows in kernel_rows.items() if role.startswith("producer") for row in rows}
            b = {row[2] for role, rows in kernel_rows.items() if role.startswith("follower") for row in rows}
            if len(a) != 1 or len(b) != 1 or a == b or not all(kernel_rows.values()):
                raise ValueError(f"Expected populated Graphs on two distinct GPU streams in {path}")
            identity = dict(profile=path.stem, wave=index, model=model, mode=mode, prefix=prefix,
                            suffix=suffix, cut=cut, prompt_buffer=scenario)
            intervals = {role: active_intervals(rows) for role, rows in kernel_rows.items()}
            upper = intervals["producer_upper"]
            lower = intervals["follower_lower"]
            producer_end = upper[-1][1]
            overlap = intersect_ns(upper, lower)
            if mode != "layer_ready" and (overlap or lower[0][0] < producer_end):
                raise ValueError(f"Whole-prefix barrier released the follower too early in {path}")
            if kernel_rows["follower_upper"][0][0] < producer_end:
                raise ValueError(f"The follower upper Graph accessed unpublished KV in {path}")
            waves.append(dict(**identity, active_kernel_overlap_ns=overlap,
                              follower_lower_first_kernel_minus_producer_upper_end_ns=lower[0][0] - producer_end,
                              producer_upper_active_ns=active_ns(upper), follower_lower_active_ns=active_ns(lower),
                              gpu_kernel_wave_span_ns=max(v[-1][1] for v in intervals.values())
                              - min(v[0][0] for v in intervals.values())))
            for role, rows in kernel_rows.items():
                for kernel_start, kernel_end, stream in rows:
                    detail.append(dict(**identity, role=role, stream=stream,
                                       kernel_start_ns=kernel_start, kernel_end_ns=kernel_end))
    return waves, detail


def write(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("database", type=Path, nargs="+")
    args = parser.parse_args()
    derived = [measure(db) for db in args.database]
    write(args.summary, [r for waves, _ in derived for r in waves])
    write(args.kernels, [r for _, kernels in derived for r in kernels])


if __name__ == "__main__":
    main()
