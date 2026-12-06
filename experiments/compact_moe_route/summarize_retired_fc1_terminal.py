"""Extract FC1, FC2, and ordered-combine device time from retired-FC1 replay profiles."""

import argparse
from collections import Counter
import csv
import gzip
from math import ceil
from pathlib import Path
import sqlite3


def phase_order(row, hidden):
    widths = [int(v) for v in row["column_panel_widths"].split("|")]
    terminals = row["terminal_geometry"].split("|")
    phases = []
    for width, terminal in zip(widths, terminals, strict=True):
        phases.append("fc1")
        if terminal == "-" or row["arm"] not in ("retired", "disjoint"):
            phases.extend(("fc2", "combine") * ceil(hidden / width))
        else:
            column, _width, stops = terminal.split(":")
            phases.extend(("fc2", "combine") * (int(column) // width))
            phases.extend(("fc2",) * len(stops.split("/")))
            phases.append("combine")
    counts = Counter(phases)
    if counts["fc2"] != int(row["fc2_calls"]) or counts["combine"] != int(row["combine_calls"]):
        raise ValueError("Geometry disagrees with the recorded calls")
    return phases


def classify(path, hidden):
    with path.with_suffix(".csv").open(newline="") as source:
        replays = list(csv.DictReader(source))
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end IS NOT NULL AND coalesce(n.text,s.value) LIKE 'retired-fc1/%'
            ORDER BY n.start
        """).fetchall()
        result, detail = [], []
        for replay, (start, end, thread, label) in zip(replays, ranges, strict=True):
            _, family, tokens, layer, address, arm = label.split("/")
            if (family, tokens, layer, arm) != tuple(replay[k] for k in ("model", "tokens", "layer", "arm")):
                raise ValueError(f"Profile and timing CSV disagree in {path}")
            launches = db.execute("""
                SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                WHERE r.start>=? AND r.end<=? AND r.globalTid=? AND s.value LIKE 'cudaGraphLaunch%'
            """, (start, end, thread)).fetchall()
            if len(launches) != 1:
                raise ValueError(f"Use one Graph replay per profile observation in {path}")
            kernels = db.execute("""
                SELECT n.value,k.start,k.end,k.gridX,k.gridY,k.gridZ
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.shortName
                WHERE k.correlationId=? ORDER BY k.start,k.end
            """, launches[0]).fetchall()
            remaining = iter(phase_order(replay, hidden))
            counts, times = Counter(), Counter()
            identity = dict(profile=path.stem, model=family, tokens=tokens, layer=layer, arm=arm,
                            address=address, offset=replay["offset"])
            for symbol, begin, finish, x, y, z in kernels:
                if symbol.startswith("grouped_gemm_direct_kernel"):
                    phase = next(remaining)
                    if phase not in ("fc1", "fc2"):
                        raise ValueError(f"Unexpected projection order in {path}")
                elif symbol == "_combine_kernel":
                    phase = next(remaining)
                    if phase != "combine":
                        raise ValueError(f"Unexpected combine order in {path}")
                elif symbol.startswith("_joint_route_"):
                    phase = "prepare"
                else:
                    phase = "other"
                counts[phase] += 1
                times[phase] += finish - begin
                detail.append(dict(**identity, phase=phase, symbol=symbol, start_ns=begin,
                                   end_ns=finish, grid_x=x, grid_y=y, grid_z=z))
            if next(remaining, None) is not None:
                raise ValueError(f"Missing projection or combine kernels in {path}")
            result.extend(dict(**identity, phase=phase, calls=counts[phase], summed_ns=times[phase])
                          for phase in ("prepare", "fc1", "fc2", "combine", "other"))
    return result, detail


def save(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("profiles", nargs="+", help="One or more HIDDEN=PROFILE.sqlite pairs")
    args = parser.parse_args()
    grouped = []
    for pair in args.profiles:
        hidden, name = pair.split("=", 1)
        grouped.append(classify(Path(name), int(hidden)))
    save(args.summary, [row for result, _ in grouped for row in result])
    save(args.kernels, [row for _, detail in grouped for row in detail])


if __name__ == "__main__":
    main()
