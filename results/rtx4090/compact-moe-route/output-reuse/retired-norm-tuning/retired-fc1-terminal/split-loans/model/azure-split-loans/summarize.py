"""Summarize the OLMoE Azure trace runs without pooling distinct arrival traces."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def percentile(values, fraction=0.95):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    i = int(rank)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (rank - i)


def csv_read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract(row):
    delivery = json.loads(row["queue_cpu_delivery_each_ms"])
    arrivals = list(map(float, row["queue_arrival_ms"].split("|")))
    lengths = list(map(int, row["prompt_lengths"].split("|")))
    quotas = list(map(int, row["queue_output_lengths"].split("|")))
    if [len(times) for times in delivery] != quotas:
        raise ValueError("The timed replay must deliver every expected token")
    specialist = [i for i, size in enumerate(lengths) if size == 2048]
    gaps = [[second - first for first, second in zip(times, times[1:])] for times in delivery]
    waves = json.loads(row["queue_specialist_waves"])
    identified, related_gaps, wave_rows = [], [], []
    for wave in waves:
        request = wave["request"]
        if request not in specialist:
            raise ValueError("Specialist wave must match a 2K request")
        width = len(wave["decoded"])
        slack = wave["prefill_gpu_ms"] - wave["decode_gpu_ms"][-1]
        for (incumbent, token), gpu_ms in zip(wave["decoded"], wave["decode_gpu_ms"], strict=True):
            gap = gaps[incumbent][token-1]
            wave_rows.append(dict(arrival_request=request, incumbent_request=incumbent,
                                  incumbent_token_index=token, width=width, prefill_gpu_ms=wave["prefill_gpu_ms"],
                                  incumbent_gpu_ms=gpu_ms, incumbent_cpu_gap_ms=gap, slack_gpu_ms=slack))
            related_gaps.append(gap)
        identified.append(width <= 3 and slack > 0)
    return dict(
        output_tps=float(row["queue_output_tokens_per_s"]),
        cpu_drain_ms=max(arr + times[-1] for arr, times in zip(arrivals, delivery, strict=True)),
        ttft_p95_ms=percentile([times[0] for times in delivery]),
        completion_p95_ms=percentile([times[-1] for times in delivery]),
        max_request_gap_p95_ms=percentile([max(request_gaps) for request_gaps in gaps]),
        specialist_ttft_median_ms=median(delivery[i][0] for i in specialist),
        specialist_first_gap_median_ms=median(gaps[i][0] for i in specialist),
        specialist_incumbent_gap_median_ms=median(related_gaps),
        setup_allocated_bytes=int(row["setup_peak_allocated_bytes"]),
        setup_reserved_bytes=int(row["setup_peak_reserved_bytes"]),
        capture_and_run_allocated_bytes=int(row["peak_allocated_bytes"]),
        capture_and_run_reserved_bytes=int(row["peak_reserved_bytes"]),
        graph_pool_bytes=int(row["graph_pool_bytes"]),
        specialist_admissions=len(specialist),
        specialist_overlap_admissions=len(waves),
        low_width_pending_admissions=sum(identified),
    ), wave_rows


def summarize(source, output):
    output.mkdir(parents=True, exist_ok=True)
    raw, run_metrics, waves = [], [], []
    by_trial = defaultdict(dict)
    by_wave = defaultdict(dict)
    for st in csv_read(source / "status.csv"):
        if (st["timed"], st["exact"], st["host_exact"]) != ("timed", "ok", "True"):
            raise ValueError(f"Failed trace arm: {st}")
        identity = {key: st[key] for key in ("trial", "offset", "arm")}
        stem = source / "-".join(identity.values())
        timed, = csv_read(stem.with_suffix(".csv"))
        exact, = csv_read(stem.with_suffix(".exact.csv"))
        quotas = timed["queue_output_lengths"].split("|")
        if (int(exact["queue_prefills_exact"]), int(exact["queue_completions_exact"])) != (len(quotas), len(quotas)):
            raise ValueError(f"Include a replay-verified trace only: {stem}")
        for phase, row in (("timed", timed), ("exact", exact)):
            if max(int(row["setup_peak_reserved_bytes"]), int(row["peak_reserved_bytes"])) > int(row["cap_mib"]) * 2**20:
                raise ValueError(f"The allocator exceeded the native cap in {phase}: {stem}")
            raw.append(dict(**identity, phase=phase, **{k: v for k, v in row.items() if k != "offset"}))
        metrics, wave_rows = extract(timed)
        run_metrics.append(dict(**identity, **metrics))
        waves.extend(dict(**identity, **r) for r in wave_rows)
        by_trial[st["offset"], st["trial"]][st["arm"]] = metrics
        for row in wave_rows:
            key = tuple(row[k] for k in ("arrival_request", "incumbent_request", "incumbent_token_index"))
            by_wave[st["offset"], st["trial"], key][st["arm"]] = row
    for name, rows in (("raw.csv.gz", raw), ("runs.csv", run_metrics), ("waves.csv", waves)):
        if name == "raw.csv.gz":
            columns = dict.fromkeys(key for row in rows for key in row)
            rows = [{key: row.get(key, "") for key in columns} for row in rows]
        write(output / name, rows)
    pairs = []
    metrics = ("output_tps", "cpu_drain_ms", "ttft_p95_ms", "completion_p95_ms",
               "max_request_gap_p95_ms", "specialist_ttft_median_ms", "specialist_first_gap_median_ms",
               "specialist_incumbent_gap_median_ms", "capture_and_run_allocated_bytes",
               "capture_and_run_reserved_bytes")
    for (offset, trial), arms in sorted(by_trial.items()):
        for baseline in ("terminal", "external", "matched_external_spill"):
            if baseline not in arms:
                continue
            for arm in ("joint", "terminal_repeat"):
                if arm not in arms or arm == "terminal_repeat" and baseline != "terminal":
                    continue
                for metric in metrics:
                    a, b = arms[baseline][metric], arms[arm][metric]
                    pairs.append(dict(offset=offset, trial=trial, control=baseline, candidate=arm,
                                      metric=metric, control_value=a, candidate_value=b, change=b-a))
    write(output / "pairs.csv", pairs)
    grouped = defaultdict(list)
    for row in pairs:
        key = (row["offset"], row["control"], row["candidate"], row["metric"])
        grouped[key].append(row)
    summary = []
    for (offset, control, candidate, metric), rows in sorted(grouped.items()):
        changes = [r["change"] for r in rows]
        summary.append(dict(offset=offset, control=control, candidate=candidate, metric=metric,
                            runs=len(rows), control_median=median(r["control_value"] for r in rows),
                            candidate_median=median(r["candidate_value"] for r in rows),
                            paired_change_median=median(changes), paired_change_min=min(changes),
                            paired_change_max=max(changes), positive_pairs=sum(v > 0 for v in changes),
                            negative_pairs=sum(v < 0 for v in changes)))
    write(output / "summary.csv", summary)
    matched = defaultdict(list)
    for (offset, trial, _), cases in by_wave.items():
        if "joint" not in cases:
            continue
        for comparison in ("terminal", "external", "matched_external_spill", "terminal_repeat"):
            if comparison not in cases or cases[comparison]["width"] != cases["joint"]["width"]:
                continue
            key = offset, trial, comparison, cases["joint"]["width"]
            matched[key].append(cases["joint"]["incumbent_cpu_gap_ms"] - cases[comparison]["incumbent_cpu_gap_ms"])
    if matched:
        write(output / "matched_token_gaps.csv", [
            dict(offset=offset, trial=trial, control=control, width=width, matched_tokens=len(changes),
                 gap_change_median_ms=median(changes), shorter_gaps=sum(v < 0 for v in changes))
            for (offset, trial, control, width), changes in sorted(matched.items())
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output)


if __name__ == "__main__":
    main()
