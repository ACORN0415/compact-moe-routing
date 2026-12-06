"""Estimate cached-append shapes and launch opportunities from Mooncake FAST'25 request metadata."""

import argparse
from collections import Counter, OrderedDict, deque
import csv
from dataclasses import dataclass
from functools import cache
from itertools import groupby
import json
from pathlib import Path
from statistics import median

from experiments.compact_moe_route.bench_kv_suffix_reuse import plan_suffix


BLOCK = 512
MAX_CONTEXT = 4096
DECODE_TAIL = 8
SHAPES = ("1-128", "129-512", "513-1024", "1025+")
REPLAY_FIELDS = ("trace", "model", "suffix_bucket", "source_row_zero_based", "arrival_ms", "prefix_tokens",
                 "suffix_tokens", "source_output_tokens", "bucket_requests")
SCENARIOS = (("history", 0), ("bounded", 50), ("bounded", 200), ("bounded", 1000), ("bounded", 3500))


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    heads: int
    head_dim: int
    intermediate: int
    scratch_mib: int
    larger_mib: int
    resident_blocks: int


MODELS = (Model("granite", 24, 8, 64, 512, 2, 6, 512), Model("olmoe", 16, 16, 128, 1024, 4, 8, 128))


@dataclass(frozen=True)
class Request:
    index: int
    arrival: int
    prompt: int
    output: int
    blocks: tuple

    @property
    def fits(self):
        return self.prompt + max(self.output, DECODE_TAIL) <= MAX_CONTEXT


def load_trace(path):
    requests = []
    with path.open() as file:
        for index, line in enumerate(file):
            row = json.loads(line)
            arrival, prompt, output = (row[k] for k in ("timestamp", "input_length", "output_length"))
            full, hashes = prompt // BLOCK, row["hash_ids"]
            if (min(arrival, output) < 0 or prompt < 1 or len(hashes) < full
                    or requests and arrival < requests[-1].arrival):
                raise ValueError(f"Invalid or unsorted request at row {index} of {path}")
            keys = tuple(tuple(hashes[:stop]) for stop in range(1, full + 1)) if prompt <= MAX_CONTEXT else ()
            requests.append(Request(index, arrival, prompt, output, keys))
    return requests


def cached_requests(requests, capacity, delay):
    active, pending = OrderedDict(), deque()
    for arrival, events in groupby(requests, key=lambda request: request.arrival):
        while pending and pending[0][0] <= arrival:
            _, blocks = pending.popleft()
            for key in blocks:
                active[key] = None
                active.move_to_end(key)
                if capacity and len(active) > capacity:
                    active.popitem(last=False)
        for request in events:
            if not request.fits:
                continue
            cached = 0
            for key in request.blocks:
                if key not in active:
                    break
                active.move_to_end(key)
                cached += BLOCK
            yield request, cached
            pending.append((arrival + delay, request.blocks))


@cache
def launches(model, tokens, scratch_mib):
    schedule, fallback, _ = plan_suffix(tokens, model.layers, model.heads, model.head_dim,
                                        model.intermediate, 8, 256, scratch_mib * 2**19)
    def count(window):
        return (tokens + window.tokens - 1) // window.tokens
    return model.layers * count(fallback), sum(count(window) for window in schedule)


def size_group(tokens):
    return SHAPES[(tokens > 128) + (tokens > 512) + (tokens > 1024)]


def output_rows(trace, model, scenario, delay, requests):
    capacity = model.resident_blocks if scenario == "bounded" else 0
    groups = {name: [] for name in SHAPES}
    exact = cold = 0
    cached_prefixes = Counter()
    for request, prefix in cached_requests(requests, capacity, delay):
        cached_prefixes[prefix] += 1
        if not prefix:
            cold += 1
        elif prefix == request.prompt:
            exact += 1
        else:
            suffix = request.prompt - prefix
            groups[size_group(suffix)].append((suffix, prefix, request))

    candidates = sum(map(len, groups.values()))
    roots = Counter(r.blocks[0] for r in requests if r.fits and r.blocks)
    labels = {"trace": trace, "model": model.name, "scenario": scenario, "lag_ms": delay,
              "resident_blocks": capacity, "block_tokens": BLOCK, "context_tokens": MAX_CONTEXT,
              "source_requests": len(requests), "supported_requests": cold + exact + candidates,
              "cold_requests": cold, "full_cached_requests": exact, "cached_append_requests": candidates,
              "source_first_block_distinct": len(roots), "source_first_block_max_requests": max(roots.values(), default=0),
              "cached_prefix_ge_1024": sum(n for k, n in cached_prefixes.items() if k >= 1024),
              "cached_prefix_ge_2048": sum(n for k, n in cached_prefixes.items() if k >= 2048)}
    summaries, representatives = [], []
    for name, cases in groups.items():
        statistics = {}
        for variant, budget in (("small", model.scratch_mib), ("larger", model.larger_mib)):
            counts = [launches(model, suffix, budget) for suffix, _, _ in cases]
            statistics.update({
                f"{variant}_scratch_mib": budget,
                f"{variant}_reduces_fc1_launches": sum(optimized < external for external, optimized in counts),
                f"{variant}_external_fc1_plan_calls": sum(pair[0] for pair in counts),
                f"{variant}_borrow_fc1_plan_calls": sum(pair[1] for pair in counts),
            })
        summaries.append({**labels, "suffix_bucket": name, "bucket_requests": len(cases),
                          "median_prefix": median(prefix for _, prefix, _ in cases) if cases else None,
                          "median_suffix": median(suffix for suffix, _, _ in cases) if cases else None,
                          **statistics})
        if scenario == "bounded" and delay == 200 and cases:
            suffix, prefix, sample = sorted(cases, key=lambda item: (item[0], item[1], item[2].index))[len(cases) // 2]
            representatives.append({"trace": trace, "model": model.name, "suffix_bucket": name,
                                    "source_row_zero_based": sample.index, "arrival_ms": sample.arrival,
                                    "prefix_tokens": prefix, "suffix_tokens": suffix,
                                    "source_output_tokens": sample.output, "bucket_requests": len(cases)})
    return summaries, representatives


def write(path, rows, fields=None):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields or rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    summaries, representatives = [], []
    for name in ("conversation", "toolagent"):
        requests = load_trace(args.trace_dir / f"{name}_trace.jsonl")
        for model in MODELS:
            for scenario, delay in SCENARIOS:
                rows, picked = output_rows(name, model, scenario, delay, requests)
                summaries.extend(rows)
                representatives.extend(picked)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    write(args.output_dir / "mooncake-cache-opportunities.csv", summaries)
    write(args.output_dir / "mooncake-replay-shapes.csv", representatives, REPLAY_FIELDS)


if __name__ == "__main__":
    main()
