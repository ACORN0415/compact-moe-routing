"""Bound shared-prefix opportunities using only public request times and complete block hashes."""

import argparse
from collections import Counter, OrderedDict, defaultdict, deque
from itertools import groupby
from pathlib import Path

from experiments.compact_moe_route.analyze_cached_append_trace import BLOCK, load_trace
from experiments.compact_moe_route.bench_model_peak_budget import write_csv


def eligible(request, ready, producers, *, strict):
    for key in reversed(request.blocks):
        shared = BLOCK * len(key)
        if shared >= request.prompt:
            continue
        if shared <= ready:
            break
        if any(p.index != request.index and (not strict or p.prompt == shared) for p in producers.get(key, ())):
            return shared
    return 0


def simulate(requests, lag, capacity):
    finished = OrderedDict()
    pending = deque()
    active = defaultdict(deque)
    stats = Counter()
    for timestamp, group in groupby(requests, key=lambda request: request.arrival):
        while pending and pending[0].arrival + lag <= timestamp:
            request = pending.popleft()
            for key in request.blocks:
                finished[key] = None
                finished.move_to_end(key)
                if capacity and len(finished) > capacity:
                    finished.popitem(last=False)
                assert active[key].popleft().index == request.index
                if not active[key]:
                    del active[key]
        arrivals = tuple(group)
        peers = defaultdict(list)
        for request in arrivals:
            for key in request.blocks:
                peers[key].append(request)
        for request in arrivals:
            stats["requests"] += 1
            stats["requests_with_full_blocks"] += bool(request.blocks)
            ready = 0
            for key in request.blocks:
                if key not in finished:
                    break
                finished.move_to_end(key)
                ready += BLOCK
            for policy, producers in (("earlier", active), ("simultaneous", peers)):
                for strict, label in ((True, "whole_producer"), (False, "any_prefix")):
                    length = eligible(request, ready, producers, strict=strict)
                    stats[f"{policy}_{label}_requests"] += int(length > 0)
                    stats[f"{policy}_{label}_blocks"] += length // BLOCK
        for request in arrivals:
            pending.append(request)
            for key in request.blocks:
                active[key].append(request)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--lags", type=int, nargs="+", default=(10, 25, 50, 100, 250, 500, 1000, 3500))
    parser.add_argument("--resident-blocks", type=int, nargs="+", default=(128, 512, 0),
                        help="Use zero for retention without eviction")
    args = parser.parse_args()
    if min(args.lags) <= 0 or min(args.resident_blocks) < 0:
        parser.error("Use positive prefill lags and nonnegative cache capacities")
    rows = []
    for path in args.traces:
        all_requests = load_trace(path)
        requests = [request for request in all_requests if request.fits]
        for lag in args.lags:
            for capacity in args.resident_blocks:
                rows.append(dict(trace=path.stem, total_trace_requests=len(all_requests), assumed_prefill_ms=lag,
                                 resident_blocks=capacity, **simulate(requests, lag, capacity)))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
