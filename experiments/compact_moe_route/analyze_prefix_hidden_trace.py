"""Replay byte-matched raw and activation prefix-cache policies on public traces."""

import argparse
from collections import Counter, OrderedDict, deque
from functools import lru_cache
from hashlib import blake2b
from itertools import groupby
from pathlib import Path

from experiments.compact_moe_route.analyze_cached_append_trace import load_trace
from experiments.compact_moe_route.bench_model_peak_budget import write_csv


HALF_BLOCK_MIB = 32
RAW, HIDDEN = 2, 1


def training_labels(requests, limit):
    frequencies = Counter(key for request in requests if request.fits for key in request.blocks if len(key) > 1)
    top = {key for key, _ in frequencies.most_common(limit)}
    total_depth = Counter(map(len, frequencies))
    raw_depth = Counter(map(len, top))
    return top, {depth: raw_depth[depth] / count for depth, count in total_depth.items()}


def representation(policy, hot, ratios, seed):
    @lru_cache(maxsize=None)
    def label(key):
        if policy == "raw" or len(key) == 1 or (policy == "lineage" and key in hot):
            return RAW
        if policy == "static":
            digest = blake2b(repr((seed, key)).encode(), digest_size=8).digest()
            midpoint = int.from_bytes(digest, "big") / 2**64
            if midpoint < ratios.get(len(key), 0.):
                return RAW
        return HIDDEN

    return label


def replay(requests, capacity, host_blocks, publication_delay, label, second_touch):
    gpu, host, pending = OrderedDict(), OrderedDict(), deque()
    publications = Counter()
    used = peak = 0
    results = []
    for timestamp, group in groupby(requests, key=lambda request: request.arrival):
        while pending and pending[0][0] <= timestamp:
            _, keys = pending.popleft()
            for key in keys:
                host[key] = None
                host.move_to_end(key)
                if host_blocks is not None and len(host) > host_blocks:
                    host.popitem(last=False)
                publications[key] += 1
                if key not in gpu and (not second_touch or len(key) == 1 or publications[key] >= 2):
                    gpu[key] = label(key)
                    used += gpu[key]
                    while used > capacity:
                        used -= gpu.popitem(last=False)[1]
                    peak = max(peak, used)
                if key in gpu:
                    gpu.move_to_end(key)
        for request in group:
            if not request.fits:
                continue
            raw_hits = hidden_hits = host_hits = 0
            for key in request.blocks:
                storage = gpu.get(key)
                if storage is not None:
                    gpu.move_to_end(key)
                    raw_hits += storage == RAW
                    hidden_hits += storage == HIDDEN
                elif key in host:
                    host_hits += 1
                else:
                    break
                if key in host:
                    host.move_to_end(key)
            results.append((request.index, raw_hits, hidden_hits, host_hits, len(request.blocks)))
            pending.append((timestamp + publication_delay, request.blocks))
    return results, peak


def total(results):
    return tuple(map(sum, zip(*(row[1:] for row in results), strict=True)))


def measure(trace, cutoff, requests, cap, host, delay, warm, top_limit, static_seeds):
    seen = [request for request in requests if request.arrival < cutoff]
    held = [request for request in requests if request.arrival >= cutoff]
    keys, ratios = training_labels(seen, top_limit)
    baseline, _ = replay(held, cap, host, delay, representation("raw", keys, ratios, 0), False)
    base_raw, _, base_host, base_total = total(baseline)
    configs = [(label, touch, seed) for touch in (False, True)
               for label, seeds in (("raw", (0,)), ("lineage", (0,)), ("static", static_seeds))
               for seed in seeds]
    for policy, touch, seed in configs:
        rows, peak = replay(held, cap, host, delay, representation(policy, keys, ratios, seed), touch)
        raw_hits, hidden_hits, host_hits, blocks = total(rows)
        assert blocks == base_total
        pairs = [(a, b) for a, b in zip(baseline, rows, strict=True)]
        assert all(a[0] == b[0] and a[-1] == b[-1] for a, b in pairs)
        gain = raw_hits + hidden_hits - base_raw
        yield dict(trace=trace, split=warm, cutoff_ms=cutoff, held_requests=len(rows), lag_ms=delay,
                   gpu_cap_mib=cap * HALF_BLOCK_MIB, gpu_peak_mib=peak * HALF_BLOCK_MIB,
                   host_raw_blocks=host, policy=policy, second_touch=touch, hash_seed=seed,
                   training_hot_keys=len(keys), resident_raw_hits=raw_hits, resident_hidden_hits=hidden_hits,
                   fallback_host_hits=host_hits, misses=blocks-raw_hits-hidden_hits-host_hits,
                   resident_additional_hits=gain, host_copies_avoided=base_host-host_hits,
                   requests_more_gpu_hits=sum(a[1] < b[1]+b[2] for a,b in pairs),
                   requests_fewer_gpu_hits=sum(a[1] > b[1]+b[2] for a,b in pairs),
                   marginal_reload_ratio=(base_host-host_hits)/hidden_hits if hidden_hits else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--gpu-cap-mib", type=int, nargs="+", default=(2048, 4096))
    parser.add_argument("--host-raw-blocks", type=int, nargs="+", default=(1024, 0))
    parser.add_argument("--lags", type=int, nargs="+", default=(50, 200, 1000))
    parser.add_argument("--hot-keys", type=int, default=8)
    parser.add_argument("--static-seeds", type=int, nargs="+", default=(109, 197, 307, 479))
    args = parser.parse_args()
    if min(args.gpu_cap_mib) < 64 or any(cap % 64 for cap in args.gpu_cap_mib) or min(args.lags) < 1:
        parser.error("Use a positive publication lag and a GPU cap divisible by one raw block")
    if min(args.host_raw_blocks) < 0 or args.hot_keys < 0:
        parser.error("Host capacity and hot block count must be nonnegative")
    rows = []
    for path in args.traces:
        events = load_trace(path)
        for split, cut in (("last_three_quarters", len(events)//4), ("last_half", len(events)//2)):
            for cap in args.gpu_cap_mib:
                for host in args.host_raw_blocks:
                    for lag in args.lags:
                        rows.extend(measure(path.stem, events[cut].arrival, events, cap // HALF_BLOCK_MIB,
                                            host or None, lag, split, args.hot_keys, args.static_seeds))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
