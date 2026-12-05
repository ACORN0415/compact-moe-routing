"""Compare eager exact-length sparse cutoff bitmaps with dense bitmaps."""

import argparse
import csv
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import bytes_used
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_routing_storage import maps, time_batched
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases, sparse_bitmap_stats
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse


def eager_times(calls):
    """Include Python launch, allocation, and the device-to-host length read."""
    samples = {name: [] for name in calls}
    rng = random.Random(47)
    for call in calls.values():
        call()
    for _ in range(12):
        order = list(calls)
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            route = calls[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - start) * 1e6)
            del route
    return {name: statistics.median(values) for name, values in samples.items()}


def compare(ids, experts, bits, timing):
    gpu_ids = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
    builders = {
        "dense4": lambda: prepare_windowed_inverse(gpu_ids, experts, tiles_per_window=8, rank_bits=bits,
                                                   bitmap_cutoffs=4),
        "dense8": lambda: prepare_windowed_inverse(gpu_ids, experts, tiles_per_window=8, rank_bits=bits,
                                                   bitmap_cutoffs=8),
        "sparse4": lambda: prepare_windowed_inverse(gpu_ids, experts, tiles_per_window=8, rank_bits=bits,
                                                     sparse_bitmap_cutoffs=True),
    }
    routes = {name: call() for name, call in builders.items()}
    order = torch.argsort(gpu_ids.flatten(), stable=True)
    tokens = (order // ids.shape[1]).int()
    inverse = torch.argsort(order).int()
    ends = torch.bincount(gpu_ids.flatten(), minlength=experts).cumsum(0).int()
    lookups = {name: maps(gpu_ids, route) for name, route in routes.items()}
    for name, (select, rank) in lookups.items():
        torch.testing.assert_close(routes[name].offsets, ends, rtol=0, atol=0)
        torch.testing.assert_close(select(), tokens, rtol=0, atol=0)
        torch.testing.assert_close(rank(), inverse, rtol=0, atol=0)
    sparse = routes["sparse4"]
    common = sparse.words.nbytes + sparse.offsets.nbytes
    assert bytes_used(sparse) == common + sparse_bitmap_stats(ids, experts, bits)[-2]
    prepare = eager_times(builders) if timing else {}
    select = time_batched({name: pair[0] for name, pair in lookups.items()}, 47) if timing else {}
    rank = time_batched({name: pair[1] for name, pair in lookups.items()}, 47) if timing else {}
    for name, route in routes.items():
        yield (name, bytes_used(route), peak_bytes(builders[name]), prepare.get(name, ""),
               select.get(name, ""), rank.get(name, ""), True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "sample", "offset", "layer", "tokens", "rank_bits", "method",
                     "resident_bytes", "prepare_peak_bytes", "prepare_eager_us", "select_us",
                     "rank_us", "maps_equal"))
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    for model, sample, offset, layer, ids, experts in cases:
        for bits in ((4, 5) if model == "qwen" else (2,)):
            for result in compare(ids, experts, bits, args.timing):
                writer.writerow((model, sample, offset, layer, len(ids), bits, *result))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
