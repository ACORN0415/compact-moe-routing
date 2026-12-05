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


def compare(ids, experts, bits, timing, capacity_words=None, local_cutoffs=False,
            compact_local_directory=False, comparison_formats=False, wide_local_groups=False, paired_local_directory=False,
            interleaved_local_directory=False, ef_bidirectional=False, ef_packed_head=False, ef_count_samples=False,
            ef_grouped_samples=False, ef_fused_samples=False, ef_low_split=False):
    gpu_ids = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
    def build(**options):
        return prepare_windowed_inverse(gpu_ids, experts, tiles_per_window=8, rank_bits=bits, **options)

    builders = {
        "dense4": lambda: build(bitmap_cutoffs=4),
        "dense8": lambda: build(bitmap_cutoffs=8),
        "sparse4": lambda: build(sparse_bitmap_cutoffs=True),
    }
    if capacity_words is not None:
        builders["bounded4"] = lambda: build(sparse_bitmap_cutoffs=True, sparse_capacity_words=capacity_words)
    if local_cutoffs:
        builders["local4"] = lambda: build(local_bitmap_cutoffs=True)
    if compact_local_directory:
        builders["local4_compact"] = lambda: build(local_bitmap_cutoffs=True, compact_local_directory=True)
    if wide_local_groups:
        builders["local8_compact"] = lambda: build(local_bitmap_cutoffs=True, compact_local_directory=True,
                                                    wide_local_groups=True)
    if paired_local_directory:
        builders["local4_paired"] = lambda: build(local_bitmap_cutoffs=True, compact_local_directory=True,
                                                   paired_local_directory=True)
    if interleaved_local_directory:
        builders["local4_interleaved"] = lambda: build(local_bitmap_cutoffs=True, compact_local_directory=True,
                                                         paired_local_directory=True, interleaved_local_directory=True)
    if comparison_formats:
        builders.update({
            "rounded": lambda: build(rounded_cutoffs=True),
            "ef16": lambda: build(ef_cutoffs=16),
            "packed_inverse": lambda: prepare_windowed_inverse(gpu_ids, experts, tiles_per_window=8),
        })
    if ef_bidirectional or ef_packed_head:
        builders["ef16_bidirectional"] = lambda: build(ef_cutoffs=16, ef_bidirectional=True)
        if "ef16" not in builders:
            builders["ef16"] = lambda: build(ef_cutoffs=16)
    if ef_packed_head:
        for probes, suffix in ((4, "packed_head"), (8, "packed_heads8")):
            builders[f"ef16_{suffix}"] = lambda probes=probes: build(ef_cutoffs=16, ef_low_probes=probes)
            builders[f"ef16_bidirectional_{suffix}"] = lambda probes=probes: build(
                ef_cutoffs=16, ef_bidirectional=True, ef_low_probes=probes,
            )
    if ef_count_samples:
        for interval in (8, 16, 32):
            for counts in (False, True):
                suffix = "counts" if counts else "positions"
                builders[f"ef{interval}_bidir8_{suffix}"] = lambda interval=interval, counts=counts: build(
                    ef_cutoffs=interval, ef_bidirectional=True, ef_low_probes=8, ef_count_samples=counts,
                )
    if ef_grouped_samples or ef_fused_samples:
        for interval in (8, 16):
            for grouped in (False, True):
                suffix = "grouped" if grouped else "counts"
                builders[f"ef{interval}_bidir8_{suffix}"] = lambda interval=interval, grouped=grouped: build(
                    ef_cutoffs=interval, ef_bidirectional=True, ef_low_probes=8, ef_count_samples=True,
                    ef_grouped_samples=grouped,
                )
            if ef_fused_samples:
                builders[f"ef{interval}_bidir8_fused"] = lambda interval=interval: build(
                    ef_cutoffs=interval, ef_bidirectional=True, ef_low_probes=8,
                    ef_grouped_samples=True, ef_fused_samples=True,
                )
    if ef_low_split:
        for interval in (8, 16, 32):
            for adjustment in (-1, 0, 1):
                builders[f"ef{interval}_low{adjustment:+d}"] = lambda interval=interval, adjustment=adjustment: build(
                    ef_cutoffs=interval, ef_bidirectional=True, ef_low_probes=8, ef_count_samples=True,
                    ef_low_adjustment=adjustment,
                )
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
    graph_builders = {name: call for name, call in builders.items() if name != "sparse4"}
    graph_prepare = time_batched(graph_builders, 47) if timing else {}
    select = time_batched({name: pair[0] for name, pair in lookups.items()}, 47) if timing else {}
    rank = time_batched({name: pair[1] for name, pair in lookups.items()}, 47) if timing else {}
    for name, route in routes.items():
        fallback = route.cutoff_samples.view(torch.int64)[0].item() < 0 if name == "bounded4" else ""
        yield (name, bytes_used(route), peak_bytes(builders[name]), prepare.get(name, ""),
               graph_prepare.get(name, ""), select.get(name, ""), rank.get(name, ""), fallback, True)


def count_sample_density_cases():
    import numpy as np

    tokens, top_k = 12288, 8
    for experts in (16, 32, 64, 128, 224, 256):
        rng = np.random.default_rng(47)
        scores = rng.random((tokens, experts), dtype=np.float32)
        uniform = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        yield "synthetic", f"uniform_{experts}_experts", 47, 0, uniform, experts
        favored = rng.random((tokens // 128, experts), dtype=np.float32)
        scores += 2 * np.repeat(favored, 128, axis=0)
        clustered = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        yield "synthetic", f"clustered_{experts}_experts", 47, 0, clustered, experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--qwen-rank-bits", type=int, choices=range(1, 9), nargs="+", default=(4, 5))
    parser.add_argument("--granite-rank-bits", type=int, choices=range(1, 9), nargs="+", default=(2,))
    parser.add_argument("--comparison-formats", action="store_true")
    parser.add_argument("--capacity-words", type=int)
    parser.add_argument("--local-cutoffs", action="store_true")
    parser.add_argument("--compact-local-directory", action="store_true")
    parser.add_argument("--local-256", action="store_true", help="Include 256-key compact local groups")
    parser.add_argument("--paired-local-directory", action="store_true")
    parser.add_argument("--interleaved-local-directory", action="store_true")
    parser.add_argument("--ef-bidirectional", action="store_true")
    parser.add_argument("--ef-packed-head", action="store_true", help="Compare packed four- and eight-key EF16 probes")
    parser.add_argument("--ef-count-samples", action="store_true", help="Compare positions and counts at intervals 8, 16 and 32")
    parser.add_argument("--count-density-sweep", action="store_true", help="Add a density sweep for count samples")
    parser.add_argument("--ef-grouped-samples", action="store_true", help="Compare grouped sample differences at intervals 8 and 16")
    parser.add_argument("--ef-fused-samples", action="store_true", help="Compare fused and two-stage grouped sample construction")
    parser.add_argument("--ef-low-split", action="store_true", help="Sweep the Elias–Fano low split and sample interval")
    args = parser.parse_args()
    if args.count_density_sweep and not (args.ef_count_samples or args.ef_grouped_samples or args.ef_fused_samples or args.ef_low_split):
        parser.error("--count-density-sweep requires a sample encoding comparison")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "sample", "offset", "layer", "tokens", "rank_bits", "method",
                     "resident_bytes", "prepare_peak_bytes", "prepare_eager_us", "prepare_graph_us", "select_us",
                     "rank_us", "fallback_used", "maps_equal"))
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    if args.count_density_sweep:
        cases.extend(count_sample_density_cases())
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    for model, sample, offset, layer, ids, experts in cases:
        rank_widths = args.qwen_rank_bits if model in ("qwen", "synthetic") else args.granite_rank_bits
        for bits in rank_widths:
            for result in compare(ids, experts, bits, args.timing, args.capacity_words, args.local_cutoffs,
                                  args.compact_local_directory, args.comparison_formats, args.local_256,
                                  args.paired_local_directory, args.interleaved_local_directory,
                                  args.ef_bidirectional, args.ef_packed_head, args.ef_count_samples,
                                  args.ef_grouped_samples, args.ef_fused_samples, args.ef_low_split):
                writer.writerow((model, sample, offset, layer, len(ids), bits, *result))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
