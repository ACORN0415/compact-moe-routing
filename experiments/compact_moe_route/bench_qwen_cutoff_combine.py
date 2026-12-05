"""Time weighted combine on real Qwen routes and synthetic expert rows."""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import bytes_used
from experiments.compact_moe_route.bench_routing_storage import time_batched
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.check_cutoffs import qwen_cases
from experiments.compact_moe_route.windowed_inverse import ef_adjacent_split_options, prepare_windowed_inverse
from moe_forward import combine


def prepare_and_combine(prepare, source, probs, block, column_tiles):
    return combine_bitmap(source, None, probs, prepare(), block=block,
                          column_tiles=column_tiles, schedule="parallel_ranks")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--rank-bits", type=int, choices=range(1, 9))
    parser.add_argument("--ef-bidirectional", action="store_true",
                        help="Compare forward and bidirectional Elias–Fano against a dense cutoff bitmap")
    parser.add_argument("--ef-interval", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--ef-low-probes", type=int, choices=(4, 8), help="Add packed Elias–Fano low probes")
    parser.add_argument("--ef-count-samples", action="store_true", help="Add narrow count samples")
    parser.add_argument("--ef-grouped-samples", action="store_true", help="Add grouped sample differences")
    parser.add_argument("--ef-fused-samples", action="store_true", help="Add fused grouped sample construction")
    parser.add_argument("--ef-low-split", action="store_true", help="Compare nearby low widths at matched storage")
    parser.add_argument("--include-prepare", action="store_true", help="Time route construction and combine together")
    args = parser.parse_args()
    if args.hidden <= 0:
        parser.error("--hidden must be positive")
    grouped = args.ef_grouped_samples or args.ef_fused_samples
    if (args.ef_low_probes or args.ef_count_samples or grouped or args.ef_low_split) and not args.ef_bidirectional:
        parser.error("Elias–Fano probe and sample variants require --ef-bidirectional")
    if args.ef_low_split and args.ef_interval == 32:
        parser.error("--ef-low-split needs an interval of 8 or 16 for the matched-size comparison")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.ef_bidirectional:
        prefix = f"ef{args.ef_interval}"
        layouts = {
            "dense4": {"bitmap_cutoffs": 4},
            prefix: {"ef_cutoffs": args.ef_interval},
            f"{prefix}_bidirectional": {"ef_cutoffs": args.ef_interval, "ef_bidirectional": True},
        }
        if args.ef_low_probes:
            layouts[f"{prefix}_bidirectional_packed{args.ef_low_probes}"] = {
                "ef_cutoffs": args.ef_interval, "ef_bidirectional": True, "ef_low_probes": args.ef_low_probes,
            }
        if args.ef_count_samples or grouped:
            layouts[f"{prefix}_bidirectional_counts"] = {
                "ef_cutoffs": args.ef_interval, "ef_bidirectional": True, "ef_low_probes": args.ef_low_probes or 0,
                "ef_count_samples": True,
            }
        if grouped:
            layouts[f"{prefix}_bidirectional_grouped"] = dict(
                layouts[f"{prefix}_bidirectional_counts"], ef_grouped_samples=True,
            )
        if args.ef_fused_samples:
            layouts[f"{prefix}_bidirectional_fused"] = dict(
                layouts[f"{prefix}_bidirectional_grouped"], ef_fused_samples=True,
            )
        if args.ef_low_split:
            layouts.update(ef_adjacent_split_options(args.ef_interval))
        rank_bits = args.rank_bits or 3
        tiles = ((256, 1), (256, 4))
        layout_columns = ("method", "rank_bits", "resident_bytes")
    else:
        layouts = {
            group_keys: {"local_bitmap_cutoffs": True, "compact_local_directory": True,
                         "wide_local_groups": group_keys == 256}
            for group_keys in (128, 256)
        }
        rank_bits = args.rank_bits or 4
        tiles = ((256, 1), (512, 1), (1024, 1), (256, 2), (256, 4))
        layout_columns = ("group_keys",)
    latency_column = "prepare_and_combine_us" if args.include_prepare else "combine_us"
    writer.writerow(("sample", "offset", "layer", "tokens", "hidden", *layout_columns,
                     "block", "column_tiles", latency_column, "output_equal"))
    for _, sample, offset, layer, ids, experts in qwen_cases(args.qwen_trace):
        if len(ids) != 12288:
            continue
        x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
        source = torch.empty((x.numel(), args.hidden), device=x.device, dtype=torch.float16)
        source.normal_(generator=torch.Generator(device=x.device).manual_seed(47))
        probs = torch.full_like(x, 1 / x.shape[1], dtype=torch.float16)
        inverse = torch.argsort(torch.argsort(x.flatten(), stable=True)).int()
        expected = combine(source, inverse, probs, token_tiles=True)
        calls = {}
        for name, options in layouts.items():
            prepare = partial(prepare_windowed_inverse, x, experts, tiles_per_window=8, rank_bits=rank_bits, **options)
            route = prepare()
            labels = (name, rank_bits, bytes_used(route)) if args.ef_bidirectional else (name,)
            for block, column_tiles in tiles:
                if args.include_prepare:
                    call = partial(prepare_and_combine, prepare, source, probs, block, column_tiles)
                else:
                    call = partial(combine_bitmap, source, None, probs, route,
                                   block=block, column_tiles=column_tiles, schedule="parallel_ranks")
                torch.testing.assert_close(call(), expected, rtol=0, atol=0)
                calls[(*labels, block, column_tiles)] = call
        for layout, elapsed in time_batched(calls, 47, repeats=8 if args.ef_bidirectional else 32).items():
            writer.writerow((sample, offset, layer, len(x), args.hidden, *layout, elapsed, True))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
