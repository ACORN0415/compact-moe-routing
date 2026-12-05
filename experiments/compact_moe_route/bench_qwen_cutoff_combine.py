"""Time weighted combine on real Qwen routes and synthetic expert rows."""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_routing_storage import time_batched
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.check_cutoffs import qwen_cases
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
from moe_forward import combine


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--hidden", type=int, default=2048)
    args = parser.parse_args()
    if args.hidden <= 0:
        parser.error("--hidden must be positive")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("sample", "offset", "layer", "tokens", "hidden", "group_keys",
                     "block", "column_tiles", "combine_us", "output_equal"))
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
        for group_keys in (128, 256):
            route = prepare_windowed_inverse(x, experts, tiles_per_window=8, rank_bits=4,
                                             local_bitmap_cutoffs=True, compact_local_directory=True,
                                             wide_local_groups=group_keys == 256)
            for block, tiles in ((256, 1), (512, 1), (1024, 1), (256, 2), (256, 4)):
                call = partial(combine_bitmap, source, None, probs, route,
                               block=block, column_tiles=tiles, schedule="parallel_ranks")
                torch.testing.assert_close(call(), expected, rtol=0, atol=0)
                calls[group_keys, block, tiles] = call
        for (group_keys, block, tiles), elapsed in time_batched(calls, 47).items():
            writer.writerow((sample, offset, layer, len(x), args.hidden, group_keys,
                             block, tiles, elapsed, True))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
