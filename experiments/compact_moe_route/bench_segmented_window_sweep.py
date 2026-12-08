"""Combine cost of segmented checkpoints by window and tile size at top-32.

131,072 tokens, 256 experts, uniform top-32 draws: the case where the
512-token window costs about 11% in the combine. Paired per round against
the combine over int32 mixed arrays, with a same-code control.
"""

import argparse
import csv
import random
import statistics
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route import segmented_checkpoint_route as seg
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing
from moe_forward import combine, prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=131072)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=41)
    parser.add_argument("--windows", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    args = parser.parse_args()
    g = torch.Generator().manual_seed(args.experts * 100 + args.top_k)
    ids = torch.rand(args.tokens, args.experts, generator=g).topk(args.top_k, 1).indices.int().contiguous().cuda()
    gg = torch.Generator(device="cuda").manual_seed(17)
    probs = torch.rand(ids.shape, device="cuda", generator=gg).half()
    source = torch.randn(ids.numel(), args.hidden, device="cuda", dtype=torch.float16, generator=gg)
    mixed = prepare_route(ids, args.experts, index_layout="mixed", kernel_sort=True)
    reference = combine(source, mixed.inverse, probs, token_tiles=True)
    mixed_bytes = sum(t.nbytes for t in mixed if isinstance(t, torch.Tensor))
    calls = {name: partial(combine, source, mixed.inverse, probs, token_tiles=True)
             for name in ("mixed_arrays", "mixed_arrays#control")}
    info = {name: (0, 0, mixed_bytes, True) for name in calls}
    for window in args.windows:
        route = seg.prepare(ids, args.experts, window_tokens=window)
        for tile in (4, 8, 16):
            name = f"segmented_w{window}_t{tile}"
            calls[name] = partial(seg.combine, source, ids, probs, route, tile_tokens=tile)
            info[name] = (window, tile, seg.resident_bytes(route),
                          torch.equal(calls[name]().view(torch.int16), reference.view(torch.int16)))
    timers = {name: capture_batched_timing(call, 2) for name, call in calls.items()}
    samples = {name: [] for name in timers}
    rng = random.Random(0)
    for _ in range(args.rounds):
        order = list(timers)
        rng.shuffle(order)
        for name in order:
            samples[name].append(timers[name]())
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tokens", "experts", "top_k", "method", "window", "tile_tokens", "window_routes",
                         "resident_bytes", "bitwise_equal", "combine_us", "combine_ratio", "q1", "q3"])
        for name, values in samples.items():
            ratios = sorted(v / b for v, b in zip(values, samples["mixed_arrays"]))
            window, tile, size, equal = info[name]
            row = [args.tokens, args.experts, args.top_k, name, window, tile, window * args.top_k, size, equal,
                   statistics.median(values), statistics.median(ratios), ratios[len(ratios) // 4],
                   ratios[3 * len(ratios) // 4]]
            writer.writerow(row)
            print(*row, flush=True)


if __name__ == "__main__":
    main()
