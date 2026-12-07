"""Measure when a prepared route is reused for several lookups.

One call prepares the route once, then builds the FC1 map and runs the
combine N times. N = 1 is a forward pass; larger N stands for pipelines that
keep a route and read it repeatedly. Methods are shuffled per round and
reported as per-round ratios to mixed arrays, with a same-code control.
Combine outputs are checked bitwise first.
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

from experiments.compact_moe_route import packed_checkpoint_route, prob_order_route
from experiments.compact_moe_route.bench_checkpoint_route import stable_maps
from experiments.compact_moe_route.bench_full_layer import paired
from experiments.compact_moe_route.bench_routing_storage import maps
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.id_entropy import load_granite
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
from moe_forward import combine, prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("granite_route", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=(0, 11, 23))
    parser.add_argument("--reuse", type=int, nargs="+", default=(1, 4, 16, 64))
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    writer = None
    for model, layer, split, ids, experts, probs in load_granite(args.granite_route, with_probs=True):
        if layer not in args.layers:
            continue
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        tokens = ids.shape[0]
        narrow = ids.to(torch.uint8)
        source = torch.randn(ids.numel(), 1024, device="cuda", dtype=torch.float16,
                             generator=torch.Generator(device="cuda").manual_seed(17))
        reference = combine(source, stable_maps(ids, experts)[2], probs, token_tiles=True)
        fc1 = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        spaces = {code: prob_order_route.workspaces(
            prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=args.window, set_code=code),
            tokens) for code in ("alphabet", "mask", "ranked")}

        def mixed(n):
            route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
            select, _ = maps(ids, route)
            for _ in range(n):
                select()
                out = combine(source, route.inverse, probs, token_tiles=True)
            return out

        def cutoff(n):
            route = prepare_windowed_inverse(ids, experts, rank_bits=2, ef_cutoffs=16, ef_bidirectional=True,
                                             ef_count_samples=True, ef_low_probes=8)
            select, _ = maps(ids, route)
            for _ in range(n):
                select()
                out = combine_bitmap(source, ids if route.uses_router_ids else None, probs, route,
                                     schedule="parallel_ranks")
            return out

        def checkpoint(n):
            route = prepare_checkpoints(narrow, experts, window_tokens=args.window)
            for _ in range(n):
                expand_checkpoints(narrow, route, fc1, expert_order=True, tile_tokens="auto")
                out = combine_checkpoints(source, narrow, probs, route)
            return out

        def packed(n):
            words, route = packed_checkpoint_route.prepare_packed_checkpoints(ids, experts, window_tokens=args.window)
            for _ in range(n):
                packed_checkpoint_route.expand_packed(words, route, fc1, tokens, ids.shape[1], expert_order=True)
                out = packed_checkpoint_route.combine_packed(source, words, probs, route)
            return out

        def ordered(code, n, tie_bits=False):
            route = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=args.window,
                                                              set_code=code, tie_bits=tie_bits)
            for _ in range(n):
                prob_order_route.expand_prob_order(route, tokens, spaces[code], fc1, expert_order=True)
                out = prob_order_route.combine_prob_order(source, route, tokens, spaces[code])
            return out

        formats = {"mixed_arrays": mixed, "mixed_arrays#control": lambda n: mixed(n), "cutoff_ef16": cutoff,
                   f"checkpoint_{args.window}_uint8": checkpoint, f"checkpoint_{args.window}_packed": packed,
                   "prob_order_mask": lambda n: ordered("mask", n),
                   "prob_order_mask_ties": lambda n: ordered("mask", n, True),
                   "prob_order_ranked_ties": lambda n: ordered("ranked", n, True),
                   "prob_order_alphabet": lambda n: ordered("alphabet", n),
                   "prob_order_alphabet_ties": lambda n: ordered("alphabet", n, True)}
        for name, call in formats.items():
            assert torch.equal(call(2).view(torch.int16), reference.view(torch.int16)), name
        for n in args.reuse:
            result = paired({name: (lambda call=call, n=n: call(n)) for name, call in formats.items()},
                            args.rounds, max(1, 8 // n), 79)
            for name, (us, ratio, q1, q3) in result.items():
                row = dict(model=model, sample=f"{split}{layer}", tokens=tokens, experts=experts, window=args.window,
                           lookups_per_prepare=n, method=name, outputs_equal=True, call_us=us, ratio=ratio, q1=q1, q3=q3)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
