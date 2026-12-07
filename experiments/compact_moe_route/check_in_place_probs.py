"""Stress the in-place probability reorder of the probability-order routes, and time it.

Each case prepares the route `--trials` times from a fresh copy of the
probabilities with in_place_probs=True and compares the exception count, the
reordered probabilities, the tie-direction bits and the restored slot-order
probabilities with the copying preparation. Shapes with top-1, top-2 and odd
top_k are included because the hazard this guards against (one warp storing
a token's values before another has loaded them) showed up with top-2.

The timing is paired: copy the probabilities, then prepare, with and without
in-place, shuffled per round. `peak` is the allocator peak of one preparation.
"""

import argparse
import csv
import random
import statistics
from pathlib import Path

import torch

from experiments.compact_moe_route import prob_order_route
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing
from experiments.compact_moe_route.check_prob_order import descending_probs
from experiments.compact_moe_route.id_entropy import load_granite


def cases(granite, jetmoe):
    for route in torch.load(jetmoe, map_location="cpu") if jetmoe else ():
        if route["tokens"] in (2048, 4096) and route["split"].startswith("offset0"):
            yield f"jetmoe_{route['tokens']}", route["ids"].contiguous(), route["probabilities"].contiguous(), route["experts"]
    for model, layer, split, ids, experts, probs in load_granite(granite, with_probs=True):
        if layer == 12 and len(ids) == 2048 and split == "validation":
            yield "granite_2048", ids, probs, experts
            yield "granite_2048_bfloat16", ids, probs.to(torch.bfloat16), experts
    for tokens, experts, top_k in ((2048, 32, 8), (2048, 16, 4), (4096, 8, 2), (2048, 32, 3), (1000, 24, 5),
                                   (2048, 8, 1), (2048, 32, 6), (12288, 16, 4), (12288, 256, 8), (2048, 256, 2)):
        g = torch.Generator().manual_seed(tokens + experts + top_k)
        ids = torch.rand(tokens, experts, generator=g).topk(top_k, dim=1).indices.int().contiguous()
        yield f"synthetic_{tokens}x{experts}x{top_k}", ids, descending_probs(ids.shape, experts, top_k), experts


def peak_of(call):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    route = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del route
    return peak


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--jetmoe", type=Path)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    rows = []
    for name, ids, probs, experts in cases(args.granite, args.jetmoe):
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        tokens, top_k = ids.shape
        for set_code in ("alphabet", "mask", "ranked"):
            if set_code != "alphabet" and experts > 32:
                continue

            def prepare(owned, in_place):
                return prob_order_route.prepare_prob_order_route(ids, owned, experts, set_code=set_code,
                                                                 tie_bits=True, in_place_probs=in_place)

            reference = prepare(probs, False)
            space = prob_order_route.workspaces(reference, tokens)
            failures = 0
            for _ in range(args.trials):
                owned = probs.clone()
                moved = prepare(owned, True)
                same = (int(moved.count) == int(reference.count) and moved.base.probs.data_ptr() == owned.data_ptr()
                        and torch.equal(moved.base.probs.view(torch.int16), reference.base.probs.view(torch.int16))
                        and torch.equal(moved.flips, reference.flips)
                        and torch.equal(prob_order_route.restore(moved, tokens, space)[1].view(torch.int16),
                                        probs.view(torch.int16)))
                failures += not same
            owned = probs.clone()

            def timed(in_place):
                def call():
                    owned.copy_(probs)
                    return prepare(owned, in_place)
                return call

            timers = {flag: capture_batched_timing(timed(flag), 8) for flag in (False, True)}
            samples = {flag: [] for flag in timers}
            rng = random.Random(3)
            for _ in range(args.rounds):
                order = list(timers)
                rng.shuffle(order)
                for flag in order:
                    samples[flag].append(timers[flag]())
            ratios = sorted(b / a for a, b in zip(samples[False], samples[True]))
            rows.append(dict(case=name, tokens=tokens, experts=experts, top_k=top_k, dtype=str(probs.dtype).split(".")[1],
                             set_code=set_code, trials=args.trials, failures=failures,
                             copy_peak_bytes=peak_of(lambda: prepare(probs.clone(), False)) - probs.nbytes,
                             in_place_peak_bytes=peak_of(lambda: prepare(owned, True)),
                             copy_us=statistics.median(samples[False]), in_place_us=statistics.median(samples[True]),
                             in_place_ratio=statistics.median(ratios), q1=ratios[len(ratios) // 4],
                             q3=ratios[3 * len(ratios) // 4]))
            print(*rows[-1].values(), flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "groups;", sum(r["trials"] for r in rows), "in-place preparations; failures:",
          sum(r["failures"] for r in rows))


if __name__ == "__main__":
    main()
