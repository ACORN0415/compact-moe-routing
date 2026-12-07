"""Paired timing of the probability-order route against slot-order controls.

Stages: prepare, FC1 map, rank map and combine. All methods are shuffled
inside each round and reported as per-round ratios to mixed arrays; a second
copy of mixed arrays is the same-code control. Every method keeps the
router's slot order, except `alphabet_order_free`, which is listed to show
what restoring the order costs on top of the section-16 route.
"""

import argparse
import csv
import random
import statistics
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route import alphabet_route, packed_checkpoint_route, packed_ids, prob_order_route
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_checkpoint_route import preparations, stable_maps
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing, maps
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.check_prob_order import cases
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from moe_forward import combine


def paired(calls, rounds, repeats, seed):
    timers = {name: capture_batched_timing(call, repeats) for name, call in calls.items()}
    samples = {name: [] for name in timers}
    rng = random.Random(seed)
    for _ in range(rounds):
        order = list(timers)
        rng.shuffle(order)
        for name in order:
            samples[name].append(timers[name]())
    base = samples["mixed_arrays"]
    out = {}
    for name, values in samples.items():
        ratios = sorted(v / b for v, b in zip(values, base))
        out[name] = (statistics.median(values), statistics.median(ratios), ratios[len(ratios) // 4],
                     ratios[3 * len(ratios) // 4])
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("granite_route", type=Path)
    parser.add_argument("--jetmoe", type=Path, help="routes from capture_jetmoe_routes")
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()
    writer = None
    for model, sample, kind, ids, probs, experts, hidden in cases(args.qwen_trace, args.granite_route, args.jetmoe):
        if kind not in ("real", "softmax") or ids.shape[0] < 2048:
            continue
        if model == "granite" and not sample.rstrip("0123456789") + "|" + sample[len(sample.rstrip("0123456789")):] \
                in {f"{s}|{l}" for s in ("development", "validation") for l in (0, 11, 23)}:
            continue
        hidden = 1024 if model == "granite" else 2048
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        tokens = ids.shape[0]
        expected = stable_maps(ids, experts)
        source = torch.randn(ids.numel(), hidden, device="cuda", dtype=torch.float16,
                             generator=torch.Generator(device="cuda").manual_seed(17))
        reference = combine(source, expected[2], probs, token_tiles=True)
        ordered_reference = combine(source, stable_maps(ids.sort(1).values, experts)[2],
                                    probs.gather(1, ids.sort(1).indices), token_tiles=True)
        window = args.window
        prepares = {k: v for k, v in preparations(ids, experts, (window,)).items()
                    if k in ("mixed_arrays", "sampled_bidir", "cutoff_rounded", "cutoff_ef16", f"checkpoint_{window}")}
        prepares["mixed_arrays#control"] = prepares["mixed_arrays"]
        prepares["alphabet_order_free"] = partial(alphabet_route.prepare_alphabet_route, ids, probs, experts,
                                                  window_tokens=window)
        prepares["prob_order"] = partial(prob_order_route.prepare_prob_order_route, ids, probs, experts,
                                         window_tokens=window)
        def prepare_packed():
            return packed_ids.pack_ids(ids, experts), prepare_checkpoints(ids, experts, window_tokens=window)

        prepares["checkpoint_packed_ids"] = prepare_packed
        # Window-aligned words, packed and counted in one launch; lookups read the words in-kernel.
        prepares["checkpoint_packed_direct"] = partial(packed_checkpoint_route.prepare_packed_checkpoints, ids, experts,
                                                       window_tokens=window)
        if experts <= 32:
            prepares["prob_order_mask"] = partial(prob_order_route.prepare_prob_order_route, ids, probs, experts,
                                                  window_tokens=window, set_code="mask")
        # Same routes with one tie-direction bit per token and the smaller default arena.
        tie_variants = {"prob_order_ties": "alphabet"}
        if experts <= 32:
            tie_variants["prob_order_mask_ties"] = "mask"
            tie_variants["prob_order_ranked_ties"] = "ranked"  # the mask's subset rank, table-decoded in-kernel
        for name, code in tie_variants.items():
            prepares[name] = partial(prob_order_route.prepare_prob_order_route, ids, probs, experts,
                                     window_tokens=window, set_code=code, tie_bits=True)
        routes = {name: prepare() for name, prepare in prepares.items()}
        selects, ranks, combines, resident = {}, {}, {}, {}
        narrow = ids.to(torch.uint8)
        for name in ("mixed_arrays", "mixed_arrays#control", "sampled_bidir", "cutoff_rounded", "cutoff_ef16"):
            route = routes[name]
            selects[name], ranks[name] = maps(narrow if name == "sampled_bidir" else ids, route)
            if name == "sampled_bidir":  # the bitmap borrows the router IDs, charged below as UInt8
                combines[name] = partial(combine_bitmap, source, narrow, probs, route)
            elif name.startswith("cutoff"):
                combines[name] = partial(combine_bitmap, source, ids if route.uses_router_ids else None, probs, route,
                                         schedule="parallel_ranks")
            else:
                combines[name] = partial(combine, source, route.inverse, probs, token_tiles=True)
        name, route = f"checkpoint_{window}", routes[f"checkpoint_{window}"]
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        selects[name] = partial(expand_checkpoints, ids, route, out, expert_order=True, tile_tokens="auto")
        ranks[name] = partial(expand_checkpoints, ids, route, out, expert_order=False, tile_tokens="auto")
        combines[name] = partial(combine_checkpoints, source, ids, probs, route)
        words, packed_route = routes["checkpoint_packed_ids"]
        unpacked = torch.empty(ids.shape, dtype=torch.uint8, device="cuda")

        def packed_map(expert_order):
            return expand_checkpoints(packed_ids.unpack_ids(words, experts, unpacked), packed_route, out,
                                      expert_order=expert_order, tile_tokens="auto")

        selects["checkpoint_packed_ids"] = partial(packed_map, True)
        ranks["checkpoint_packed_ids"] = partial(packed_map, False)
        combines["checkpoint_packed_ids"] = lambda: combine_checkpoints(
            source, packed_ids.unpack_ids(words, experts, unpacked), probs, packed_route)
        top_k = ids.shape[1]
        direct_words, direct_route = routes["checkpoint_packed_direct"]
        selects["checkpoint_packed_direct"] = partial(packed_checkpoint_route.expand_packed, direct_words, direct_route,
                                                      out, tokens, top_k, expert_order=True)
        ranks["checkpoint_packed_direct"] = partial(packed_checkpoint_route.expand_packed, direct_words, direct_route,
                                                    out, tokens, top_k, expert_order=False)
        combines["checkpoint_packed_direct"] = partial(packed_checkpoint_route.combine_packed, source, direct_words,
                                                       probs, direct_route)
        route = routes["prob_order"]
        space = prob_order_route.workspaces(route, tokens)
        selects["prob_order"] = partial(prob_order_route.expand_prob_order, route, tokens, space, out, expert_order=True)
        ranks["prob_order"] = partial(prob_order_route.expand_prob_order, route, tokens, space, out, expert_order=False)
        combines["prob_order"] = partial(prob_order_route.combine_prob_order, source, route, tokens, space)
        if experts <= 32:
            masked = routes["prob_order_mask"]
            mask_space = prob_order_route.workspaces(masked, tokens)
            selects["prob_order_mask"] = partial(prob_order_route.expand_prob_order, masked, tokens, mask_space, out,
                                                 expert_order=True)
            ranks["prob_order_mask"] = partial(prob_order_route.expand_prob_order, masked, tokens, mask_space, out,
                                               expert_order=False)
            combines["prob_order_mask"] = partial(prob_order_route.combine_prob_order, source, masked, tokens, mask_space)
        for name in tie_variants:
            tied, tie_space = routes[name], prob_order_route.workspaces(routes[name], tokens)
            selects[name] = partial(prob_order_route.expand_prob_order, tied, tokens, tie_space, out, expert_order=True)
            ranks[name] = partial(prob_order_route.expand_prob_order, tied, tokens, tie_space, out, expert_order=False)
            combines[name] = partial(prob_order_route.combine_prob_order, source, tied, tokens, tie_space)
        free = routes["alphabet_order_free"]
        space = dict(space, sorted_ids=torch.empty_like(space["slot_ids"]))
        selects["alphabet_order_free"] = partial(alphabet_route.expand_alphabet, free, tokens, expert_order=True,
                                                 workspace=space["sorted_ids"], destination=out,
                                                 alphabet=space["alphabet"], sizes=space["sizes"])
        combines["alphabet_order_free"] = partial(alphabet_route.combine_alphabet, source, free, tokens,
                                                  workspace=space["sorted_ids"], alphabet=space["alphabet"],
                                                  sizes=space["sizes"])
        for name, call in selects.items():
            assert torch.equal(call().int(), expected[1]), name
        for name, call in ranks.items():
            assert torch.equal(call().int(), expected[2]), name
        for name, call in combines.items():
            target = ordered_reference if name == "alphabet_order_free" else reference
            assert torch.equal(call().view(torch.int16), target.view(torch.int16)), name
        uint8_ids = ids.numel()
        resident = {
            "mixed_arrays": sum(t.nbytes for t in (routes["mixed_arrays"].inverse, routes["mixed_arrays"].tokens,
                                                    routes["mixed_arrays"].offsets)),
            "cutoff_ef16": None,
            f"checkpoint_{window}": routes[f"checkpoint_{window}"].checkpoints.nbytes
            + routes[f"checkpoint_{window}"].offsets.nbytes + uint8_ids,
            "alphabet_order_free": alphabet_route.resident_bytes(free),
            "prob_order": prob_order_route.resident_bytes(route, allocated=True),
        }
        resident["checkpoint_packed_ids"] = words.nbytes + packed_route.checkpoints.nbytes + packed_route.offsets.nbytes
        resident["checkpoint_packed_direct"] = packed_checkpoint_route.resident_bytes(direct_words, direct_route)
        if experts <= 32:
            resident["prob_order_mask"] = prob_order_route.resident_bytes(routes["prob_order_mask"], allocated=True)
        for name in tie_variants:
            resident[name] = prob_order_route.resident_bytes(routes[name], allocated=True)
        from experiments.compact_moe_route.bench import bytes_used
        resident["mixed_arrays"] = bytes_used(routes["mixed_arrays"])
        resident["cutoff_ef16"] = bytes_used(routes["cutoff_ef16"])
        resident["cutoff_rounded"] = bytes_used(routes["cutoff_rounded"])
        resident["sampled_bidir"] = bytes_used(routes["sampled_bidir"]) + uint8_ids
        resident["mixed_arrays#control"] = resident["mixed_arrays"]
        peaks = {name: peak_bytes(prepare) for name, prepare in prepares.items()}
        stages = {"prepare": paired(prepares, args.rounds, 8, 41), "select": paired(selects, args.rounds, 32, 43),
                  "rank": paired(ranks, args.rounds, 32, 47), "combine": paired(combines, args.rounds, 8, 59)}
        for name in prepares:
            row = dict(model=model, sample=sample, probabilities=kind, tokens=tokens, experts=experts, hidden=hidden,
                       window=window, method=name, slot_order_kept=name != "alphabet_order_free", outputs_equal=True,
                       resident_bytes=resident[name], prepare_peak_bytes=peaks[name],
                       exceptions=int(routes[name].count) if name.startswith("prob_order") else "")
            for stage, result in stages.items():
                us, ratio, q1, q3 = result.get(name, ("", "", "", ""))
                row.update({f"{stage}_us": us, f"{stage}_ratio": ratio, f"{stage}_q1": q1, f"{stage}_q3": q3})
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
