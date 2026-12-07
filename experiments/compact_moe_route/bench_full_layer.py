"""Time whole Granite (or, with --qwen-trace, Qwen layer-19) MoE layers with each lossless route format.

One call = prepare the route from the router output, build the FC1 map, run
the gate/up and down grouped GEMMs on the checkpoint's expert weights, and
combine. Inputs are the captured activations, IDs and probabilities of real
layers. Every format's layer output is checked bitwise against mixed arrays
before timing. Methods are shuffled inside each round and reported as
per-round ratios to mixed arrays; a second mixed-arrays copy is the control.
`route_only` repeats the same call without the two GEMMs.

The Qwen mode replays the traced layer-19 expert IDs on the checkpoint's
layer-19 expert matrices. The trace holds no activations or probabilities, so
those are synthetic: normal activations, and the renormalized top-8 softmax
of normal logits over 256 experts, stored as float16 in descending order.
"""

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route import packed_checkpoint_route, prob_order_route
from experiments.compact_moe_route.bench_checkpoint import capture_checkpoint
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing, maps
from experiments.compact_moe_route.bitmap_route import combine_bitmap, prepare_bitmap
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
from moe_forward import combine, prepare_route


def layer_calls(a, ids, probs, gate_up, down, window):
    experts = gate_up.shape[0]
    tokens = ids.shape[0]
    fc1 = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
    narrow = ids.to(torch.uint8)

    def experts_out(offsets, token_ids):
        activated = grouped_gemm_direct(a, gate_up, offsets, token_ids=token_ids, swiglu=True)
        return grouped_gemm_direct(activated, down, offsets)

    def mixed(gemm=True):
        route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
        source = experts_out(route.offsets, route.tokens) if gemm else rows
        return combine(source, route.inverse, probs, token_tiles=True)

    def bitmap(gemm=True):
        route = prepare_bitmap(ids, experts, implicit_gather=True, sample_words=8)
        select, _ = maps(narrow, route)
        source = experts_out(route.offsets, select()) if gemm else rows
        return combine_bitmap(source, narrow, probs, route)

    def cutoff(gemm=True, rounded=False):
        if rounded:
            route = prepare_windowed_inverse(ids, experts, rank_bits=2, rounded_cutoffs=True)
        else:
            route = prepare_windowed_inverse(ids, experts, rank_bits=2, ef_cutoffs=16, ef_bidirectional=True,
                                             ef_count_samples=True, ef_low_probes=8)
        select, _ = maps(ids, route)
        source = experts_out(route.offsets, select()) if gemm else rows
        return combine_bitmap(source, ids if route.uses_router_ids else None, probs, route, schedule="parallel_ranks")

    def checkpoint(gemm=True):
        route = prepare_checkpoints(narrow, experts, window_tokens=window)
        expand_checkpoints(narrow, route, fc1, expert_order=True, tile_tokens="auto")
        source = experts_out(route.offsets, fc1) if gemm else rows
        return combine_checkpoints(source, narrow, probs, route)

    def packed(gemm=True):
        words, route = packed_checkpoint_route.prepare_packed_checkpoints(ids, experts, window_tokens=window)
        packed_checkpoint_route.expand_packed(words, route, fc1, tokens, ids.shape[1], expert_order=True)
        source = experts_out(route.offsets, fc1) if gemm else rows
        return packed_checkpoint_route.combine_packed(source, words, probs, route)

    def prob_order(set_code, gemm=True, tie_bits=False):
        route = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window, set_code=set_code,
                                                          tie_bits=tie_bits)
        space = spaces[set_code]
        prob_order_route.expand_prob_order(route, tokens, space, fc1, expert_order=True)
        source = experts_out(route.base.offsets, fc1) if gemm else rows
        return prob_order_route.combine_prob_order(source, route, tokens, space)

    def prob_order_once(gemm=True):
        """Alphabet sets decoded once per layer: the FC1 map and the combine share the restored workspace."""
        route = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window, tie_bits=True)
        slot_ids, slot_probs = prob_order_route.restore(route, tokens, spaces["alphabet"])
        counts = prob_order_route._checkpoints(route)
        expand_checkpoints(slot_ids, counts, fc1, expert_order=True, tile_tokens="auto")
        source = experts_out(route.base.offsets, fc1) if gemm else rows
        return combine_checkpoints(source, slot_ids, slot_probs, counts)

    first = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
    rows = experts_out(first.offsets, first.tokens)
    spaces = {code: prob_order_route.workspaces(
        prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window, set_code=code), tokens)
        for code in (("alphabet", "mask", "ranked") if experts <= 32 else ("alphabet",))}
    calls = {"mixed_arrays": mixed, "mixed_arrays#control": lambda gemm=True: mixed(gemm), "cutoff_ef16": cutoff,
             "sampled_bidir": bitmap, "cutoff_rounded": lambda gemm=True: cutoff(gemm, True),
             f"checkpoint_{window}_uint8": checkpoint, f"checkpoint_{window}_packed": packed,
             "prob_order_alphabet": lambda gemm=True: prob_order("alphabet", gemm),
             "prob_order_alphabet_ties": lambda gemm=True: prob_order("alphabet", gemm, True),
             "prob_order_alphabet_ties_decode_once": prob_order_once}
    if experts <= 32:
        calls.update({"prob_order_mask": lambda gemm=True: prob_order("mask", gemm),
                      "prob_order_mask_ties": lambda gemm=True: prob_order("mask", gemm, True),
                      "prob_order_ranked_ties": lambda gemm=True: prob_order("ranked", gemm, True)})
    return calls


def qwen_batches(trace, weight_cache, sizes, offsets=(64,)):
    from experiments.compact_moe_route.bench_qwen_tree_layer import EXPERT_TENSORS, LAYER, load_expert
    gate_up, down = (load_expert(weight_cache, spec) for spec in EXPERT_TENSORS)
    layers = torch.tensor([json.loads(line)["layers"] for line in trace.read_text().splitlines()], dtype=torch.int32)
    for length in sizes:
        for offset in offsets:
            ids = layers[offset:offset + length, LAYER].contiguous().cuda()
            generator = torch.Generator(device="cuda").manual_seed(47 + offset)
            a = torch.randn((length, gate_up.shape[1]), device="cuda", dtype=torch.float16, generator=generator)
            logits = torch.randn((length, gate_up.shape[0]), device="cuda", generator=generator)
            top = logits.softmax(-1).topk(ids.shape[1], dim=-1).values
            probs = (top / top.sum(-1, keepdim=True)).half()
            yield f"qwen@{offset}", length, LAYER, a, ids, probs, None, gate_up, down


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
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("corpus", type=Path, nargs="?")
    parser.add_argument("--qwen-trace", type=Path)
    parser.add_argument("--qwen-weights", type=Path)
    parser.add_argument("--qwen-offsets", type=int, nargs="+", default=(64,))
    parser.add_argument("--tokens", type=int, nargs="+", default=(128, 512, 2048))
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    def granite():
        _, weights, batches = capture_checkpoint(args.model, args.corpus, sizes=tuple(args.tokens))
        for (split, length), layers in batches.items():
            for layer, (a, ids, probs, hf_output) in layers.items():
                yield split, length, layer, a, ids.int().contiguous(), probs, hf_output, *weights[layer]

    cases = (qwen_batches(args.qwen_trace, args.qwen_weights, args.tokens, args.qwen_offsets) if args.qwen_trace
             else granite())
    writer = None
    for split, length, layer, a, ids, probs, hf_output, gate_up, down in cases:
        calls = layer_calls(a, ids, probs, gate_up, down, args.window)
        reference = calls["mixed_arrays"]()
        for name, call in calls.items():
            assert torch.equal(call().view(torch.int16), reference.view(torch.int16)), name
            assert torch.equal(call(False).view(torch.int16), reference.view(torch.int16)), name
        hf_error = "" if hf_output is None else float((reference.float() - hf_output.float()).abs().max())
        total = paired(calls, args.rounds, 4, 71)
        route_only = paired({name: (lambda call=call: call(False)) for name, call in calls.items()}, args.rounds, 8, 73)
        for name in calls:
            row = dict(split=split, layer=layer, tokens=length, experts=gate_up.shape[0], hidden=a.shape[1],
                       window=args.window, method=name, layer_output_bitwise_equal=True, max_abs_vs_hf=hf_error)
            for stage, result in (("total", total), ("route_only", route_only)):
                us, ratio, q1, q3 = result[name]
                row.update({f"{stage}_us": us, f"{stage}_ratio": ratio, f"{stage}_q1": q1, f"{stage}_q3": q3})
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
