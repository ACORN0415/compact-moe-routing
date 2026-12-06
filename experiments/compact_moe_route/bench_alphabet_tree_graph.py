"""Check centered tree construction and lookup as routing changes under CUDA Graph replay."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.compact_moe_route.alphabet_tree_builder import prepare_alphabet_tree
from experiments.compact_moe_route.bench import bytes_used
from experiments.compact_moe_route.bench_alphabet_tree import check_tree, tree_plan, words_for
from experiments.compact_moe_route.bench_key_partition_cutoffs import pack_values
from experiments.compact_moe_route.bench_routing_storage import maps
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.check_cutoffs import cutoff_inputs, granite_cases, qwen_cases
from moe_forward import combine


def uniform_like(ids, experts):
    return (np.arange(ids.size, dtype=np.int32) % experts).reshape(ids.shape)


def four_leaf_inputs(implicit_offsets=False):
    profiles = (
        (2048, (3, 35, 7, 211), (1024, 128, 128, 4)),
        (16384, (7, 128, 92, 29), (16384, 2048, 2, 1)),
    )
    for window, sizes, weights in profiles:
        rng = np.random.default_rng(0)
        frequency = np.repeat(weights, sizes)
        counts = 1 + rng.multinomial(window - 256, frequency / frequency.sum())
        for bits in (2, 3):
            _, root, low, high = tree_plan(np.sort(counts)[::-1], bits, 2, 256, compact=True,
                                           implicit_offsets=implicit_offsets)
            assert root and low[1] and high[1]
        ids = np.repeat(np.arange(256, dtype=np.int32), counts)
        rng.shuffle(ids)
        yield f"four_leaf_{window}", ids[:, None], 256, (2, 3)


def check_graph(ids, experts, bits, window, fused_emitter=False, cutoff="ef16", implicit_offsets=False,
                budget=None):
    plain = uniform_like(ids, experts)
    payloads = [check_tree(a, experts, bits, window, 2, 256, compact=True, centered=True,
                           implicit_offsets=implicit_offsets) for a in (plain, ids)]
    if any(payloads[0][1][1:]):
        raise AssertionError("uniform control must use the ordinary route")
    budget_words = None
    if budget is not None:
        residue_words = words_for(ids.size, bits)
        tree, modes = payloads[1]
        budget_words = len(tree) - (budget == "below") if any(modes[1:]) else residue_words
        budget_words = max(residue_words, budget_words)
        for i, a in enumerate((plain, ids)):
            payload, current = payloads[i]
            if not any(current[1:]) or len(payload) > budget_words:
                residue = cutoff_inputs(a, experts, bits)[3]
                payloads[i] = pack_values(residue, bits, residue_words), (len(ids), 0, 0, 0)
    arrays = [torch.as_tensor(a.copy(), device="cuda", dtype=torch.int32) for a in (plain, ids)]
    x = arrays[0].clone()
    source = torch.empty((x.numel(), 128), device=x.device, dtype=torch.float16)
    source.normal_(generator=torch.Generator(device=x.device).manual_seed(47))
    probs = torch.full_like(x, 1 / x.shape[1], dtype=torch.float16)
    references = []
    for a in arrays:
        order = torch.argsort(a.flatten(), stable=True)
        ranks = torch.argsort(order).int()
        references.append(((order // a.shape[-1]).int(), ranks, combine(source, ranks, probs, token_tiles=True)))

    def emit():
        route = prepare_alphabet_tree(x, experts, rank_bits=bits, window=window, bounded=True, fused=fused_emitter,
                                      cutoff=cutoff, implicit_offsets=implicit_offsets,
                                      assignment_budget_words=budget_words)
        select, rank = maps(x, route)
        tokens = select().clone()
        ranks = rank().clone()
        fused = combine_bitmap(source, x if route.uses_router_ids else None, probs, route,
                               block=128, schedule="parallel_ranks")
        return route, tokens, ranks, fused

    # Warm both device branches before capture without recording time.
    for a in arrays:
        x.copy_(a)
        emit()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route, tokens, ranks, fused = emit()
    reserve = 4 * (1 + (budget_words or words_for(x.numel(), (experts - 1).bit_length() + bits)))
    assert route.words.nbytes == reserve
    for replay, variant in enumerate((0, 1, 0, 1), 1):
        x.copy_(arrays[variant])
        graph.replay()
        payload, modes = payloads[variant]
        mode = "tree" if any(modes[1:]) else ("residue" if budget_words is not None else "plain")
        header = len(payload) if mode == "tree" else 0
        used = 4 + payload.nbytes
        packed = route.words.cpu().numpy()
        assert packed[0] == header
        np.testing.assert_array_equal(packed[1:1 + len(payload)], payload)
        assert not np.any(packed[1 + len(payload):])
        for observed, expected in zip((tokens, ranks, fused), references[variant]):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        shared = bytes_used(route) - reserve
        common = (replay, "trace" if variant else "uniform_control", mode, reserve + shared, used + shared, True)
        yield common if budget_words is None else (*common, budget_words, x.nbytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--fused", action="store_true", help="Use one packed population scan per window")
    parser.add_argument("--cutoff", choices=("ef16", "bitmap4", "smallest"), default="ef16")
    parser.add_argument("--implicit-offsets", action="store_true", help="Use packed window and branch descriptors")
    parser.add_argument("--budget", choices=("fit", "below"), help="Reserve room for the tree or one word less")
    args = parser.parse_args()
    qwen = {layer: ids for _, _, offset, layer, ids, _ in qwen_cases(args.qwen_trace)
            if offset == 64 and len(ids) == 12288}
    mixed = np.concatenate((qwen[0][:2048], qwen[19][:4096], qwen[0][2048:2061]))
    cases = [("qwen_layer19", qwen[19], 256, (2, 3)), ("qwen_mixed_tail", mixed, 256, (2, 3))]
    for _, sample, _, _, ids, experts in count_sample_density_cases():
        if sample in ("uniform_64_experts", "clustered_64_experts"):
            cases.append((sample, ids, experts, (2,)))
    if args.granite:
        for _, sample, offset, layer, ids, experts in granite_cases(*args.granite, device="cuda"):
            cases.append((f"granite_{sample}_{offset}_layer{layer}", ids, experts, (2,)))
    if args.fused:
        cases.extend(four_leaf_inputs(args.implicit_offsets))
    if args.budget:
        unaligned = np.tile(np.arange(9, dtype=np.int32), (171, 1))
        cases.append(("unaligned_top9", unaligned, 32, (3,)))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("case", "tokens", "top_k", "experts", "rank_bits", "window", "replay", "input", "mode",
              "reserved_route_bytes", "used_route_bytes", "exact")
    writer.writerow((*fields, "budget_words", "borrowed_router_id_bytes") if args.budget else fields)
    for name, ids, experts, widths in cases:
        for bits in widths:
            for window in (2048, 16384):
                for result in check_graph(ids, experts, bits, window, args.fused, args.cutoff, args.implicit_offsets,
                                          args.budget):
                    writer.writerow((name, *ids.shape, experts, bits, window, *result))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
