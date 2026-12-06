"""Check CUDA compact-tree planning against the CPU serializer."""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.compact_moe_route.alphabet_builder import prepare_alphabet_cutoffs
from experiments.compact_moe_route.alphabet_tree_builder import centered_cutoff_bytes, plan_alphabet_tree, prepare_alphabet_tree
from experiments.compact_moe_route.bench import bytes_used
from experiments.compact_moe_route.bench_alphabet_tree import check_tree, tree_plan, words_for
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_routing_storage import maps, time_batched
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases, eager_times
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
from moe_forward import combine


def split_at(plan):
    return plan[1] if plan is not None else 0


def cutoff_prefix_cases():
    for tokens in (8192, 8193):
        # A 2,048-slot window sees only half the experts. Across the input,
        # shifting by one token crosses the 65,535-cutoff prefix-width boundary.
        expert_base = (np.arange(tokens, dtype=np.int32) // 64 % 2) * 32
        ids = expert_base[:, None] + np.arange(32, dtype=np.int32)
        yield "synthetic", "cutoff_prefix_width", 0, 0, ids, 64


def check_plan(ids, experts, bits, window, cuda, implicit_offsets=False):
    size = ids.size
    width = (experts - 1).bit_length()
    alphabet = 1 << width
    expected, dictionaries = [], []
    flat = ids.ravel()
    for begin in range(0, size, window):
        block = flat[begin:begin + window]
        counts = np.bincount(block, minlength=alphabet)
        labels = np.argsort(-counts, kind="stable")
        active = np.count_nonzero(counts)
        dictionaries.append(labels)
        frequencies = counts[labels[:active]]
        plan = tree_plan(frequencies, bits, 2, 256, compact=True, implicit_offsets=implicit_offsets)
        words = words_for(block.size, width + bits)
        tree = words_for(active, 8) + plan[0] // 4
        if tree < words:
            root, left, right = plan[1], split_at(plan[2]), split_at(plan[3])
            expected.append((tree, active, root | (int(frequencies[:root].sum()) << 16),
                             left | (int(frequencies[:left].sum()) << 16),
                             right | (int(frequencies[root:right].sum()) << 16)))
        else:
            expected.append((words, 0, 0, 0, 0))
    expected = np.array(expected, dtype=np.int64)
    dictionaries = np.array(dictionaries, dtype=np.int64)
    np.testing.assert_array_equal(cuda.inverse.cpu().numpy(), np.argsort(dictionaries, axis=1))
    np.testing.assert_array_equal(cuda.windows.cpu().numpy(), expected)

    headers = (1 if implicit_offsets else 2) * len(expected)
    starts = headers + np.r_[0, expected[:-1, 0].cumsum()]
    np.testing.assert_array_equal(cuda.offsets.cpu().numpy(), starts)
    with_headers = headers + expected[:, 0].sum()
    plain = words_for(size, width + bits)
    used, compressed = cuda.totals.tolist()
    assert (used, compressed) == (min(plain, with_headers), with_headers < plain)
    payload, _ = check_tree(ids, experts, bits, window, 2, 256, compact=True, centered=True,
                            implicit_offsets=implicit_offsets)
    assert payload.nbytes == 4 * used
    recoded = np.count_nonzero(expected[:, 1]) if compressed else 0
    return payload, (len(expected), recoded, plain * 4, used * 4, sum(t.nbytes for t in cuda))


def check_routes(x, experts, bits, window, payload, reference, args):
    options = dict(rank_bits=bits, tiles_per_window=8, ef_cutoffs=16, ef_bidirectional=True,
                   ef_count_samples=True, ef_low_probes=8)
    tree = partial(prepare_alphabet_tree, x, experts, rank_bits=bits, window=window,
                   implicit_offsets=args.implicit_offsets)
    builders = {
        "ef16": partial(prepare_windowed_inverse, x, experts, **options),
        "flat": partial(prepare_alphabet_cutoffs, x, experts, rank_bits=bits, window=window, separate_residues=True),
        "tree_full": partial(tree, separate_residues=False),
        "tree": tree,
    }
    if args.bounded:
        builders["tree_bounded"] = partial(tree, bounded=True)
    if args.fused:
        builders["tree_fused"] = partial(tree, fused=True)
        if args.bounded:
            builders["tree_fused_bounded"] = partial(tree, fused=True, bounded=True)
    if args.compare_cutoffs:
        builders["bitmap4"] = partial(prepare_windowed_inverse, x, experts, rank_bits=bits, tiles_per_window=8,
                                     bitmap_cutoffs=4)
        builders["tree_bitmap4"] = partial(tree, cutoff="bitmap4", fused=args.fused)
        builders["tree_smallest"] = partial(tree, cutoff="smallest", fused=args.fused)
        if args.bounded:
            builders["tree_bitmap4_bounded"] = partial(builders["tree_bitmap4"], bounded=True)
            builders["tree_smallest_bounded"] = partial(builders["tree_smallest"], bounded=True)
    sizes = []
    plain_words = words_for(x.numel(), (experts - 1).bit_length() + bits)
    expected_payload = torch.from_numpy(payload)
    source, probabilities, tokens, ranks, expected = reference
    cutoff_stats = ()
    if args.compare_cutoffs:
        ef16, bitmap4 = centered_cutoff_bytes(*x.shape, experts, bits)
        selected = "bitmap4" if bitmap4 < ef16 else "ef16"
        cutoff_stats = (ef16, bitmap4, selected)
    for name, build in builders.items():
        route = build()
        if args.compare_cutoffs and name in ("ef16", "bitmap4"):
            expected_bytes = bitmap4 if name == "bitmap4" else ef16
            assert bytes_used(route) - route.words.nbytes - route.offsets.nbytes == expected_bytes
        if name.startswith("tree_smallest"):
            assert (route.cutoffs is None) == (selected == "bitmap4")
        if name.endswith("_bounded"):
            header = len(payload) if len(payload) < plain_words else 0
            assert route.words[0].item() == header
            torch.testing.assert_close(route.words[1:1 + len(payload)].cpu(), expected_payload, atol=0, rtol=0)
        elif name.startswith("tree"):
            torch.testing.assert_close(route.words.cpu(), expected_payload, atol=0, rtol=0)
        select, lookup = maps(x, route)
        torch.testing.assert_close(select(), tokens, atol=0, rtol=0)
        torch.testing.assert_close(lookup(), ranks, atol=0, rtol=0)
        fused = combine_bitmap(source, None, probabilities, route, block=128, schedule="parallel_ranks")
        torch.testing.assert_close(fused, expected, atol=0, rtol=0)
        sizes.append(bytes_used(route))
    del route, select, lookup, fused
    peaks = tuple(peak_bytes(build) for build in builders.values()) if args.prepare_peak else ()
    times = eager_times(builders) if args.timing else {}
    graph_times = {}
    if args.graph_timing:
        flat_bounded = partial(prepare_alphabet_cutoffs, x, experts, rank_bits=bits, window=window,
                               separate_residues=True, bounded=True)
        graph_builders = {"ef16": builders["ef16"], "flat_bounded": flat_bounded,
                          "tree_bounded": builders["tree_bounded"]}
        if args.fused:
            graph_builders["tree_fused_bounded"] = builders["tree_fused_bounded"]
        if args.compare_cutoffs:
            graph_builders["bitmap4"] = builders["bitmap4"]
            graph_builders["tree_bitmap4_bounded"] = builders["tree_bitmap4_bounded"]
            graph_builders["tree_smallest_bounded"] = builders["tree_smallest_bounded"]
        graph_times = time_batched(graph_builders, 47)
    return (*sizes, True, *peaks, *times.values(), *graph_times.values(), *cutoff_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--density-sweep", action="store_true")
    parser.add_argument("--prepare-peak", action="store_true", help="Record CUDA preparation allocator peaks")
    parser.add_argument("--timing", action="store_true", help="Record preparation times on an idle GPU")
    parser.add_argument("--bounded", action="store_true", help="Include the fixed-capacity tree route")
    parser.add_argument("--fused", action="store_true", help="Compare the packed population scan emitter")
    parser.add_argument("--compare-cutoffs", action="store_true", help="Compare EF16 and dense four-word cutoffs")
    parser.add_argument("--implicit-offsets", action="store_true", help="Use packed window and branch descriptors")
    parser.add_argument("--graph-timing", action="store_true", help="Time replay of graph-capturable preparations")
    args = parser.parse_args()
    if args.graph_timing and not args.bounded:
        parser.error("--graph-timing requires --bounded")
    cases = [row for row in qwen_cases(args.qwen_trace) if len(row[-2]) == 12288]
    layers = {layer: ids for _, _, offset, layer, ids, _ in cases if offset == 64}
    mixed = np.concatenate((layers[0][:2048], layers[19][:4096], layers[0][2048:2061]))
    cases.extend([("qwen", "mixed_tail", 64, -1, mixed, 256),
                  ("synthetic", "one_expert_tail", 0, 0, np.zeros((2051, 1), dtype=np.int32), 1)])
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    if args.density_sweep:
        cases.extend(count_sample_density_cases())
    if args.compare_cutoffs:
        cases.extend(cutoff_prefix_cases())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits", "window", "windows",
              "recoded_windows", "plain_assignment_bytes", "assignment_bytes", "live_plan_bytes", "plan_exact")
    names = ("ef16", "flat", "tree_full", "tree")
    if args.bounded:
        names += ("tree_bounded",)
    if args.fused:
        names += ("tree_fused",)
        if args.bounded:
            names += ("tree_fused_bounded",)
    if args.compare_cutoffs:
        names += ("bitmap4", "tree_bitmap4", "tree_smallest")
        if args.bounded:
            names += ("tree_bitmap4_bounded", "tree_smallest_bounded")
    fields += tuple(f"{name}_bytes" for name in names)
    fields += ("route_exact",)
    if args.prepare_peak:
        fields += tuple(f"{name}_prepare_peak_bytes" for name in names)
    if args.timing:
        fields += tuple(f"{name}_prepare_us" for name in names)
    if args.graph_timing:
        graph_names = ("ef16", "flat_bounded", "tree_bounded")
        if args.fused:
            graph_names += ("tree_fused_bounded",)
        if args.compare_cutoffs:
            graph_names += ("bitmap4", "tree_bitmap4_bounded", "tree_smallest_bounded")
        fields += tuple(f"{name}_graph_prepare_us" for name in graph_names)
    if args.compare_cutoffs:
        fields += ("ef16_cutoff_bytes", "bitmap4_cutoff_bytes", "smallest_cutoff")
    writer.writerow(fields)
    for model, sample, offset, layer, ids, experts in cases:
        x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
        if experts > 1:
            order = torch.argsort(x.flatten(), stable=True)
            ranks = torch.argsort(order).int()
            tokens = (order // x.shape[1]).int()
            source = torch.empty((x.numel(), 128), device=x.device, dtype=torch.float16)
            source.normal_(generator=torch.Generator(device=x.device).manual_seed(47))
            probs = torch.full_like(x, 1 / x.shape[1], dtype=torch.float16)
            reference = (source, probs, tokens, ranks, combine(source, ranks, probs, token_tiles=True))
        for bits in (2, 3) if model == "qwen" else (2,):
            for window in (2048, 16384):
                plan = plan_alphabet_tree(x, experts, bits, window, implicit_offsets=args.implicit_offsets)
                payload, result = check_plan(ids, experts, bits, window, plan, args.implicit_offsets)
                del plan
                if experts > 1:
                    routes = check_routes(x, experts, bits, window, payload, reference, args)
                else:
                    routes = ("",) * (len(fields) - 15)
                writer.writerow((model, sample, offset, layer, *ids.shape, experts, bits, window, *result, True, *routes))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
