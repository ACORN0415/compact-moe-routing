"""Check checkpoint-only routing, with optional quiet-GPU timing."""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import triton

from experiments.compact_moe_route.alphabet_tree_builder import prepare_alphabet_tree
from experiments.compact_moe_route.bench import bytes_used, capture
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_routing_storage import maps, time_batched
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.bitmap_route import prepare_bitmap
from experiments.compact_moe_route.check_cutoffs import granite_cases, qwen_cases
from experiments.compact_moe_route.checkpoint_route import CheckpointRoute, prepare_checkpoints
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
from moe_forward import combine, prepare_route


def stable_maps(ids, experts):
    order = torch.argsort(ids.flatten(), stable=True)
    return (
        ids.flatten().long().bincount(minlength=experts).cumsum(0).int(),
        (order // ids.shape[1]).int(),
        torch.argsort(order).int(),
    )


def check_route(ids, route, expected):
    select, rank = maps(ids, route)
    torch.testing.assert_close(route.offsets, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(select(), expected[1], rtol=0, atol=0)
    torch.testing.assert_close(rank(), expected[2], rtol=0, atol=0)
    if isinstance(route, CheckpointRoute):
        boundaries = triton.cdiv(ids.shape[0], route.window_tokens) - 1
        assert bytes_used(route) == (2 * boundaries + 4) * route.offsets.numel()
    return select, rank


def compare(ids, experts, windows, timing):
    expected = stable_maps(ids, experts)
    residue_words = triton.cdiv(ids.numel() * 2, 32)
    calls = {
        "mixed_arrays": partial(prepare_route, ids, experts, index_layout="mixed", kernel_sort=True),
        "sampled_bidir": partial(prepare_bitmap, ids, experts, implicit_gather=True, sample_words=8),
        "cutoff_rounded": partial(prepare_windowed_inverse, ids, experts, rank_bits=2, rounded_cutoffs=True),
        "cutoff_ef16": partial(prepare_windowed_inverse, ids, experts, rank_bits=2, ef_cutoffs=16,
                               ef_bidirectional=True, ef_count_samples=True, ef_low_probes=8),
        "borrowed_residue": partial(prepare_alphabet_tree, ids, experts, rank_bits=2, bounded=True, fused=True,
                                    cutoff="smallest", implicit_offsets=True, window=2048,
                                    assignment_budget_words=residue_words),
    }
    calls.update({f"checkpoint_{window}": partial(prepare_checkpoints, ids, experts, window_tokens=window)
                  for window in windows})
    selects, ranks, rows = {}, {}, {}
    for name, prepare in calls.items():
        route = prepare()
        lookup = ids.to(torch.uint8) if name == "sampled_bidir" else ids
        selects[name], ranks[name] = check_route(lookup, route, expected)
        dependency = lookup.nbytes if name in ("sampled_bidir", "borrowed_residue") or isinstance(route, CheckpointRoute) else 0
        rows[name] = dict(metadata_bytes=bytes_used(route), lookup_id_bytes=dependency,
                          prepare_peak_bytes=peak_bytes(prepare), maps_equal=True)
    stages = (time_batched(calls, 41), time_batched(selects, 43), time_batched(ranks, 47)) if timing else None
    for name, row in rows.items():
        prepare_us, select_us, rank_us = (stage[name] for stage in stages) if timing else (None, None, None)
        yield dict(method=name, **row, select_us=select_us, rank_us=rank_us, prepare_us=prepare_us)


def graph_check(ids, experts, windows):
    """Build and consume each checkpoint layout as the capture input changes."""
    variant = ((ids.flip((0,)) + 1) % experts).contiguous()
    live = ids.clone()
    rng = torch.Generator(device=ids.device).manual_seed(17)
    values = torch.randn((ids.numel(), 64), device=ids.device, dtype=torch.float16, generator=rng)
    probs = torch.full(ids.shape, 1 / ids.shape[1], device=ids.device, dtype=torch.float16)
    reference = []
    for source in (ids, variant):
        ends, selected, ranked = stable_maps(source, experts)
        reference.append((ends, selected, ranked, combine(values, ranked, probs, token_tiles=True)))
    for window in windows:
        def replay():
            route = prepare_checkpoints(live, experts, window_tokens=window)
            select, rank = maps(live, route)
            selected = select().clone()
            ranked = rank()
            return route.offsets, selected, ranked, combine(values, ranked, probs, token_tiles=True)

        graph, observed = capture(replay)
        for replay_index, i in enumerate((0, 1, 0, 1), start=1):
            live.copy_((ids, variant)[i])
            graph.replay()
            for a, b in zip(observed, reference[i], strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            yield window, replay_index, i, True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--windows", nargs="+", type=int, choices=(32, 64, 128, 256, 512), default=(64, 128, 256, 512))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true")
    mode.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    cases.extend(count_sample_density_cases())
    if args.graph:
        cases.extend((
            ("synthetic", "single_token", 0, 0, np.zeros((1, 1), dtype=np.int32), 1),
            ("synthetic", "short_tail_top9", 0, 0,
             (np.arange(513)[:, None] + np.arange(9)) % 25, 33),
            ("synthetic", "uint16_boundary", 0, 0, np.zeros((65536, 1), dtype=np.int32), 2),
        ))
    writer = None
    for model, sample, offset, layer, array, experts in cases:
        ids = torch.as_tensor(array.copy(), device="cuda", dtype=torch.int32)
        if args.graph:
            results = (dict(window=window, replay=replay, variant=variant, exact=exact)
                       for window, replay, variant, exact in graph_check(ids, experts, args.windows))
        else:
            results = compare(ids, experts, args.windows, args.timing)
        for result in results:
            row = dict(model=model, sample=sample, offset=offset, layer=layer, tokens=len(ids), experts=experts, **result)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
