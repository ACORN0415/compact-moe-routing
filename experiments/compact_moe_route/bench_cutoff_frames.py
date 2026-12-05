"""Measure CUDA lookup of offline-built affine cutoff frames."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.compact_moe_route.bench import bytes_used
from experiments.compact_moe_route.bench_routing_storage import maps, time_batched
from experiments.compact_moe_route.check_cutoffs import cutoff_inputs, encode_cutoff_frame, granite_cases, qwen_cases
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse


def affine_route(ids, experts, bits, route, slope, *, block_maxima=False, prediction_bounds=False):
    if prediction_bounds and not block_maxima:
        raise ValueError("Prediction bounds require the block maxima index")
    keys, _, universe, _, _, _ = cutoff_inputs(ids, experts, bits)
    bins = universe // experts
    expert, local = np.divmod(keys, bins)
    payload, headers, spans, _ = encode_cutoff_frame(local, expert, bins, 32, slope=slope)
    device = route.words.device
    maxima = local[np.arange(31, len(local), 32)].astype(np.uint16) if block_maxima else None
    return route._replace(
        cutoffs=torch.as_tensor(payload, device=device),
        cutoff_highs=torch.as_tensor(headers, device=device),
        directory=torch.as_tensor(maxima, device=device) if maxima is not None else None,
        cutoff_samples=torch.as_tensor(spans, device=device) if spans is not None else None,
        cutoff_bits=max(1, (bins - 1).bit_length()), cutoff_bins=bins,
        cutoff_interval=-7 if prediction_bounds else -6, group_tokens=len(keys),
    )


def compare(ids, experts, bits, block_maxima=False, prediction_bounds=False):
    x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
    rounded = prepare_windowed_inverse(x, experts, rank_bits=bits, tiles_per_window=8, rounded_cutoffs=True)
    routes = {
        "rounded": rounded,
        "ef16": prepare_windowed_inverse(x, experts, rank_bits=bits, tiles_per_window=8, ef_cutoffs=16),
        "expert": affine_route(ids, experts, bits, rounded, "expert"),
        "endpoints": affine_route(ids, experts, bits, rounded, "endpoints"),
    }
    if block_maxima or prediction_bounds:
        for slope in ("expert", "endpoints"):
            routes[f"{slope}_maxima"] = affine_route(ids, experts, bits, rounded, slope, block_maxima=True)
    if prediction_bounds:
        for slope in ("expert", "endpoints"):
            routes[f"{slope}_bounds"] = affine_route(
                ids, experts, bits, rounded, slope, block_maxima=True, prediction_bounds=True,
            )
    order = torch.argsort(x.flatten(), stable=True)
    expected_tokens = (order // x.shape[1]).int()
    expected_rows = torch.argsort(order).int()
    lookups = {name: maps(x, route) for name, route in routes.items()}
    for select, rank in lookups.values():
        torch.testing.assert_close(select(), expected_tokens, rtol=0, atol=0)
        torch.testing.assert_close(rank(), expected_rows, rtol=0, atol=0)
    select = time_batched({name: pair[0] for name, pair in lookups.items()}, 47)
    rank = time_batched({name: pair[1] for name, pair in lookups.items()}, 47)
    for name, route in routes.items():
        yield name, bytes_used(route), select[name], rank[name], True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--block-maxima", action="store_true")
    parser.add_argument("--prediction-bounds", action="store_true")
    args = parser.parse_args()
    cases = [case for case in qwen_cases(args.qwen_trace) if len(case[-2]) == 12288]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "sample", "offset", "layer", "tokens", "rank_bits", "method",
                     "resident_bytes", "select_us", "rank_us", "maps_equal"))
    for model, sample, offset, layer, ids, experts in cases:
        bits = 3 if model == "qwen" else 2
        for result in compare(ids, experts, bits, args.block_maxima, args.prediction_bounds):
            writer.writerow((model, sample, offset, layer, len(ids), bits, *result))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
