"""Lookup cost of the checkpoint route by recount tile size, against the controls.

The checkpoint FC1 (select) and rank maps run one program per tile. Each
program recounts the window prefix before its tile and sorts the tile's routes
to rank them stably. The default tile is min(window, 128 tokens at top-8), so a
12,288-token top-8 layer has only 96 programs. This sweep varies the tile at
fixed checkpoints and times both maps in the same process as mixed arrays and
the rounded and Elias-Fano cutoffs. Every map is checked against the stable
sort first.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.compact_moe_route.bench_checkpoint_route import check_route, preparations, stable_maps
from experiments.compact_moe_route.bench_routing_storage import time_batched
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.checkpoint_route import expand_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.id_entropy import load_granite

CONTROLS = ("mixed_arrays", "cutoff_rounded", "cutoff_ef16")


def cases(qwen, granite):
    rows = [json.loads(line)["layers"] for line in qwen.read_text().splitlines()]
    layers = np.asarray(rows)
    for layer in (0, 19, 39):
        yield "qwen", f"layer{layer}", layers[64:64 + 12288, layer], 256
    for model, layer, split, ids, experts in load_granite(granite):
        if layer in (0, 11, 23):
            yield "granite", f"{split}{layer}", ids.numpy(), experts
    for model, sample, _, _, array, experts in count_sample_density_cases():
        if sample.startswith("uniform") or experts == 256:
            yield "synthetic", sample, array, experts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("granite_route", type=Path)
    parser.add_argument("--windows", type=int, nargs="+", default=(128, 512))
    parser.add_argument("--tiles", type=int, nargs="+", default=(8, 16, 32, 64, 128))
    parser.add_argument("--pairwise-tiles", type=int, nargs="*", default=(4, 8, 16, 32),
                        help="tile sizes for the sort-free pairwise ranking")
    args = parser.parse_args()
    writer = None
    for model, sample, array, experts in cases(args.qwen_trace, args.granite_route):
        ids = torch.as_tensor(np.ascontiguousarray(array), device="cuda", dtype=torch.int32)
        expected = stable_maps(ids, experts)
        selects, ranks = {}, {}
        for name, prepare in preparations(ids, experts, ()).items():
            if name in CONTROLS:
                selects[name], ranks[name], _ = check_route(ids, prepare(), expected)
        for window in args.windows:
            route = prepare_checkpoints(ids, experts, window_tokens=window)
            for tile in (*args.tiles, "auto"):
                if tile != "auto" and tile > window:
                    continue
                name = f"checkpoint{window}_tile{tile}"
                out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
                selects[name] = lambda r=route, t=tile, o=out: expand_checkpoints(ids, r, o, expert_order=True, tile_tokens=t)
                ranks[name] = lambda r=route, t=tile, o=out: expand_checkpoints(ids, r, o, expert_order=False, tile_tokens=t)
                torch.testing.assert_close(selects[name]().long(), expected[1].long(), rtol=0, atol=0)
                torch.testing.assert_close(ranks[name]().long(), expected[2].long(), rtol=0, atol=0)
            for tile in args.pairwise_tiles:
                if tile > window:
                    continue
                name = f"checkpoint{window}_pairwise{tile}"
                out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
                selects[name] = lambda r=route, t=tile, o=out: expand_checkpoints(ids, r, o, expert_order=True,
                                                                               tile_tokens=t, pairwise=True)
                ranks[name] = lambda r=route, t=tile, o=out: expand_checkpoints(ids, r, o, expert_order=False,
                                                                             tile_tokens=t, pairwise=True)
                torch.testing.assert_close(selects[name]().long(), expected[1].long(), rtol=0, atol=0)
                torch.testing.assert_close(ranks[name]().long(), expected[2].long(), rtol=0, atol=0)
        select_us, rank_us = time_batched(selects, 43), time_batched(ranks, 47)
        for name in selects:
            row = dict(model=model, sample=sample, tokens=ids.shape[0], experts=experts, method=name,
                       maps_equal=True, select_us=select_us[name], rank_us=rank_us[name])
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
