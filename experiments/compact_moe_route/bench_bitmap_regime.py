"""Measure preparation across controlled expert densities and index-width thresholds."""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import bytes_used, capture, check_equal
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.bitmap_route import prepare_bitmap
from src.moe_forward import prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", newline="") as file:
        writer = None
        for tokens in (2048, 8192):
            for experts in (32, 64, 128):
                if tokens * experts // 32 > 16384:
                    continue
                for top_k in (2, 4, 8):
                    for seed in (47, 53):
                        generator = torch.Generator(device="cuda").manual_seed(seed)
                        ids = torch.rand(tokens, experts, device="cuda", generator=generator).topk(top_k).indices
                        calls = {
                            "stable_sort": lambda: prepare_route(ids, experts, index_layout="mixed", kernel_sort=True),
                            "bitmap_materialized": lambda: prepare_bitmap(ids, experts, materialize=True),
                            "bitmap_bidir": lambda: prepare_bitmap(ids, experts, implicit_gather=True),
                        }
                        check_equal(calls["stable_sort"](), calls["bitmap_materialized"]())
                        pairs = {method: capture(call) for method, call in calls.items()}
                        times = time_calls({method: graph for method, (graph, _) in pairs.items()}, seed)
                        for method, (_, output) in pairs.items():
                            row = {"tokens": tokens, "experts": experts, "top_k": top_k, "seed": seed,
                                   "method": method, "metadata_bytes": bytes_used(output),
                                   "prepare_peak_bytes": peak_bytes(calls[method]), "prepare_us": times[method]}
                            if writer is None:
                                writer = csv.DictWriter(file, fieldnames=row.keys())
                                writer.writeheader()
                            writer.writerow(row)
                file.flush()


if __name__ == "__main__":
    main()
