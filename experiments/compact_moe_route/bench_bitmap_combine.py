"""Compare ordered combine schedules on identical real expert outputs."""

import argparse
import csv
from pathlib import Path

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.bitmap_combine_warp import combine_warp
from experiments.compact_moe_route.bitmap_route import _combine_parallel, combine_bitmap, prepare_bitmap
from src.moe_forward import _combine_token_kernel, combine, prepare_route


def explicit_combine(source, inverse, probs, block, warps, schedule):
    tokens, top_k = probs.shape
    hidden = source.shape[1]
    out = source.new_empty((tokens, hidden))
    grid = (tokens, triton.cdiv(hidden, block))
    if schedule == "serial":
        _combine_token_kernel[grid](
            source, inverse, probs, out, source.stride(0), out.stride(0), hidden, top_k, block,
            num_warps=warps,
        )
    else:
        _combine_parallel[grid](
            source, None, inverse, probs, None, None, out, source.stride(0),
            0, hidden, top_k, block, triton.next_power_of_2(top_k), schedule == "parallel_rows",
            num_warps=warps,
        )
    return out


def compare(inputs, weights, seed, finalists, warp_sweep, source_count):
    a, ids, probs = inputs[:3]
    up, down = weights
    experts = up.shape[0]
    explicit = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
    bitmap = prepare_bitmap(ids, experts, implicit_gather=True)
    activated = grouped_gemm_direct(a, up, explicit.offsets, token_ids=explicit.tokens, swiglu=True)
    source = grouped_gemm_direct(activated, down, explicit.offsets)
    del activated
    expected = combine(source, explicit.inverse, probs)
    sources = [source, *(source.clone() for _ in range(source_count - 1))]

    def run(source, layout, schedule, block, warps):
        if schedule.startswith("warp"):
            vector = int(schedule[4])
            cache = ".cg" if schedule.endswith("cg") else ""
            metadata = ({"ids": ids, "route": bitmap} if layout == "bitmap"
                        else {"inverse": explicit.inverse})
            return combine_warp(source, probs, block=block, warps=warps, vector=vector,
                                cache=cache, **metadata)
        if layout == "bitmap":
            return combine_bitmap(source, ids, probs, bitmap, block=block, num_warps=warps, schedule=schedule)
        return explicit_combine(source, explicit.inverse, probs, block, warps, schedule)

    if finalists:
        configs = [(layout, schedule, int(block), int(warps))
                   for layout, schedule, block, warps in (x.split(":") for x in finalists)]
    elif warp_sweep:
        configs = [(layout, schedule, block, warps)
                   for layout in ("explicit", "bitmap")
                   for schedule in ("warp1", "warp2", "warp4", "warp8", "warp4cg")
                   for block in (128, 256, 512, 1024)
                   for warps in (4, 8)
                   if block >= 32 * int(schedule[4])]
        configs.extend((layout, "serial", block, 4)
                       for layout in ("explicit", "bitmap") for block in (256, 1024))
    else:
        configs = [(layout, schedule, block, warps)
                   for layout in ("explicit", "bitmap")
                   for schedule in ("serial", "parallel_ranks", "parallel_rows")
                   for block in (128, 256, 512, 1024)
                   for warps in (1, 2, 4)
                   if block >= warps * 32 and (schedule != "parallel_rows" or block <= 512)]
    graphs = {}
    for config in configs:
        graph, outputs = capture(lambda: tuple(run(buffer, *config) for buffer in sources))
        graph.replay()
        for out in outputs:
            assert_bitwise_equal(out, expected)
        graphs[config] = graph, outputs

    for (layout, schedule, block, warps), elapsed in time_calls(
        {config: graph for config, (graph, _) in graphs.items()}, seed,
    ).items():
        yield {"layout": layout, "schedule": schedule, "block": block, "warps": warps,
               "source_count": source_count, "source_bytes": source.numel() * source.element_size(),
               "combine_us": elapsed / source_count, "bitwise_equal": True}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=(512, 2048))
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--split", choices=("development", "validation"))
    parser.add_argument("--warp-sweep", action="store_true")
    parser.add_argument("--sources", type=int, default=1, help="Rotate this many distinct source buffers")
    parser.add_argument("--finalists", nargs="+", metavar="LAYOUT:SCHEDULE:BLOCK:WARPS")
    args = parser.parse_args()
    if args.sources < 1:
        parser.error("--sources must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weights, cases = capture_checkpoint(args.model, args.corpus)
    torch.cuda.empty_cache()
    with args.output.open("w", newline="") as file:
        writer = None
        for (split, size), layers in cases.items():
            if size not in args.sizes or (args.split and args.split != split):
                continue
            for layer, tensors in layers.items():
                for measured in compare(tensors, weights[layer], args.seed, args.finalists, args.warp_sweep,
                                        args.sources):
                    row = {"model": model, "split": split, "tokens": size, "layer": layer, **measured}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(f"{model}: {split}, {size} tokens, layer {layer}", flush=True)


if __name__ == "__main__":
    main()
