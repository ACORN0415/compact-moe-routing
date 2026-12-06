"""Compare ordered FC2 panel loads at the indexed KV workspace boundary."""

import argparse
import csv
from pathlib import Path

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint
from experiments.compact_moe_route.bench_workspace import time_calls
from src.moe_forward import _combine_kernel, prepare_route


@triton.jit
def _load_indices(inverse, probabilities, assignment, live):
    return tl.load(inverse + assignment, live, 0), tl.load(probabilities + assignment, live, 0)


@triton.jit
def _load_panel(source, row, column, live, source_stride):
    return tl.load(source + row.to(tl.int64) * source_stride + column, live, 0).to(tl.float32)


@triton.jit
def _combine_prefetch(source, inverse, probabilities, out, total, source_stride, out_stride,
                      columns: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr, selector,
                      slots, slot_stride, depth: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    token = index // columns
    column = index % columns
    slot = tl.load(selector).to(tl.int64)
    live = (index < total) & (slot >= 0) & (slot < slots)
    source = source + slot * slot_stride
    acc = tl.full((block,), 0, tl.float32)
    for base in tl.static_range(0, top_k, depth):
        rows = ()
        scores = ()
        for i in tl.static_range(depth):
            row, score = _load_indices(inverse, probabilities, token * top_k + base + i, live)
            rows += (row,)
            scores += (score,)
        values = ()
        for i in tl.static_range(depth):
            values += (_load_panel(source, rows[i], column, live, source_stride),)
        for i in tl.static_range(depth):
            acc = tl.fma(values[i], scores[i].to(tl.float32), acc)
    tl.store(out + token.to(tl.int64) * out_stride + column, acc, live)


def compare(inputs, weights, seed):
    a, ids, probs = inputs[:3]
    up, down = weights
    tokens, top_k = probs.shape
    assert top_k == 8 and probs.is_contiguous()
    panel, slots = 256, 3
    route = prepare_route(ids, up.shape[0], kernel_sort=True, index_layout="mixed")
    activated = grouped_gemm_direct(a, up, route.offsets, token_ids=route.tokens, swiglu=True)
    matrices = [grouped_gemm_direct(activated, down[..., i * panel:(i + 1) * panel], route.offsets)
                for i in range(slots)]
    backing = torch.stack(matrices)
    del activated
    selector = torch.ones((), device=a.device, dtype=torch.int32)
    args = selector, slots, backing.stride(0)
    configs = [(0, block, warps) for block, warps in ((64, 1), (128, 1), (128, 2), (256, 4))]
    configs += [(depth, block, warps) for depth in (2, 4, 8)
                for block, warps in ((64, 1), (128, 1), (128, 2), (256, 4))]
    total = tokens * panel
    graphs = {}
    outputs = {}
    compiled = {}
    for depth, block, warps in configs:
        output = torch.empty_like(a)[:, panel:2 * panel]

        def run():
            common = (backing[0], route.inverse, probs, output, total, panel, output.stride(0),
                      panel, top_k, block)
            grid = (triton.cdiv(total, block),)
            if depth:
                return _combine_prefetch[grid](*common, *args, depth, num_warps=warps)
            return _combine_kernel[grid](*common, workspace_slot=selector, workspace_slots=slots,
                                         source_slot_stride=backing.stride(0), num_warps=warps)

        key = depth, block, warps
        graph, kernel = capture(run)
        graphs[key], outputs[key], compiled[key] = graph, output, kernel
    for slot in (1, 2, 0, 1):
        selector.fill_(slot)
        graphs[0, 256, 4].replay()
        for key, graph in graphs.items():
            graph.replay()
            assert_bitwise_equal(outputs[key], outputs[0, 256, 4])
    for (depth, block, warps), us in time_calls(graphs, seed).items():
        kernel = compiled[depth, block, warps]
        yield {"depth": depth, "block": block, "warps": warps, "combine_us": us,
               "n_regs": kernel.n_regs, "n_spills": kernel.n_spills, "shared": kernel.metadata.shared,
               "bitwise_equal": True}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    name, weights, cases = capture_checkpoint(args.model, args.corpus)
    with args.output.open("w", newline="") as file:
        writer = None
        for (split, size), layers in cases.items():
            if size not in (512, 2048):
                continue
            for layer, tensors in layers.items():
                for stats in compare(tensors, weights[layer], 983 + layer):
                    row = {"model": name, "split": split, "tokens": size, "layer": layer, **stats}
                    if writer is None:
                        writer = csv.DictWriter(file, row)
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(name, split, size, layer, flush=True)


if __name__ == "__main__":
    main()
