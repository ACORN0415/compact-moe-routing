"""Measure a tree FP32 combine with an exact FP16 rounding certificate."""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_workspace import time_calls
from src.moe_forward import _combine_kernel, prepare_route


@triton.jit
def _ordered_sum(value, weight, block: tl.constexpr):
    sequential = tl.full((block,), 0, tl.float32)
    for order in tl.static_range(8):
        selector = tl.full((1, block), order, tl.int32)
        x = tl.gather(value, selector, axis=0).reshape((block,))
        prob = tl.gather(weight, selector, axis=0).reshape((block,))
        sequential = tl.fma(x, prob, sequential)
    return sequential


@triton.jit
def _tree_combine(source, inverse, probabilities, output, total, source_stride, output_stride,
                  width: tl.constexpr, block: tl.constexpr, mode: tl.constexpr, fallback_mask=None):
    index = tl.program_id(0) * block + tl.arange(0, block)
    token, column = index // width, index % width
    live = index < total
    slots = tl.arange(0, 8)
    assignment = token[None, :] * 8 + slots[:, None]
    row = tl.load(inverse + assignment, live[None, :], 0).to(tl.int64)
    value = tl.load(source + row * source_stride + column[None, :], live[None, :], 0).to(tl.float32)
    weight = tl.load(probabilities + assignment, live[None, :], 0).to(tl.float32)
    terms = value * weight
    total_tree = tl.sum(terms, axis=0)
    if mode == "certified":
        # Binary16 products are exact and normal in FP32, apart from zero.
        # With eight terms, summation error in either order is less than
        # 8 * 2^-24 times the sum of absolute products, hence < 64 * u * max.
        # The 256 * u margin also covers rounding the two FP32 endpoints.
        max_product = tl.max(tl.abs(terms), axis=0)
        finite = tl.sum((tl.abs(terms) < float("inf")).to(tl.int32), axis=0) == 8
        margin = max_product * 0.0000152587890625  # 2^-16
        lower = (total_tree - margin).to(tl.float16)
        upper = (total_tree + margin).to(tl.float16)
        exact = lower.to(tl.int16, bitcast=True) == upper.to(tl.int16, bitcast=True)
        exact = exact & (lower != 0) & (tl.abs(lower) < float("inf"))
        fallback = live & (~exact | ~finite)
        if tl.sum(fallback.to(tl.int32), axis=0) > 0:
            sequential = _ordered_sum(value, weight, block)
            result = tl.where(fallback, sequential.to(tl.float16), lower)
        else:
            result = lower
        if fallback_mask is not None:
            tl.store(fallback_mask + index, fallback, live)
    elif mode == "prefetch":
        result = _ordered_sum(value, weight, block).to(tl.float16)
    else:
        result = total_tree.to(tl.float16)
    tl.store(output + token.to(tl.int64) * output_stride + column, result, live)


def compare(source, inverse, probabilities, activation, panel, seed):
    if source.dtype != torch.float16 or probabilities.dtype != torch.float16 or probabilities.shape[1] != 8:
        raise ValueError("The error envelope assumes eight products from FP16 inputs")
    outputs = {}
    graphs = {}
    registrations = {}
    total = activation.shape[0] * panel
    variants = ("serial", "prefetch", "tree", "certified")
    configs = ((64, 1), (128, 1), (128, 2), (256, 4))

    def run(mode, out, block, warps, fallback_mask=None):
        grid = (triton.cdiv(total, block),)
        common = (source, inverse, probabilities, out, total, source.stride(0), out.stride(0), panel)
        if mode == "serial":
            return _combine_kernel[grid](*common, 8, block, num_warps=warps)
        return _tree_combine[grid](*common, block, mode, fallback_mask, num_warps=warps)

    for mode in variants:
        for block, warps in configs:
            output = torch.empty_like(activation)[:, :panel]
            graph, compiled = capture(lambda: run(mode, output, block, warps))
            key = mode, block, warps
            outputs[key], graphs[key], registrations[key] = output, graph, compiled
    for graph in graphs.values():
        graph.replay()

    reference = outputs["serial", 256, 4]
    flagged = torch.empty((activation.shape[0], panel), device=activation.device, dtype=torch.bool)
    run("certified", outputs["certified", 256, 4], 256, 4, flagged)
    count = flagged.sum().item()
    times = time_calls(graphs, seed)
    for (mode, block, warps), us in times.items():
        key = mode, block, warps
        if mode != "tree":
            assert_bitwise_equal(outputs[key], reference)
        different = torch.count_nonzero(outputs[key].view(torch.int16) != reference.view(torch.int16)).item()
        compiled = registrations[key]
        yield {"mode": mode, "block": block, "warps": warps, "elements": total, "combine_us": us,
               "fallback_elements": count if mode == "certified" else None, "mismatches": different,
               "registers": compiled.n_regs, "spills": compiled.n_spills}


def check_rounding_edges():
    values = torch.tensor([
        [8192, 4, 2**-11, 2**-11, 0, 0, 0, 0],
        [-8192, -4, -2**-11, -2**-11, -0., -0., -0., -0.],
        [2**-24] + [0.] * 7,
        [-2**-24] + [-0.] * 7,
        [65504, 32, 0, 0, 0, 0, 0, 0],
        [-0.] * 8,
        [float("inf"), -float("inf")] + [0.] * 6,
        [float("nan")] + [0.] * 7,
        [float("inf")] + [0.] * 7,
    ], device="cuda", dtype=torch.float16)
    width = 32
    tokens, top_k = values.shape
    source = values.reshape(-1, 1).expand(-1, width).contiguous()
    inverse = torch.arange(source.shape[0], device=source.device, dtype=torch.int32)
    probabilities = torch.full_like(values, 0.125)
    probabilities[4].fill_(1)
    reference = torch.empty((tokens, width), device=source.device, dtype=source.dtype)
    result = torch.empty_like(reference)
    flags = torch.empty_like(reference, dtype=torch.bool)
    block = 64
    grid = (triton.cdiv(reference.numel(), block),)
    common = (reference.numel(), width, width, width)
    _combine_kernel[grid](source, inverse, probabilities, reference, *common, 8, block, num_warps=1)
    _tree_combine[grid](source, inverse, probabilities, result, *common, block, "certified", flags, num_warps=1)
    torch.testing.assert_close(torch.isnan(reference), torch.isnan(result))
    numeric = ~torch.isnan(reference)
    assert_bitwise_equal(reference[numeric], result[numeric])
    assert flags[[0, 1, 6, 7, 8]].all().item()
    assert reference[0, 0].item() == 1024.0


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", type=int, default=256, choices=(128, 256, 512))
    args = parser.parse_args()
    check_rounding_edges()
    name, weights, cases = capture_checkpoint(args.model, args.corpus)
    measurements = []
    for (split, size), layers in cases.items():
        if size not in (512, 2048):
            continue
        for layer, (a, ids, probs, _hf_output) in layers.items():
            up, down = weights[layer]
            route = prepare_route(ids, up.shape[0], kernel_sort=True, index_layout="mixed")
            activated = grouped_gemm_direct(a, up, route.offsets, token_ids=route.tokens, swiglu=True)
            source = grouped_gemm_direct(activated, down[..., :args.panel], route.offsets)
            measurements.extend(dict(model=name, split=split, tokens=size, layer=layer, panel=args.panel, **row)
                                for row in compare(source, route.inverse, probs, a, args.panel, 1009 + layer))
            print(name, split, size, layer, flush=True)
    write_csv(args.output, measurements)


if __name__ == "__main__":
    main()
