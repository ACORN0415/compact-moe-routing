"""Isolate the cost of eliminating the FP16 FC2 panel in tiny-batch decode."""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.decode_slots import project
from src.moe_forward import combine


@triton.jit
def _batched_down(
    a, w, ids, probs, out, hidden, intermediate, stride_we, stride_wk, stride_wn,
    TOP_K: tl.constexpr, SLOTS: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, STORE_ROWS: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    slot = tl.arange(0, SLOTS)
    row = tl.arange(0, BLOCK_M)
    rk = tl.arange(0, BLOCK_K)
    assignment = token * TOP_K + slot
    expert = tl.load(ids + assignment, slot < TOP_K, 0).to(tl.int64)
    a_ptr = a + (assignment[:, None, None] * intermediate + rk[None, None, :] + 0 * row[None, :, None])
    w_ptr = w + expert[:, None, None] * stride_we + rk[None, :, None] * stride_wk + col[None, None, :] * stride_wn
    acc = tl.zeros((SLOTS, BLOCK_M, BLOCK_N), tl.float32)
    for block in range(tl.cdiv(intermediate, BLOCK_K)):
        k_mask = rk < intermediate - block * BLOCK_K
        x = tl.load(a_ptr, (slot[:, None, None] < TOP_K) & (row[None, :, None] == 0)
                    & k_mask[None, None, :], other=0)
        weight = tl.load(w_ptr, k_mask[None, :, None] & (col[None, None, :] < hidden), other=0)
        acc = tl.dot(x, weight, acc)
        a_ptr += BLOCK_K
        w_ptr += BLOCK_K * stride_wk
    values = tl.gather(acc, tl.zeros((SLOTS, 1, BLOCK_N), tl.int32), 1).reshape(SLOTS, BLOCK_N).to(tl.float16)
    if STORE_ROWS:
        tl.store(out + assignment[:, None] * hidden + col[None, :], values,
                 (slot[:, None] < TOP_K) & (col[None, :] < hidden))
    else:
        merged = tl.zeros((BLOCK_N,), tl.float32)
        for j in tl.static_range(TOP_K):
            value = tl.gather(values, tl.full((1, BLOCK_N), j, tl.int32), 0).reshape(BLOCK_N)
            prob = tl.load(probs + token * TOP_K + j)
            merged = tl.fma(value.to(tl.float32), prob.to(tl.float32), merged)
        tl.store(out + token * hidden + col, merged, col < hidden)


def batched_down(a, w, ids, probs, config, *, store_rows):
    cols, warps, stages = config
    batch, top_k = ids.shape
    _, intermediate, hidden = w.shape
    out = a.new_empty((batch * top_k if store_rows else batch, hidden))
    _batched_down[(batch, triton.cdiv(hidden, cols))](
        a, w, ids, probs, out, hidden, intermediate, *w.stride(),
        top_k, triton.next_power_of_2(top_k), cols, 16, 32, store_rows,
        num_warps=warps, num_stages=stages,
    )
    return out


CONFIGS = ((16, 4, 1), (16, 4, 2), (16, 8, 2), (32, 4, 1), (32, 4, 2), (32, 8, 2), (64, 8, 2))


def benchmark(batch, experts, hidden, intermediate, args):
    top_k = 8
    opts = {"device": "cuda", "dtype": torch.float16}
    ids = torch.rand((batch, experts), device="cuda").topk(top_k, dim=-1).indices
    a = torch.randn((batch * top_k, intermediate), **opts) * 0.1
    weights = (torch.randn((experts, hidden, intermediate), **opts) * 0.1).transpose(1, 2)
    probs = torch.rand((batch, top_k), **opts)

    def stock_fc2(method):
        return project(a, weights, ids, 16, swiglu=False, method=method)

    stock = ("expert_scan", 128, 4, 3)
    reference = stock_fc2(stock[0])
    calls = {(method, 128, 4, 3): lambda m=method: combine(stock_fc2(m), None, probs)
             for method in ("expert_scan", "direct_slots")}
    for config in CONFIGS:
        partial = batched_down(a, weights, ids, probs, config, store_rows=True)
        assert_bitwise_equal(partial, reference)
        calls[("batched_dot", *config)] = lambda c=config: combine(
            batched_down(a, weights, ids, probs, c, store_rows=True), None, probs,
        )
        calls[("fused", *config)] = lambda c=config: batched_down(
            a, weights, ids, probs, c, store_rows=False,
        )
        del partial
    del reference
    graphs = {key: capture(call) for key, call in calls.items()}
    for graph, output in graphs.values():
        graph.replay()
        assert_bitwise_equal(output, graphs[stock][1])
    peaks = {key: peak_bytes(call) for key, call in calls.items()}
    for repeat in range(args.samples):
        times = time_graphs(graphs, args.seed + repeat, 1, args.replays)
        for key, micros in times.items():
            method, block_n, warps, stages = key
            yield {
                "batch": batch, "experts": experts, "hidden": hidden, "intermediate": intermediate,
                "top_k": top_k, "seed": args.seed, "repeat": repeat, "replays": args.replays,
                "method": method, "block_n": block_n, "warps": warps, "stages": stages,
                "gpu_us": micros, "incremental_peak_bytes": peaks[key],
                "fc2_panel_bytes": 0 if method == "fused" else batch * top_k * hidden * 2,
                "bitwise_equal": True,
            }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=529)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--replays", type=int, default=10)
    args = parser.parse_args()
    if min(args.samples, args.replays) < 1:
        parser.error("Use positive samples and replays")
    torch.manual_seed(args.seed)
    rows = []
    for experts, hidden, intermediate in ((32, 1024, 512), (64, 2048, 1024)):
        for batch in (1, 4):
            rows.extend(benchmark(batch, experts, hidden, intermediate, args))
        write_csv(args.output, rows)


if __name__ == "__main__":
    main()
