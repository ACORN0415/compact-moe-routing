"""Paired CUDA Graph timing of order-free routes against slot-ordered baselines.

Formats, all on the same real routes:
  explicit    stable sort, int32 gather and slot-to-row maps, fused combine
  checkpoint  token-window checkpoints over the borrowed router IDs
  mask        expert mask per token + checkpoints (experts <= 32)
  combinadic  bit-packed combinadic ranks + checkpoints
  staged      combinadic ranks decoded once per lookup into a UInt8/Int16 ID
              workspace, then the slot-ordered checkpoint kernels
  alphabet    staged combinadic ranks over each window's active experts
  delta       staged route coding each token against the previous one

Stages are timed separately inside CUDA Graphs: preparation, the FC1 gather
map, and the weighted combine of BF16 expert rows. Each round runs every
format in a rotated order and repeats the first format as a same-code
control. GPU telemetry is recorded before and after each round. The run
aborts before timing if the GPU is not idle; see --max-util.
"""

import argparse
import csv
import statistics
import subprocess
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route import alphabet_route, delta_route
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.combinadic_route import (
    combine_combinadic_route, combine_staged, expand_combinadic_route, expand_staged, prepare_combinadic_route,
    workspace_dtype,
)
from experiments.compact_moe_route.id_entropy import load_granite, load_qwen
from experiments.compact_moe_route.mask_route import combine_mask_route, expand_mask_route, prepare_mask_route


def telemetry():
    fields = "utilization.gpu,utilization.decoder,clocks.sm"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip().split(", ")
    return {"gpu_pct": int(out[0]), "decoder_pct": int(out[1]), "sm_mhz": int(out[2])}


def idle(samples, max_util):
    readings = []
    for _ in range(samples):
        readings.append(telemetry())
        time.sleep(1)
    return all(r["gpu_pct"] <= max_util and r["decoder_pct"] == 0 for r in readings), readings


@triton.jit
def _explicit_combine(source, rows, probs, output, source_stride, tokens, top_k: tl.constexpr,
                      hidden: tl.constexpr, tile_tokens: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0) * tile_tokens + tl.arange(0, tile_tokens)
    col = tl.program_id(1) * block + tl.arange(0, block)
    active = token < tokens
    valid = active[:, None] & (col[None, :] < hidden)
    acc = tl.zeros((tile_tokens, block), tl.float32)
    for i in tl.static_range(top_k):
        row = tl.load(rows + token * top_k + i, active, 0)
        value = tl.load(source + row[:, None].to(tl.int64) * source_stride + col[None, :], valid, 0)
        weight = tl.load(probs + token * top_k + i, active, 0)
        acc = tl.fma(value.to(tl.float32), weight[:, None].to(tl.float32), acc)
    tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], acc, valid)


class Explicit:
    def __init__(self, ids, probs, experts):
        self.ids, self.probs, self.experts = ids, probs, experts

    def prepare(self):
        flat = self.ids.view(-1)
        order = torch.sort(flat, stable=True).indices
        rows = torch.empty(order.numel(), dtype=torch.int32, device=order.device)
        rows.scatter_(0, order, torch.arange(order.numel(), dtype=torch.int32, device=order.device))
        gather = (order // self.ids.shape[1]).int()
        counts = torch.zeros(self.experts, dtype=torch.int32, device=flat.device)
        offsets = counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int32)).cumsum(0, dtype=torch.int32)
        return gather, rows, offsets

    def gather(self, state):
        return state[0]

    def combine(self, state, source):
        tokens, top_k = self.ids.shape
        out = source.new_empty((tokens, source.shape[1]))
        _explicit_combine[(triton.cdiv(tokens, 8), triton.cdiv(source.shape[1], 128))](
            source, state[1], self.probs, out, source.stride(0), tokens, top_k, source.shape[1], 8, 128)
        return out

    def resident_bytes(self, state):
        return sum(t.nbytes for t in state)


class Checkpoint:
    def __init__(self, ids, probs, experts, window):
        self.ids, self.probs, self.experts, self.window = ids, probs, experts, window
        self.gather_out = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)

    def prepare(self):
        return prepare_checkpoints(self.ids, self.experts, window_tokens=self.window)

    def gather(self, route):
        return expand_checkpoints(self.ids, route, self.gather_out, expert_order=True)

    def combine(self, route, source):
        return combine_checkpoints(source, self.ids, self.probs, route)

    def resident_bytes(self, route):
        return route.offsets.nbytes + route.checkpoints.nbytes + self.ids.nbytes


class Mask:
    def __init__(self, ids, probs, experts, window):
        self.ids, self.probs, self.experts, self.window = ids, probs, experts, window

    def prepare(self):
        return prepare_mask_route(self.ids, self.probs, self.experts, window_tokens=self.window)

    def gather(self, route):
        return expand_mask_route(route, expert_order=True)

    def combine(self, route, source):
        return combine_mask_route(source, route)

    def resident_bytes(self, route):
        return route.masks.nbytes + route.offsets.nbytes + route.checkpoints.nbytes


class Combinadic:
    def __init__(self, ids, probs, experts, window):
        self.ids, self.probs, self.experts, self.window = ids, probs, experts, window

    def prepare(self):
        return prepare_combinadic_route(self.ids, self.probs, self.experts, window_tokens=self.window)

    def gather(self, route):
        return expand_combinadic_route(route, self.ids.shape[0], expert_order=True)

    def combine(self, route, source):
        return combine_combinadic_route(source, route, self.ids.shape[0])

    def resident_bytes(self, route):
        return -(-route.rank_bits * self.ids.shape[0] // 8) + route.offsets.nbytes + route.checkpoints.nbytes


class Staged(Combinadic):
    def __init__(self, ids, probs, experts, window):
        super().__init__(ids, probs, experts, window)
        self.workspace = torch.empty(ids.shape, dtype=workspace_dtype(experts), device=ids.device)
        self.gather_out = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)

    def gather(self, route):
        return expand_staged(route, self.ids.shape[0], expert_order=True, workspace=self.workspace,
                             destination=self.gather_out)

    def combine(self, route, source):
        return combine_staged(source, route, self.ids.shape[0], workspace=self.workspace)


class Alphabet:
    def __init__(self, ids, probs, experts, window):
        self.ids, self.probs, self.experts, self.window = ids, probs, experts, window
        windows = -(-ids.shape[0] // window)
        self.workspace = torch.empty(ids.shape, dtype=workspace_dtype(experts), device=ids.device)
        self.gather_out = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
        self.alphabet = torch.empty((windows, experts), dtype=torch.int32, device=ids.device)
        self.sizes = torch.empty(windows + 1, dtype=torch.int32, device=ids.device)

    def prepare(self):
        return alphabet_route.prepare_alphabet_route(self.ids, self.probs, self.experts, window_tokens=self.window)

    def gather(self, route):
        return alphabet_route.expand_alphabet(route, self.ids.shape[0], expert_order=True, workspace=self.workspace,
                                              destination=self.gather_out, alphabet=self.alphabet, sizes=self.sizes)

    def combine(self, route, source):
        return alphabet_route.combine_alphabet(source, route, self.ids.shape[0], workspace=self.workspace,
                                               alphabet=self.alphabet, sizes=self.sizes)

    def resident_bytes(self, route):
        return alphabet_route.resident_bytes(route)


class Delta(Alphabet):
    def prepare(self):
        return delta_route.prepare_delta_route(self.ids, self.probs, self.experts, window_tokens=self.window)

    def gather(self, route):
        return delta_route.expand_delta(route, self.ids.shape[0], expert_order=True, workspace=self.workspace,
                                        destination=self.gather_out, alphabet=self.alphabet, sizes=self.sizes)

    def combine(self, route, source):
        return delta_route.combine_delta(source, route, self.ids.shape[0], workspace=self.workspace,
                                         alphabet=self.alphabet, sizes=self.sizes)

    def resident_bytes(self, route):
        return delta_route.resident_bytes(route)


def graph_us(fn, reps, replays):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(replays):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / reps)
    return statistics.median(times)


def prepare_peak(fmt):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    state = fmt.prepare()
    torch.cuda.synchronize()
    return state, torch.cuda.max_memory_allocated() - before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 11, 23])
    parser.add_argument("--qwen-layers", type=int, nargs="+", default=[3, 19, 35])
    parser.add_argument("--qwen-tokens", type=int, default=4096)
    parser.add_argument("--windows", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reps", type=int, default=32)
    parser.add_argument("--replays", type=int, default=15)
    parser.add_argument("--max-util", type=int, default=5)
    parser.add_argument("--idle-samples", type=int, default=30)
    parser.add_argument("--formats", nargs="+", help="only these format labels (explicit is always kept)")
    parser.add_argument("--force", action="store_true", help="time even if the GPU is not idle")
    args = parser.parse_args()
    ok, readings = idle(args.idle_samples, args.max_util)
    if not ok and not args.force:
        raise SystemExit(f"GPU not idle, timing deferred: {readings}")
    cases = []
    if args.granite:
        for model, layer, part, ids, experts, probs in load_granite(args.granite, with_probs=True):
            if layer in args.layers:
                cases.append((model, layer, part, ids, probs, experts, 1024))
    if args.qwen:
        g = torch.Generator().manual_seed(0)
        for model, layer, part, ids, experts in load_qwen(args.qwen, args.qwen_tokens):
            if layer in args.qwen_layers:
                cases.append((model, layer, part, ids, torch.rand(ids.shape, generator=g).softmax(-1).half(), experts, 2048))
    rows = []
    for model, layer, part, ids, probs, experts, hidden in cases:
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        source = torch.randn(ids.numel(), hidden, device="cuda", dtype=torch.bfloat16)
        formats = {"explicit": Explicit(ids, probs, experts)}
        for w in args.windows:
            formats[f"checkpoint{w}"] = Checkpoint(ids, probs, experts, w)
            if experts <= 32:
                formats[f"mask{w}"] = Mask(ids, probs, experts, w)
            formats[f"combinadic{w}"] = Combinadic(ids, probs, experts, w)
            formats[f"staged{w}"] = Staged(ids, probs, experts, w)
            formats[f"alphabet{w}"] = Alphabet(ids, probs, experts, w)
            formats[f"delta{w}"] = Delta(ids, probs, experts, w)
        if args.formats:
            formats = {k: v for k, v in formats.items() if k == "explicit" or k in args.formats}
        labels = list(formats)
        for r in range(args.rounds):
            order = labels[r % len(labels):] + labels[:r % len(labels)]
            if r % 2:
                order = order[::-1]
            order = order + [order[0] + "#control"]
            before = telemetry()
            for position, label in enumerate(order):
                fmt = formats[label.split("#")[0]]
                state, peak = prepare_peak(fmt)
                rows.append({
                    "model": model, "layer": layer, "part": part, "tokens": ids.shape[0], "experts": experts,
                    "top_k": ids.shape[1], "hidden": hidden, "format": label, "round": r, "position": position,
                    "resident_bytes": fmt.resident_bytes(state), "prepare_peak_bytes": peak,
                    "prepare_us": graph_us(fmt.prepare, args.reps, args.replays),
                    "gather_us": graph_us(lambda: fmt.gather(state), args.reps, args.replays),
                    "combine_us": graph_us(lambda: fmt.combine(state, source), args.reps, args.replays),
                    **{f"before_{k}": v for k, v in before.items()},
                })
                print(rows[-1], flush=True)
            after = telemetry()
            for row in rows[-len(order):]:
                row.update({f"after_{k}": v for k, v in after.items()})
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
