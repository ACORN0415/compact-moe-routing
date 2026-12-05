"""Compare physical route sizes, GPU preparation, and both mapping directions."""

import argparse
import csv
from pathlib import Path

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import _bitmap_token_select
from experiments.compact_moe_route.bench import bytes_used, capture
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.bitmap_route import BitmapRoute, _rank, prepare_bitmap
from moe_forward import prepare_route


@triton.jit
def _copy_map(source, destination, size: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(source + index, index < size, 0)
    tl.store(destination + index, value, index < size)


@triton.jit
def _select_map(source, words, bases, ends, destination, size: tl.constexpr,
                word_count: tl.constexpr,
                sample_words: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(0)
    start = tl.load(ends + expert - 1, expert > 0, 0)
    end = tl.load(ends + expert)
    for step in range(tl.cdiv(end - start, block)):
        row = start + step * block + tl.arange(0, block)
        if source is None:
            token = _bitmap_token_select(words, bases, expert, row, row < end, word_count, sample_words)
        else:
            token = tl.load(source + row, row < end, 0)
        tl.store(destination + row, token, (row < end) & (row < size))


@triton.jit
def _rank_map(ids, words, bases, destination, size: tl.constexpr, top_k: tl.constexpr,
              word_count: tl.constexpr, sample_words: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    expert = tl.load(ids + index, index < size, 0).to(tl.int32)
    row = _rank(words, bases, expert, index // top_k, word_count, index < size, sample_words)
    tl.store(destination + index, row, index < size)


def maps(ids, route):
    size = ids.numel()
    block = 128
    grid = (triton.cdiv(size, block),)
    output = torch.empty(size, dtype=torch.int32, device=ids.device)
    if isinstance(route, BitmapRoute):
        def select():
            _select_map[(route.offsets.numel(),)](
                None, route.words, route.bases, route.offsets, output, size,
                route.words.shape[1], route.sample_words, block,
            )
            return output

        def rank():
            _rank_map[grid](
                ids, route.words, route.bases, output, size, ids.shape[1], route.words.shape[1],
                route.sample_words, block,
            )
            return output
    else:
        def select():
            _select_map[(route.offsets.numel(),)](
                route.tokens, None, None, route.offsets, output, size, 0, 1, block,
            )
            return output

        def rank():
            _copy_map[grid](route.inverse, output, size, block)
            return output
    return select, rank


def measure(ids, experts, samples, seed):
    calls = {"mixed_arrays": lambda: prepare_route(ids, experts, index_layout="mixed", kernel_sort=True)}
    for sample in (1, *samples):
        name = "bitmap" if sample == 1 else f"bitmap_sample_{sample}"
        calls[name] = lambda sample=sample: prepare_bitmap(ids, experts, implicit_gather=True, sample_words=sample)
    captured = {name: capture(call) for name, call in calls.items()}
    prepare_us = time_calls({name: graph for name, (graph, _) in captured.items()}, seed)
    reference = captured["mixed_arrays"][1]
    select_graphs, rank_graphs = {}, {}
    rows = {}
    for name, (_, route) in captured.items():
        torch.testing.assert_close(route.offsets, reference.offsets, rtol=0, atol=0)
        select, rank = maps(ids, route)
        select_graphs[name], selected = capture(select)
        select_graphs[name].replay()
        torch.testing.assert_close(selected, reference.tokens.to(torch.int32), rtol=0, atol=0)
        rank_graphs[name], ranked = capture(rank)
        rank_graphs[name].replay()
        torch.testing.assert_close(ranked, reference.inverse.flatten().to(torch.int32), rtol=0, atol=0)
        rows[name] = dict(method=name, metadata_bytes=bytes_used(route), prepare_us=prepare_us[name],
                          prepare_peak_bytes=peak_bytes(calls[name]), maps_equal=True)
    select_us = time_calls(select_graphs, seed + 1)
    rank_us = time_calls(rank_graphs, seed + 2)
    for name, row in rows.items():
        yield {**row, "select_us": select_us[name], "rank_us": rank_us[name]}


def synthetic_ids(tokens, experts, top_k, pattern, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, experts, device="cuda", generator=rng)
    if pattern == "clustered":
        token_blocks = torch.arange(tokens, device="cuda") // 128
        favored = token_blocks[:, None] * max(1, experts // 8) % experts
        distance = (torch.arange(experts, device="cuda")[None, :] - favored) % experts
        scores += (distance < min(experts, max(2 * top_k, experts // 4))).to(scores.dtype)
    return scores.topk(top_k).indices


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(33, 128, 513, 2048, 8192))
    parser.add_argument("--experts", type=int, nargs="+", default=(32, 64, 128))
    parser.add_argument("--top-k", type=int, nargs="+", default=(2, 4, 8))
    parser.add_argument("--patterns", nargs="+", choices=("uniform", "clustered"), default=("uniform", "clustered"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(47, 53))
    parser.add_argument("--sample-words", type=int, nargs="+", choices=(2, 4, 8), default=(2, 4, 8))
    args = parser.parse_args()
    with args.output.open("w", newline="") as file:
        writer = None
        for tokens in args.tokens:
            for experts in args.experts:
                if triton.cdiv(tokens, 32) * experts > 16384:
                    continue
                for top_k in args.top_k:
                    for pattern in args.patterns:
                        for seed in args.seeds:
                            ids = synthetic_ids(tokens, experts, top_k, pattern, seed)
                            for row in measure(ids, experts, args.sample_words, seed):
                                row = dict(tokens=tokens, experts=experts, top_k=top_k, pattern=pattern,
                                           seed=seed, **row)
                                if writer is None:
                                    writer = csv.DictWriter(file, fieldnames=row)
                                    writer.writeheader()
                                writer.writerow(row)
                            file.flush()


if __name__ == "__main__":
    main()
