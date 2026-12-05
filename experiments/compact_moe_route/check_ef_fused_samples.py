"""Validate fused Elias–Fano sample construction and graph replay on CUDA."""

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.bench_routing_storage import maps
from experiments.compact_moe_route.ef_cutoffs import _sample_offset
from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse


@triton.jit
def unpack(samples, positions, width: tl.constexpr, n: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    valid = i < n
    position = _sample_offset(samples, i, valid, width, True, n)
    tl.store(positions + i, position, valid)


@torch.inference_mode()
def check_graph_replays():
    gen = torch.Generator(device="cuda").manual_seed(47)
    checks = active = 0
    for tokens, experts in ((129, 32), (2051, 19), (4096, 64), (12288, 256), (16384, 16)):
        ids = torch.empty((tokens, 8), device="cuda", dtype=torch.int32)
        ids.copy_(torch.rand((tokens, experts), generator=gen, device="cuda").topk(8).indices)
        for interval in (8, 16, 32):
            for reverse in (False, True):
                opts = dict(rank_bits=2, ef_cutoffs=interval, ef_bidirectional=reverse, ef_low_probes=8)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    route = prepare_windowed_inverse(ids, experts, **opts, ef_grouped_samples=True, ef_fused_samples=True)
                    select, rank = maps(ids, route)
                    selected = select().clone()
                    inverse = rank().clone()
                    if abs(route.cutoff_interval) & 512:
                        active += 1
                        offsets = torch.empty(route.group_tokens, device="cuda", dtype=torch.int32)
                        unpack[(triton.cdiv(offsets.numel(), 128),)](
                            route.cutoff_samples, offsets, interval, offsets.numel(),
                        )
                for bias in (0, 2):
                    scores = torch.rand((tokens, experts), generator=gen, device="cuda")
                    if bias:
                        scores[:, :max(8, experts // 4)] += bias
                    ids.copy_(scores.topk(8).indices)
                    graph.replay()
                    order = torch.argsort(ids.flatten(), stable=True)
                    torch.testing.assert_close(selected, (order // 8).int(), rtol=0, atol=0)
                    torch.testing.assert_close(inverse, torch.argsort(order).int(), rtol=0, atol=0)
                    if abs(route.cutoff_interval) & 512:
                        first = prepare_windowed_inverse(ids, experts, **opts, ef_count_samples=True)
                        reference = first.cutoff_samples.int()
                        if abs(first.cutoff_interval) & 256:
                            reference += interval * torch.arange(reference.numel(), device="cuda", dtype=torch.int32)
                        torch.testing.assert_close(offsets, reference, rtol=0, atol=0)
                    checks += 1
    print(f"{checks} CUDA graph replays matched the maps and sample positions, {active} fused configurations")


@torch.inference_mode()
def check_large_directory():
    ids = torch.rand((16384, 31), device="cuda").topk(8).indices.int()
    order = torch.argsort(ids.flatten(), stable=True)
    route = prepare_windowed_inverse(
        ids, 31, rank_bits=1, ef_cutoffs=8, ef_bidirectional=True,
        ef_grouped_samples=True, ef_fused_samples=True,
    )
    assert (abs(route.cutoff_interval) & 512) and route.group_tokens == 15872
    select, rank = maps(ids, route)
    torch.testing.assert_close(select(), (order // 8).int(), atol=0, rtol=0)
    torch.testing.assert_close(rank(), torch.argsort(order).int(), atol=0, rtol=0)
    print("65,535-cutoff route with 15,872 samples matched both maps")


@torch.inference_mode()
def check_adjusted_splits():
    gen = torch.Generator(device="cuda").manual_seed(47)
    tests = 0
    for tokens, experts, residue in ((31, 8, 2), (257, 13, 3), (2051, 32, 2),
                                     (4097, 224, 2), (16384, 63, 1)):
        ids = torch.rand((tokens, experts), device="cuda", generator=gen).topk(8).indices.int()
        order = torch.argsort(ids.flatten(), stable=True)
        reference = (order // 8).int(), torch.argsort(order).int()
        count = (tokens * 8 - 1) >> residue
        universe = experts * triton.cdiv(tokens, 1 << residue)
        default = (universe // count).bit_length() - 1
        for change in (-1, 0, 1):
            for reverse in (False, True):
                route = prepare_windowed_inverse(
                    ids, experts, rank_bits=residue, ef_cutoffs=8, ef_bidirectional=reverse,
                    ef_grouped_samples=True, ef_fused_samples=True, ef_low_adjustment=change,
                )
                assert route.cutoff_bits == max(0, default + change)
                for lookup, expected in zip(maps(ids, route), reference, strict=True):
                    torch.testing.assert_close(lookup(), expected, atol=0, rtol=0)
                tests += 1

    ids = torch.rand((16384, 1000), device="cuda", generator=gen).topk(32).indices.int()
    order = torch.argsort(ids.flatten(), stable=True)
    route = prepare_windowed_inverse(ids, 1000, rank_bits=1, ef_cutoffs=8,
                                     ef_low_adjustment=-1, ef_bidirectional=True)
    select, rank = maps(ids, route)
    torch.testing.assert_close(select(), (order // 32).int(), atol=0, rtol=0)
    torch.testing.assert_close(rank(), torch.argsort(order).int(), atol=0, rtol=0)
    print(f"{tests + 1} adjusted-split cases matched both maps")


if __name__ == "__main__":
    check_graph_replays()
    check_large_directory()
    check_adjusted_splits()
