"""Check online alphabet encoding on mixed and partial assignment windows."""

import numpy as np
import torch

from experiments.compact_moe_route.alphabet_builder import prepare_alphabet_cutoffs
from experiments.compact_moe_route.bench_cutoff_alphabet import check
from experiments.compact_moe_route.bench_routing_storage import maps
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from moe_forward import combine


@torch.inference_mode()
def verify():
    rng = np.random.default_rng(19)
    checks = 0
    for _ in range(2):
        scores = rng.random((1024 + 13, 256))
        scores[256:512, 16:] -= 1
        scores[512:1024, :16] += 0.75
        scores[1024:, 16:] -= 1
        ids = np.argpartition(scores, -8, axis=1)[:, -8:]
        x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
        order = torch.argsort(x.flatten(), stable=True)
        inverse = torch.argsort(order).int()
        source = torch.randn((x.numel(), 128), device="cuda", dtype=torch.float16)
        probs = torch.full_like(x, 0.125, dtype=torch.float16)
        expected = combine(source, inverse, probs, token_tiles=True)
        for bits in (1, 2, 3):
            words, _, counts = check(ids, 256, bits, 2048)
            assert all(counts), (bits, counts)
            for separate in (False, True):
                route = prepare_alphabet_cutoffs(x, 256, rank_bits=bits, window=2048, separate_residues=separate)
                torch.testing.assert_close(route.words.cpu(), torch.from_numpy(words), atol=0, rtol=0)
                select, rank = maps(x, route)
                torch.testing.assert_close(select(), (order // 8).int(), atol=0, rtol=0)
                torch.testing.assert_close(rank(), inverse, atol=0, rtol=0)
                out = combine_bitmap(source, None, probs, route, block=128, schedule="parallel_ranks")
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
                checks += 1
    print(f"{checks} online mixed-mode and partial-window checks matched the CPU words, both maps and fused combine")

    for experts, topk, residue in ((2, 1, 2), (20, 9, 3), (32, 8, 2)):
        ids = torch.rand((413, experts), device="cuda").topk(topk).indices.int()
        order = torch.argsort(ids.flatten(), stable=True)
        route = prepare_alphabet_cutoffs(ids, experts, rank_bits=residue, window=2048, separate_residues=True)
        select, rank = maps(ids, route)
        torch.testing.assert_close(select(), (order // topk).int(), atol=0, rtol=0)
        torch.testing.assert_close(rank(), torch.argsort(order).int(), atol=0, rtol=0)
    print("Small alphabet, narrow tile alignment fallback, and ordinary tile shapes matched both maps")


@torch.inference_mode()
def verify_bounded_replay():
    rng = np.random.default_rng(41)
    scores = rng.random((1024 + 13, 256))
    plain = np.argpartition(scores, -8, axis=1)[:, -8:].copy()
    scores[256:512, 16:] -= 1
    scores[512:1024, :16] += 0.75
    mixed = np.argpartition(scores, -8, axis=1)[:, -8:].copy()
    scores[:, :16] += 4
    narrow = np.argpartition(scores, -8, axis=1)[:, -8:].copy()
    ids = torch.as_tensor(plain, device="cuda", dtype=torch.int32)
    source = torch.randn((ids.numel(), 128), device="cuda", dtype=torch.float16)
    weights = torch.full_like(ids, 0.125, dtype=torch.float16)
    replays = 0
    for window in (2048, 16384):
        for bits in (2, 3):
            def build():
                return prepare_alphabet_cutoffs(
                    ids, 256, rank_bits=bits, window=window, separate_residues=True, bounded=True,
                )

            build()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                route = build()
                select, rank = maps(ids, route)
                selected = select().clone()
                ranked = rank().clone()
                output = combine_bitmap(source, None, weights, route, block=128, schedule="parallel_ranks")
            assert route.words.numel() == (ids.numel() * (8 + bits) + 31) // 32 + 1
            modes = set()
            for values in (plain, mixed, narrow, plain):
                ids.copy_(torch.as_tensor(values, device=ids.device, dtype=ids.dtype))
                graph.replay()
                words, directory, _ = check(values, 256, bits, window)
                start = route.words[0].item()
                modes.add(bool(start))
                assert start == (1 + len(words) if len(directory) else 0)
                torch.testing.assert_close(route.words[1:1 + len(words)].cpu(), torch.from_numpy(words), rtol=0, atol=0)
                order = torch.argsort(ids.flatten(), stable=True)
                inverse = torch.argsort(order).int()
                torch.testing.assert_close(selected, (order // 8).int(), rtol=0, atol=0)
                torch.testing.assert_close(ranked, inverse, rtol=0, atol=0)
                expected = combine(source, inverse, weights, token_tiles=True)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                replays += 1
            assert modes == {False, True}
    print(f"{replays} bounded graph replays switched between plain and recoded payloads with exact maps and combine")


if __name__ == "__main__":
    verify()
    verify_bounded_replay()
