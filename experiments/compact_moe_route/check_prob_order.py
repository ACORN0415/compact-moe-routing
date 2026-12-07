"""Check that the probability-order route restores the router's exact tensors.

For every case the restored (tokens, top_k) IDs and probabilities must equal
the router's tensors bit for bit, the FC1 and rank maps must equal the stable
sort, and the combine must equal the slot-order reference bitwise. Granite
uses its real float16 probabilities. The Qwen trace has no probabilities, so
it gets float16 softmax values attached in descending slot order. Adversarial
cases use equal, unsorted and partly tied probabilities.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.compact_moe_route import alphabet_route, prob_order_route
from experiments.compact_moe_route.bench_checkpoint_route import stable_maps
from experiments.compact_moe_route.id_entropy import load_granite
from moe_forward import combine


def descending_probs(shape, experts, seed):
    """float16 softmax probabilities of each token's top-k logits, descending."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(shape[0], experts, generator=g) * 1.5
    return logits.softmax(-1).half().sort(1, descending=True).values[:, :shape[1]].contiguous()


def cases(qwen, granite, jetmoe=None):
    if jetmoe is not None:  # real bfloat16 router output of JetMoE-8B layer 0: 8 experts, top-2
        for route in torch.load(jetmoe, map_location="cpu"):
            yield "jetmoe", f"{route['split']}_{route['tokens']}", "real", route["ids"].contiguous(), \
                route["probabilities"].contiguous(), route["experts"], 1024
    for model, layer, split, ids, experts, probs in load_granite(granite, with_probs=True):
        yield model, f"{split}{layer}", "real", ids, probs, experts, 1024
        if layer in (0, 11, 23):
            yield model, f"{split}{layer}", "real_bfloat16", ids, probs.to(torch.bfloat16), experts, 1024
    layers = torch.tensor([json.loads(line)["layers"] for line in qwen.read_text().splitlines()], dtype=torch.int32)
    for layer in (0, 19, 39):
        for tokens in (2048, 12288):
            ids = layers[64:64 + tokens, layer].contiguous()
            yield "qwen36", f"layer{layer}", "softmax", ids, descending_probs(ids.shape, 256, layer), 256, 256
    ids = layers[64:64 + 2048, 19].contiguous()
    g = torch.Generator().manual_seed(5)
    yield "qwen36", "layer19", "all_equal", ids, torch.full(ids.shape, 0.125).half(), 256, 256
    yield "qwen36", "layer19", "all_equal_descending_ids", ids.sort(1, descending=True).values.contiguous(), \
        torch.full(ids.shape, 0.125).half(), 256, 256
    yield "qwen36", "layer19", "unsorted", ids, torch.rand(ids.shape, generator=g).half(), 256, 256
    coarse = (torch.rand(ids.shape, generator=g) * 4).floor().div(4).half().sort(1, descending=True).values
    yield "qwen36", "layer19", "coarse_ties", ids, coarse.contiguous(), 256, 256
    from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
    for _, sample, _, _, array, experts in count_sample_density_cases():
        ids = torch.as_tensor(array.copy(), dtype=torch.int32).contiguous()
        yield "synthetic", sample, "softmax", ids, descending_probs(ids.shape, experts, experts), experts, 256
    yield "synthetic", "single_token", "softmax", torch.tensor([[3, 1, 2, 0]], dtype=torch.int32), \
        torch.tensor([[0.4, 0.3, 0.2, 0.1]]).half(), 5, 64


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--jetmoe", type=Path, help="routes from capture_jetmoe_routes")
    parser.add_argument("--windows", type=int, nargs="+", default=[128, 512])
    args = parser.parse_args()
    rows = []
    for model, sample, kind, ids, probs, experts, hidden in cases(args.qwen, args.granite, args.jetmoe):
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        tokens, top_k = ids.shape
        expected = stable_maps(ids, experts)
        source = torch.randn(ids.numel(), hidden, device="cuda", dtype=probs.dtype,
                             generator=torch.Generator(device="cuda").manual_seed(17))
        reference = combine(source, expected[2], probs, token_tiles=True)
        tied = int((probs[:, :-1] == probs[:, 1:]).any(1).sum())
        descending = int((probs[:, :-1] >= probs[:, 1:]).all(1).sum())
        for window, set_code, tie_bits in [(w, c, b) for w in args.windows for c in ("alphabet", "mask", "ranked")
                                           if c == "alphabet" or experts <= 32 for b in (False, True)]:
            capacity = tokens if kind in ("all_equal", "all_equal_descending_ids", "unsorted", "coarse_ties") else None
            if kind == "real_bfloat16" and not tie_bits:  # with tie bits the default arena must hold bfloat16 too
                capacity = tokens // 4
            route = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window, capacity=capacity,
                                                              set_code=set_code, tie_bits=tie_bits)
            default = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window,
                                                                set_code=set_code, tie_bits=tie_bits)
            space = prob_order_route.workspaces(route, tokens)
            slot_ids, slot_probs = prob_order_route.restore(route, tokens, space)
            out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
            checks = {
                "ids_equal": torch.equal(slot_ids.int(), ids),
                "probs_bitwise": torch.equal(slot_probs.view(torch.int16), probs.view(torch.int16)),
                "fc1_equal": torch.equal(prob_order_route.expand_prob_order(route, tokens, space, out, expert_order=True),
                                         expected[1]),
                "rank_equal": torch.equal(prob_order_route.expand_prob_order(route, tokens, space, out, expert_order=False),
                                          expected[2]),
                "combine_bitwise": torch.equal(prob_order_route.combine_prob_order(source, route, tokens, space)
                                               .view(torch.int16), reference.view(torch.int16)),
                "offsets_equal": torch.equal(route.base.offsets, expected[0]),
            }
            in_place_peak = in_place_equal = ""
            # Reordering the caller's probability tensor in place must give the same route with a smaller peak.
            owned = probs.clone()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            moved = prob_order_route.prepare_prob_order_route(ids, owned, experts, window_tokens=window,
                                                              capacity=capacity, set_code=set_code,
                                                              tie_bits=tie_bits, in_place_probs=True)
            torch.cuda.synchronize()
            in_place_peak = torch.cuda.max_memory_allocated() - before
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            copied = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window,
                                                               capacity=capacity, set_code=set_code,
                                                               tie_bits=tie_bits)
            torch.cuda.synchronize()
            copy_peak = torch.cuda.max_memory_allocated() - before
            del copied
            used = min(int(route.count), route.exceptions.numel())
            if set_code == "mask":
                sets_equal = torch.equal(moved.base.masks, route.base.masks)
            elif set_code == "ranked":
                words = -(-tokens * route.base.width // 32)
                sets_equal = torch.equal(moved.base.words[:words], route.base.words[:words])
            else:
                words = -(-int(route.base.bit_offsets[-1]) // 32)
                sets_equal = torch.equal(moved.base.words[:words], route.base.words[:words]) \
                    and torch.equal(moved.base.bit_offsets, route.base.bit_offsets)
            in_place_equal = (
                moved.base.probs.data_ptr() == owned.data_ptr() and sets_equal
                and torch.equal(moved.base.probs.view(torch.int16), route.base.probs.view(torch.int16))
                and torch.equal(moved.base.checkpoints, route.base.checkpoints)
                and torch.equal(moved.count, route.count)
                and torch.equal(moved.exceptions[:used].sort().values, route.exceptions[:used].sort().values)
                and (route.flips is None or torch.equal(moved.flips, route.flips))
                and torch.equal(prob_order_route.restore(moved, tokens, space)[1].view(torch.int16),
                                probs.view(torch.int16)))
            count = int(route.count)
            rows.append(dict(model=model, sample=sample, probabilities=kind, tokens=tokens, experts=experts, top_k=top_k,
                             window=window, set_code=set_code, tie_bits=tie_bits,
                             flipped_tokens=0 if route.flips is None else sum(bin(w & 0xffffffff).count("1") for w in route.flips.tolist()),
                             descending_tokens=descending, tied_tokens=tied, exceptions=count,
                             default_capacity=default.exceptions.numel(),
                             fits_default_capacity=count <= default.exceptions.numel(),
                             set_route_bytes=prob_order_route.resident_bytes(route) - 4 * min(count, route.exceptions.numel()) - 4
                             - (0 if route.flips is None else route.flips.nbytes),
                             tie_bit_bytes=0 if route.flips is None else route.flips.nbytes,
                             prepare_peak_bytes=copy_peak, in_place_prepare_peak_bytes=in_place_peak,
                             in_place_equal=in_place_equal,
                             exception_bytes=4 * count,
                             resident_bytes=prob_order_route.resident_bytes(route),
                             uint8_ids_plus_checkpoints=ids.numel() + route.base.offsets.nbytes + route.base.checkpoints.nbytes,
                             packed_ids_plus_checkpoints=-(-ids.numel() * max(1, (experts - 1).bit_length()) // 8)
                             + route.base.offsets.nbytes + route.base.checkpoints.nbytes,
                             **checks, all_equal=all(checks.values()) and in_place_equal is not False))
            print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(not r["all_equal"] for r in rows))


if __name__ == "__main__":
    main()
