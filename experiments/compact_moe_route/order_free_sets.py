"""Order-free token expert sets: fixed-width combinadic and mask codes.

A top-k router emits each token's experts in score order. The expert-major
rows (stable in token order) do not depend on that slot order. Only the
pairing of probabilities with experts and the order of the final weighted
sum do. Sorting each token's slots by expert ID, and permuting the
probabilities with them, keeps the routed assignment and weights exactly.
The token's expert set can then be stored as

* a combinadic rank: one fixed-width integer per token,
  ``ceil(log2 C(E, k))`` bits, or
* an ``E``-bit expert mask per token.

This script checks round trips, compares bytes with slot-ordered codes,
verifies that both stable maps derived from the canonical order match the
reference, and measures how often reordering the combine's FP32 sum changes
the rounded output.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.id_entropy import load_granite, load_qwen


def binomial_table(experts, top_k):
    table = torch.zeros(experts + 1, top_k + 1, dtype=torch.int64)
    for n in range(experts + 1):
        for r in range(min(n, top_k) + 1):
            table[n, r] = math.comb(n, r)
    return table


def combinadic_encode(sorted_ids, table):
    """Rank of each ascending k-subset: sum_i C(e_i, i + 1)."""
    k = sorted_ids.shape[1]
    return table[sorted_ids.long(), torch.arange(1, k + 1)].sum(1)


def combinadic_decode(ranks, experts, top_k, table):
    """Greedy inverse from the largest position down, vectorized over tokens."""
    out = torch.empty(ranks.shape[0], top_k, dtype=torch.int64)
    remaining = ranks.clone()
    for i in range(top_k, 0, -1):
        column = table[:experts, i].contiguous()  # C(e, i) is increasing in e for e >= i - 1
        e = torch.searchsorted(column, remaining, right=True) - 1
        out[:, i - 1] = e
        remaining -= column[e]
    return out


def stable_rows(ids, experts):
    """Expert-major row of every (token, slot), stable in token order."""
    flat = ids.reshape(-1).long()
    order = torch.sort(flat * ids.shape[0] + torch.arange(flat.numel()) // ids.shape[1], stable=True).indices
    rows = torch.empty_like(order)
    rows[order] = torch.arange(order.numel())
    return rows.view(ids.shape), order // ids.shape[1]


def combine(source, rows, probs):
    acc = torch.zeros(rows.shape[0], source.shape[1], dtype=torch.float32)
    for i in range(rows.shape[1]):
        acc = torch.addcmul(acc, source[rows[:, i]].float(), probs[:, i, None].float())
    return acc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--granite", type=Path)
    parser.add_argument("--qwen-tokens", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sources = []
    if args.qwen:
        sources.append(load_qwen(args.qwen, args.qwen_tokens))
    if args.granite:
        sources.append(load_granite(args.granite, with_probs=True))
    rows = []
    g = torch.Generator().manual_seed(args.seed)
    for source in sources:
        for item in source:
            model, layer, part, ids, experts = item[:5]
            probs = item[5] if len(item) > 5 else torch.rand(ids.shape, generator=g).softmax(-1)
            tokens, top_k = ids.shape
            table = binomial_table(experts, top_k)
            sorted_ids, perm = ids.long().sort(1)
            if not torch.equal(sorted_ids[:, 1:] > sorted_ids[:, :-1], torch.ones_like(sorted_ids[:, 1:], dtype=torch.bool)):
                raise ValueError("a token selected the same expert twice")
            ranks = combinadic_encode(sorted_ids, table)
            decoded = combinadic_decode(ranks, experts, top_k, table)
            if not torch.equal(decoded, sorted_ids):
                raise AssertionError(f"combinadic round trip failed for {model} layer {layer}")
            mask = torch.zeros(tokens, experts, dtype=torch.bool).scatter_(1, ids.long(), True)
            if not torch.equal(mask.nonzero()[:, 1].view(tokens, top_k), sorted_ids):
                raise AssertionError("mask order is not ascending expert order")
            ref_rows, ref_gather = stable_rows(ids, experts)
            canon_rows, canon_gather = stable_rows(sorted_ids, experts)
            gather_equal = torch.equal(ref_gather, canon_gather)
            rows_equal = torch.equal(ref_rows.gather(1, perm), canon_rows)
            source_rows = torch.randn(ids.numel(), args.hidden, generator=g).bfloat16()
            canon_probs = probs.float().gather(1, perm)
            slot_out = combine(source_rows, ref_rows, probs.float())
            canon_out = combine(source_rows, canon_rows, canon_probs)
            fp32_diff = (slot_out != canon_out).double().mean().item()
            bf16_diff = (slot_out.bfloat16() != canon_out.bfloat16()).double().mean().item()
            rank_bits = math.ceil(math.log2(math.comb(experts, top_k)))
            row = {
                "model": model, "layer": layer, "part": part, "tokens": tokens, "experts": experts, "top_k": top_k,
                "uint8_bytes": ids.numel(),
                "packed_ordered_bytes": math.ceil(ids.numel() * math.ceil(math.log2(experts)) / 8),
                "combinadic_bits_per_token": rank_bits,
                "combinadic_bytes": math.ceil(tokens * rank_bits / 8),
                "combinadic_word_bytes": tokens * (8 if rank_bits > 32 else 4 if rank_bits > 16 else 2),
                "mask_bytes": tokens * math.ceil(experts / 8),
                "gather_map_equal": gather_equal, "rows_equal_after_permutation": rows_equal,
                "fp32_elements_changed": fp32_diff, "bf16_elements_changed": bf16_diff,
                "probabilities": "router" if len(item) > 5 else "synthetic",
            }
            rows.append(row)
            print(row, flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
