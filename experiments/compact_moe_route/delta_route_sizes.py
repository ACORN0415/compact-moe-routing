"""Sizes of a random-access route that codes each token against the previous one.

Lookup routes are decoded once per lookup into an ID workspace (section 13),
so a short serial chain per restart group is acceptable. Within a group of R
tokens, token t > first is stored with fixed-rule widths:
  j            experts shared with token t-1: ceil(log2(k+1)) bits
  shared rank  which j of the previous k: ceil(log2 C(k, j)) bits
  new rank     which k-j of the a_w - k other window-active experts:
               ceil(log2 C(a_w - k, k - j)) bits
The first token of a group uses the window-alphabet rank (section 14),
ceil(log2 C(a_w, k)). a_w is the window's active-expert count, which the
checkpoints already provide. A uint32 bit offset per group gives random
access to groups, and every group decodes independently.

Bits per assignment are reported for the payload, for checkpoints (uint16
per expert and internal window boundary, plus int32 ends) and for the group
offsets. They are compared with the fixed combinadic rank (section 12) and
the window alphabet (section 14) on the same routes.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.adaptive_codes import load_qwen_full, presence
from experiments.compact_moe_route.id_entropy import load_granite


def ceil_log2(n):
    return math.ceil(math.log2(n)) if n > 1 else 0


def delta_bits(x, k, window, restart):
    tokens = x.shape[0]
    shared = torch.zeros(tokens, dtype=torch.long)
    shared[1:] = (x[1:] & x[:-1]).sum(1)
    j_bits = ceil_log2(k + 1)
    bits = alphabet = 0
    for start in range(0, tokens, window):
        a = int(x[start:start + window].any(0).sum())
        cost = [j_bits + ceil_log2(math.comb(k, j)) + ceil_log2(math.comb(a - k, k - j)) for j in range(k + 1)]
        first = ceil_log2(math.comb(a, k))
        n = min(window, tokens - start)
        alphabet += first * n
        for t in range(start, start + n):
            bits += first if (t - start) % restart == 0 else cost[shared[t]]
    return bits, alphabet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--windows", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--restarts", type=int, nargs="+", default=[8, 16, 32, 64, 512])
    args = parser.parse_args()
    rows = []
    for source in (load_qwen_full(args.qwen), load_granite(args.granite)):
        for model, layer, part, ids, experts in source:
            tokens, k = ids.shape
            x = presence(ids, experts)
            for w in args.windows:
                windows = -(-tokens // w)
                for r in args.restarts:
                    if r > w:
                        continue
                    payload, alphabet = delta_bits(x, k, w, r)
                    rows.append({"model": model, "layer": layer, "part": part, "tokens": tokens, "experts": experts,
                                 "top_k": k, "window": w, "restart": r, "delta_bits": payload,
                                 "alphabet_bits": alphabet,
                                 "combinadic_bits": ceil_log2(math.comb(experts, k)) * tokens,
                                 "checkpoint_bits": 8 * (2 * experts * (windows - 1) + 4 * experts),
                                 "group_offset_bits": 32 * sum(-(-min(w, tokens - s) // r) for s in range(0, tokens, w)),
                                 "window_offset_bits": 32 * windows})
            print(model, layer, part, flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
