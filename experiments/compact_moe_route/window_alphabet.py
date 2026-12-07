"""Size of combinadic ranks over a window-local expert alphabet.

Checkpoints already give every window's per-expert counts, so the decoder
knows which experts occur in a window (count > 0) without extra bytes. A
token's sorted expert set can then be ranked among C(a_w, k) subsets of the
window's a_w active experts instead of C(E, k). Ranks keep a fixed width per
window, so token t's bit offset is window_bit_offset[w] + (t - w*W) * width_w;
window bit offsets are stored as one uint32 per window (they are also a
prefix sum of the counts-derived widths and could be recomputed).

Compared on the same routes:
  combinadic   fixed ceil(log2 C(E, k)) bits per token (section 12)
  hot_cold     global per-layer hot set of h experts, per token: hot count
               (ceil(log2(k+1)) bits) + rank in hot set + rank in cold set,
               plus an E-bit hot mask per layer; variable length, so this
               is a size-only reference without random access
  alphabet     window-local combinadic, fixed width per window
  bernoulli    sum over windows of W * sum_e H2(c_e / W): ideal per-window
               adaptive code with independent experts (size-only reference)
  set_bound    sum over windows of sum_e log2 C(W, c_e) (section 10 bound)
All sizes exclude checkpoints and int32 ends, which every row reports
separately because all variants share them.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.id_entropy import load_granite, load_qwen


def ceil_log2(n):
    return math.ceil(math.log2(n)) if n > 1 else 0


def hot_cold_bits(ids, experts, hot):
    k = ids.shape[1]
    freq = torch.bincount(ids.reshape(-1).long(), minlength=experts)
    is_hot = torch.zeros(experts, dtype=torch.bool)
    is_hot[freq.argsort(descending=True, stable=True)[:hot]] = True
    j = is_hot[ids.long()].sum(1)
    cost = torch.tensor([ceil_log2(k + 1) + ceil_log2(math.comb(hot, a)) + ceil_log2(math.comb(experts - hot, k - a))
                         for a in range(k + 1)])
    return int(cost[j].sum()) + experts


def window_bits(ids, experts, window):
    k = ids.shape[1]
    alphabet = bernoulli = bound = 0.0
    for start in range(0, ids.shape[0], window):
        block = ids[start:start + window]
        counts = torch.bincount(block.reshape(-1).long(), minlength=experts)
        active = int((counts > 0).sum())
        alphabet += ceil_log2(math.comb(active, k)) * block.shape[0]
        n = block.shape[0]
        for c in counts[counts > 0].tolist():
            bound += math.log2(math.comb(n, c))
            if c < n:
                p = c / n
                bernoulli -= n * (p * math.log2(p) + (1 - p) * math.log2(1 - p))
    return alphabet, bernoulli, bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--qwen-tokens", type=int, default=4096)
    parser.add_argument("--windows", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    args = parser.parse_args()
    rows = []
    sources = (load_qwen(args.qwen, args.qwen_tokens), load_granite(args.granite))
    for source in sources:
        for model, layer, part, ids, experts in source:
            tokens, k = ids.shape
            hots = [8, 16, 32, 64, 128] if experts == 256 else [4, 8, 12, 16]
            base = {"model": model, "layer": layer, "part": part, "tokens": tokens, "experts": experts, "top_k": k,
                    "combinadic_bits": ceil_log2(math.comb(experts, k)) * tokens,
                    **{f"hot{h}_bits": hot_cold_bits(ids, experts, h) for h in hots}}
            for w in args.windows:
                windows = -(-tokens // w)
                alphabet, bernoulli, bound = window_bits(ids, experts, w)
                rows.append({**base, "window": w, "alphabet_bits": int(alphabet), "window_offset_bytes": 4 * windows,
                             "bernoulli_bits": round(bernoulli, 1), "set_bound_bits": round(bound, 1),
                             "checkpoint_bytes": 2 * experts * (windows - 1) + 4 * experts})
            print(model, layer, part, flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
