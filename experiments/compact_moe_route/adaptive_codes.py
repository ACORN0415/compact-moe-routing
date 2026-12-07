"""Sequential adaptive code lengths for stored routes (routing replay).

Stored routes are read back whole, so they need no per-token random access.
A sequential arithmetic coder over each layer's token sequence can then use
adaptive models with no side information. This script reports ideal code
lengths (-sum log2 p). An arithmetic or rANS coder reaches them within a
few bytes per stream. Each token's expert set is coded as E binary
decisions with Krichevsky-Trofimov estimates updated after every token:
  kt        p(e) from expert e's count so far
  kt_prev   p(e) from expert e's counts split by whether e was in the
            previous token's set (same layer)
  kt_prev2  context = e's presence in the previous two tokens (4 states)
  kt_recentN context = how many of the previous N tokens chose e (N + 1 states)
For reference, the static per-window Bernoulli code from section 14 is
included with its per-window counts (uint16 per expert and window) as side
information, because a decoder needs them.
All values are bits per (token, slot) assignment.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.id_entropy import load_granite


def presence(ids, experts):
    x = torch.zeros(ids.shape[0], experts, dtype=torch.bool)
    x.scatter_(1, ids.long(), True)
    return x


def kt_bits(x, context, states):
    """x: (T, E) bool. context: (T, E) long in [0, states). Adaptive KT per (expert, state)."""
    t, e = x.shape
    one_hot = torch.nn.functional.one_hot(context, states).double()  # T, E, S
    seen = one_hot.cumsum(0) - one_hot
    hits = (one_hot * x[:, :, None].double()).cumsum(0) - one_hot * x[:, :, None].double()
    n = (seen * one_hot).sum(2)
    c = (hits * one_hot).sum(2)
    p = (c + 0.5) / (n + 1.0)
    p = torch.where(x, p, 1 - p)
    return float(-(p.log2()).sum())


def recent(x, n):
    """Number of the previous n tokens whose set contains each expert."""
    c = torch.cat([torch.zeros(1, x.shape[1], dtype=torch.long), x.long().cumsum(0)])
    t = torch.arange(x.shape[0])
    return c[t] - c[(t - n).clamp(min=0)]


def window_bernoulli_bits(x, window):
    bits = 0.0
    for start in range(0, x.shape[0], window):
        block = x[start:start + window].double()
        n = block.shape[0]
        p = block.mean(0)
        inside = (p > 0) & (p < 1)
        q = p[inside]
        bits += float(-(n * (q * q.log2() + (1 - q) * (1 - q).log2())).sum())
        bits += 16 * x.shape[1]  # per-window counts as side information
    return bits


def load_qwen_full(path):
    import json
    rows = [json.loads(line)["layers"] for line in Path(path).read_text().splitlines()]
    layers = torch.tensor(rows, dtype=torch.int16)
    for layer in range(layers.shape[1]):
        yield "qwen36", layer, 0, layers[:, layer].int(), 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for source in (load_qwen_full(args.qwen), load_granite(args.granite)):
        for model, layer, part, ids, experts in source:
            x = presence(ids, experts)
            prev = torch.zeros_like(x)
            prev[1:] = x[:-1]
            prev2 = torch.zeros_like(x)
            prev2[2:] = x[:-2]
            k = ids.shape[1]
            row = {"model": model, "layer": layer, "part": part, "tokens": ids.shape[0], "experts": experts,
                   "top_k": k, "assignments": ids.numel(),
                   "combinadic_bits": math.ceil(math.log2(math.comb(experts, k))) * ids.shape[0],
                   "kt_bits": kt_bits(x, torch.zeros_like(x, dtype=torch.long), 1),
                   "kt_prev_bits": kt_bits(x, prev.long(), 2),
                   "kt_prev2_bits": kt_bits(x, prev.long() * 2 + prev2.long(), 4),
                   **{f"kt_recent{n}_bits": kt_bits(x, recent(x, n), n + 1) for n in (4, 8, 16)},
                   "window512_bernoulli_bits": window_bernoulli_bits(x, 512)}
            rows.append(row)
            print({k: (round(v / row["assignments"], 3) if k.endswith("bits") else v) for k, v in row.items()}, flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
