"""Independent segments for context-coded routes (parallel decode).

Section 18's coder adapts over a whole layer stream, so decoding is serial.
Cutting each stream into independent S-token segments allows one decoder per
segment. Every segment restarts its adaptive counts. A stored per-layer prior
table can soften that restart: one byte per (expert, context state) holding
P(chosen | expert, state), used as `w` pseudo-counts at every segment start.

Ideal code lengths (-sum log2 p) in bits per assignment, recency-count
context over the previous N tokens (N = 8 for Qwen, 2 for Granite):
  none       segments without a prior
  prior_in   prior fit on the coded data itself (two-pass; table bytes
             reported separately as table_bits)
  prior_out  prior fit on other data of the same model: Granite
             development -> validation, Qwen first half -> second half
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.compact_moe_route.adaptive_codes import presence, recent
from experiments.compact_moe_route.id_entropy import load_granite


def code_bits(x, context, states, rate=None, weight=0.0):
    one_hot = torch.nn.functional.one_hot(context, states).double()
    bit = x[:, :, None].double()
    seen = ((one_hot.cumsum(0) - one_hot) * one_hot).sum(2)
    hits = (((one_hot * bit).cumsum(0) - one_hot * bit) * one_hot).sum(2)
    if rate is None:
        p = (hits + 0.5) / (seen + 1.0)
    else:
        p = (hits + weight * (rate[None] * one_hot).sum(2)) / (seen + weight)
    return float(-(torch.where(x, p, 1 - p).clamp(min=1e-12).log2()).sum())


def prior_table(x, context, states):
    one_hot = torch.nn.functional.one_hot(context, states).double()
    rate = (((one_hot * x[:, :, None].double()).sum(0) + 0.5) / (one_hot.sum(0) + 1)).clamp(1 / 4096, 1 - 1 / 4096)
    return (rate * 255).round().clamp(1, 254) / 255  # stored as one byte


def segmented(x, context, states, segment, rate=None, weight=0.0):
    return sum(code_bits(x[s:s + segment], context[s:s + segment], states, rate, weight)
               for s in range(0, x.shape[0], segment))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--segments", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--weight", type=float, default=64)
    args = parser.parse_args()
    granite = list(load_granite(args.granite))
    pairs = [("granite", 2, a, b) for a in granite if a[2] == "development"
             for b in granite if b[2] == "validation" and b[1] == a[1]]
    rows = [json.loads(line)["layers"] for line in args.qwen.read_text().splitlines()]
    layers = torch.tensor(rows, dtype=torch.int16)
    half = layers.shape[0] // 2
    pairs += [("qwen36", 8, ("qwen36", l, "first", layers[:half, l].int(), 256),
               ("qwen36", l, "second", layers[half:, l].int(), 256)) for l in range(layers.shape[1])]
    out = []
    for model, history, train, test in pairs:
        states = history + 1
        experts = test[4]
        xa, xb = presence(train[3], experts), presence(test[3], experts)
        ca, cb = recent(xa, history), recent(xb, history)
        prior_in, prior_out = prior_table(xb, cb, states), prior_table(xa, ca, states)
        row = {"model": model, "layer": test[1], "coded_part": test[2], "tokens": xb.shape[0], "experts": experts,
               "history": history, "assignments": test[3].numel(), "table_bits": 8 * experts * states,
               "full_stream_bits": code_bits(xb, cb, states)}
        for s in args.segments:
            row[f"none_s{s}_bits"] = segmented(xb, cb, states, s)
            row[f"prior_in_s{s}_bits"] = segmented(xb, cb, states, s, prior_in, args.weight)
            row[f"prior_out_s{s}_bits"] = segmented(xb, cb, states, s, prior_out, args.weight)
        out.append(row)
        print(model, test[1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
