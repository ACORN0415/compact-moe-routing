"""Range-coded routes in independent segments with a stored prior and exact-k stop.

Combines sections 18 and 19 in one real coder. Each S-token segment is its
own range-coder stream and restarts its adaptive counts from a per-layer
prior table: one byte per (expert, recency state), used as `w` pseudo-counts.
Inside a segment, experts are visited in descending recency count, then
descending prior rate for state 0, then index. Coding stops once top_k
experts are found, or once every remaining expert must be chosen.

The table is fit on other data from the same model (Granite development ->
validation; Qwen first half -> second half), so it would ship with the
model rather than with the routes. Reported bytes include every stream's
flush bytes and a uint32 offset per segment.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.adaptive_codes import presence, recent
from experiments.compact_moe_route.id_entropy import load_granite
from experiments.compact_moe_route.route_coder import BITS, Decoder, Encoder
from experiments.compact_moe_route.segmented_codes import prior_table


def probability(seen, hits, rate, weight):
    p = int((hits + weight * rate) / (seen + weight) * (1 << BITS))
    return min(max(p, 1), (1 << BITS) - 1)


def code_segment(sets, experts, history, top_k, rates, weight, encoder=None, decoder=None):
    states = history + 1
    seen = [[0] * states for _ in range(experts)]
    hits = [[0] * states for _ in range(experts)]
    recent_count = [0] * experts
    window, decoded = [], []
    for t in range(len(sets)):
        chosen = set(sets[t]) if encoder else None
        found = set()
        order = sorted(range(experts), key=lambda e: (-recent_count[e], -rates[e][0], e))
        for position, e in enumerate(order):
            if len(found) == top_k:
                break
            if experts - position == top_k - len(found):
                found.update(order[position:])
                break
            n = recent_count[e]
            p1 = probability(seen[e][n], hits[e][n], rates[e][n], weight)
            if encoder:
                b = e in chosen
                encoder.bit(p1, b)
            else:
                b = decoder.bit(p1)
            if b:
                found.add(e)
            seen[e][n] += 1
            hits[e][n] += b
        current = sorted(found)
        decoded.append(current)
        window.append(current)
        for e in current:
            recent_count[e] += 1
        if len(window) > history:
            for e in window.pop(0):
                recent_count[e] -= 1
    return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--qwen-layers", type=int, nargs="+", default=[3, 19, 35])
    parser.add_argument("--granite-layers", type=int, nargs="+", default=[0, 11, 23])
    parser.add_argument("--segments", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--weight", type=float, default=64)
    args = parser.parse_args()
    granite = list(load_granite(args.granite))
    pairs = [("granite", 2, a, b) for a in granite if a[2] == "development" and a[1] in args.granite_layers
             for b in granite if b[2] == "validation" and b[1] == a[1]]
    rows = [json.loads(line)["layers"] for line in args.qwen.read_text().splitlines()]
    layers = torch.tensor(rows, dtype=torch.int16)
    half = layers.shape[0] // 2
    pairs += [("qwen36", 8, ("qwen36", l, "first", layers[:half, l].int(), 256),
               ("qwen36", l, "second", layers[half:, l].int(), 256)) for l in args.qwen_layers]
    out = []
    for model, history, train, test in pairs:
        experts = test[4]
        xa = presence(train[3], experts)
        rates = prior_table(xa, recent(xa, history), history + 1).tolist()
        sets = test[3].sort(1).values.tolist()
        k = test[3].shape[1]
        for segment in args.segments:
            streams, decoded, decisions = [], [], 0
            for s in range(0, len(sets), segment):
                encoder = Encoder()
                code_segment(sets[s:s + segment], experts, history, k, rates, args.weight, encoder=encoder)
                data = encoder.finish()
                decisions += encoder.decisions
                streams.append(data)
                decoded += code_segment([None] * len(sets[s:s + segment]), experts, history, k, rates, args.weight,
                                        decoder=Decoder(data))
            nbytes = sum(map(len, streams)) + 4 * len(streams)
            out.append({"model": model, "layer": test[1], "coded_part": test[2], "tokens": len(sets),
                        "segment": segment, "segments": len(streams), "lossless": decoded == sets,
                        "coded_bytes": nbytes, "bits_per_assignment": 8 * nbytes / test[3].numel(),
                        "decisions_per_token": decisions / len(sets),
                        "combinadic_bytes": math.ceil(math.ceil(math.log2(math.comb(experts, k))) * len(sets) / 8),
                        "uint8_bytes": test[3].numel()})
            print(out[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
