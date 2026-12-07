"""Binary range coder for stored routes with a recency context (reference CPU code).

Encodes one layer's token sequence of expert sets. For token t and expert e
the context is n = how many of the previous N tokens chose e. The bit
"t chose e" is coded with an adaptive probability from counts kept per
(e, n) and quantized to 12 bits. The coder is the LZMA-style carry-less
range coder. Decoding rebuilds the same contexts, so the format stores
only the byte stream plus (tokens, experts, top_k, N).

This is a correctness and size check, not a fast implementation: it runs
in pure Python, one bit at a time.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.adaptive_codes import load_qwen_full
from experiments.compact_moe_route.id_entropy import load_granite

TOP = 1 << 24
BITS = 12


class Encoder:
    def __init__(self):
        self.low, self.range, self.cache, self.cache_size, self.out = 0, 0xFFFFFFFF, 0, 1, bytearray()
        self.decisions = 0

    def bit(self, p1, b):
        self.decisions += 1
        bound = (self.range >> BITS) * p1
        if b:
            self.range = bound
        else:
            self.low += bound
            self.range -= bound
        while self.range < TOP:
            self.range = (self.range << 8) & 0xFFFFFFFF
            self.shift_low()

    def shift_low(self):
        if self.low < 0xFF000000 or self.low >= 1 << 32:
            carry = self.low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low << 8) & 0xFFFFFFFF

    def finish(self):
        for _ in range(5):
            self.shift_low()
        return bytes(self.out)


class Decoder:
    def __init__(self, data):
        self.data, self.pos, self.range, self.code = data, 1, 0xFFFFFFFF, 0
        for _ in range(4):
            self.code = (self.code << 8) | self.next()

    def next(self):
        b = self.data[self.pos] if self.pos < len(self.data) else 0
        self.pos += 1
        return b

    def bit(self, p1):
        bound = (self.range >> BITS) * p1
        if self.code < bound:
            self.range = bound
            b = 1
        else:
            self.code -= bound
            self.range -= bound
            b = 0
        while self.range < TOP:
            self.range = (self.range << 8) & 0xFFFFFFFF
            self.code = ((self.code << 8) | self.next()) & 0xFFFFFFFF
        return b


def probability(seen, hits):
    # KT estimate, clamped so that both symbols stay codable.
    p = int(((hits + 0.5) / (seen + 1.0)) * (1 << BITS))
    return min(max(p, 1), (1 << BITS) - 1)


def code_layer(sets, experts, history, top_k, encoder=None, decoder=None, exact_k=False):
    """Encode `sets` (list of sorted expert lists) or decode len(sets) tokens.

    With exact_k, experts are visited in descending recency count (ties by
    total count, then index), and coding stops once top_k experts are chosen
    or once every remaining expert must be chosen.
    """
    seen = [[0] * (history + 1) for _ in range(experts)]
    hits = [[0] * (history + 1) for _ in range(experts)]
    total = [0] * experts
    recent = [0] * experts
    window = []
    decoded = []
    for t in range(len(sets)):
        chosen = set(sets[t]) if encoder else set()
        found = set()
        order = sorted(range(experts), key=lambda e: (-recent[e], -total[e], e)) if exact_k else range(experts)
        for position, e in enumerate(order):
            if exact_k:
                if len(found) == top_k:
                    break
                if experts - position == top_k - len(found):
                    found.update(order[position:])
                    break
            n = recent[e]
            p1 = probability(seen[e][n], hits[e][n])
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
            recent[e] += 1
            total[e] += 1
        if len(window) > history:
            for e in window.pop(0):
                recent[e] -= 1
    return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--qwen-layers", type=int, nargs="+", default=[3, 19, 35])
    parser.add_argument("--granite-layers", type=int, nargs="+", default=[0, 11, 23])
    parser.add_argument("--qwen-history", type=int, default=8)
    parser.add_argument("--granite-history", type=int, default=2)
    parser.add_argument("--modes", nargs="+", default=["all", "exact-k"], choices=["all", "exact-k"])
    args = parser.parse_args()
    cases = [c for c in load_qwen_full(args.qwen) if c[1] in args.qwen_layers]
    cases += [c for c in load_granite(args.granite) if c[1] in args.granite_layers]
    rows = []
    for (model, layer, part, ids, experts), mode in ((c, m) for c in cases for m in args.modes):
        exact_k = mode == "exact-k"
        history = args.qwen_history if model == "qwen36" else args.granite_history
        sets = ids.sort(1).values.tolist()
        encoder = Encoder()
        k = ids.shape[1]
        code_layer(sets, experts, history, k, encoder=encoder, exact_k=exact_k)
        data = encoder.finish()
        decoded = code_layer([None] * len(sets), experts, history, k, decoder=Decoder(data), exact_k=exact_k)
        rows.append({"model": model, "layer": layer, "part": part, "tokens": len(sets), "history": history,
                     "exact_k": exact_k, "decisions_per_token": encoder.decisions / len(sets),
                     "lossless": decoded == sets, "coded_bytes": len(data),
                     "bits_per_assignment": 8 * len(data) / ids.numel(),
                     "combinadic_bytes": math.ceil(math.ceil(math.log2(math.comb(experts, k))) * len(sets) / 8),
                     "uint8_bytes": ids.numel()})
        print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
