"""Bound the bytes of router expert IDs once token-window checkpoints are stored.

Checkpoint differences give every expert's exact count in each window, so an
arithmetic or enumerative code can use them as a free frequency table. The
minimum for one window with counts c_1..c_E over n slots is
log2(n! / prod c_e!) bits. This script reports that bound per window size
next to fixed-width packing, UInt8 and the global order-0 entropy, plus a
variant that also exploits the distinct experts within each token.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch


def log2_multinomial(counts):
    n = counts.sum(-1).double()
    return (torch.lgamma(n + 1) - torch.lgamma(counts.double() + 1).sum(-1)) / math.log(2)


def window_bound_bits(ids, experts, window_tokens):
    """Sum of per-window multinomial bounds for slot-ordered IDs."""
    tokens, top_k = ids.shape
    windows = -(-tokens // window_tokens)
    pad = windows * window_tokens - tokens
    flat = ids.long()
    window = (torch.arange(tokens) // window_tokens)[:, None].expand_as(flat)
    counts = torch.zeros(windows, experts, dtype=torch.long)
    counts.index_put_((window.reshape(-1), flat.reshape(-1)), torch.ones(flat.numel(), dtype=torch.long), accumulate=True)
    del pad
    return float(log2_multinomial(counts).sum())


def distinct_set_bound_bits(ids, experts, window_tokens):
    """Window bound where each token draws k distinct experts.

    Upper-bounds a sequential code that renormalizes over experts still
    available in the window and not yet used by the current token. It
    stays exact for decoding because the decoder tracks the same state.
    """
    tokens, top_k = ids.shape
    total = 0.0
    for start in range(0, tokens, window_tokens):
        block = ids[start:start + window_tokens].long()
        remaining = torch.bincount(block.reshape(-1), minlength=experts).double()
        for row in block:
            used = torch.zeros(experts, dtype=torch.bool)
            for e in row.tolist():
                mass = remaining.masked_fill(used, 0)
                total -= math.log2(mass[e] / mass.sum())
                remaining[e] -= 1
                used[e] = True
    return total


def previous_set_bits(ids, experts):
    """Two-part code: an expert chosen by the previous token, or any other.

    Mixes the measured reuse rate with order-0 frequencies (half-count
    smoothing). The first token is excluded from the average.
    """
    flat = ids.long()
    previous = torch.zeros(flat.shape[0], experts, dtype=torch.bool)
    previous[1:].scatter_(1, flat[:-1], True)
    inside = previous.gather(1, flat)[1:]
    reuse = inside.double().mean()
    p = torch.bincount(flat.reshape(-1), minlength=experts).double() + 0.5
    p /= p.sum()
    mass_in = (previous[1:].double() * p).sum(1, keepdim=True)
    chosen = p[flat[1:]]
    prob = torch.where(inside, reuse * chosen / mass_in, (1 - reuse) * chosen / (1 - mass_in))
    return float(reuse), float(-torch.log2(prob).sum() / inside.numel())


def order0_bits(ids, experts):
    counts = torch.bincount(ids.reshape(-1).long(), minlength=experts).double()
    p = counts[counts > 0] / counts.sum()
    return float(-(counts[counts > 0] * torch.log2(p)).sum())


def checkpoint_bytes(tokens, experts, window_tokens):
    return 2 * experts * (-(-tokens // window_tokens) - 1) + 4 * experts


def load_qwen(path, tokens):
    rows = [json.loads(line)["layers"] for line in Path(path).read_text().splitlines()]
    layers = torch.tensor(rows, dtype=torch.int16)  # tokens, layers, top_k
    for layer in range(layers.shape[1]):
        for offset in (0, tokens):
            yield "qwen36", layer, offset, layers[offset:offset + tokens, layer].int(), 256


def load_granite(path, with_probs=False):
    data = torch.load(path, map_location="cpu")
    for split in ("development", "validation"):
        for layer, (ids, probs) in enumerate(data["batches"][f"{split}/prefill-2048"]):
            item = ("granite", layer, split, ids.reshape(-1, ids.shape[-1]).int(), data["experts"])
            yield item + (probs.reshape(ids.reshape(-1, ids.shape[-1]).shape),) if with_probs else item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--granite", type=Path)
    parser.add_argument("--qwen-tokens", type=int, default=4096)
    parser.add_argument("--windows", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--distinct-layers", type=int, nargs="*", default=[],
                        help="layers for the slower distinct-set bound")
    args = parser.parse_args()
    sources = []
    if args.qwen:
        sources.append(load_qwen(args.qwen, args.qwen_tokens))
    if args.granite:
        sources.append(load_granite(args.granite))
    rows = []
    for source in sources:
        for model, layer, part, ids, experts in source:
            tokens, top_k = ids.shape
            slots = ids.numel()
            base = {"model": model, "layer": layer, "part": part, "tokens": tokens, "experts": experts, "top_k": top_k}
            fixed = slots * math.ceil(math.log2(experts)) / 8
            row = dict(base, uint8_bytes=slots, packed_bytes=math.ceil(fixed), order0_bytes=math.ceil(order0_bits(ids, experts) / 8))
            row["previous_reuse"], row["previous_set_bits_per_slot"] = previous_set_bits(ids, experts)
            for w in args.windows:
                row[f"window{w}_ids_bytes"] = math.ceil(window_bound_bits(ids, experts, w) / 8)
                row[f"window{w}_checkpoint_bytes"] = checkpoint_bytes(tokens, experts, w)
                if layer in args.distinct_layers:
                    row[f"window{w}_distinct_ids_bytes"] = math.ceil(distinct_set_bound_bits(ids, experts, w) / 8)
            rows.append(row)
            print(row, flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], list(rows[0]).index(k) if k in rows[0] else 0, k))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
