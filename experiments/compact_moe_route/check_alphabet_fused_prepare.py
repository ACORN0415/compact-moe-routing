"""Check that the fused alphabet preparation stores exactly what the separate passes store.

For every probability-order case the two preparations must agree on the used
rank words, window bit offsets, expert-order probabilities, checkpoints,
expert ends, exception count, exception set and tie-direction bits. Ragged
token counts (not multiples of 32 or of the window) are added.
"""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route import prob_order_route
from experiments.compact_moe_route.check_prob_order import cases, descending_probs


def ragged():
    for tokens, experts, top_k in ((1000, 256, 8), (777, 40, 8), (1541, 16, 4), (513, 8, 2), (3, 5, 4), (33, 64, 6)):
        g = torch.Generator().manual_seed(tokens)
        ids = torch.rand(tokens, experts, generator=g).topk(top_k, dim=1).indices.int().contiguous()
        probs = descending_probs(ids.shape, experts, tokens)
        probs[::7] = probs[::7].flip(1)  # some exceptions
        yield "ragged", f"{tokens}x{experts}x{top_k}", "softmax_partly_reversed", ids, probs.contiguous(), experts, 64


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--jetmoe", type=Path)
    args = parser.parse_args()
    rows = []
    for model, sample, kind, ids, probs, experts, _ in [*cases(args.qwen, args.granite, args.jetmoe), *ragged()]:
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        tokens = len(ids)
        for window in (128, 512):
            for tie_bits in (False, True):
                capacity = tokens + 16
                old, new = (prob_order_route.prepare_prob_order_route(
                    ids, probs, experts, window_tokens=window, capacity=capacity, tie_bits=tie_bits,
                    fused_alphabet=fused) for fused in (False, True))
                used = -(-int(old.base.bit_offsets[-1]) // 32)
                count = int(old.count)
                checks = dict(
                    words=torch.equal(old.base.words[:used], new.base.words[:used]),
                    bit_offsets=torch.equal(old.base.bit_offsets, new.base.bit_offsets),
                    probs=torch.equal(old.base.probs.view(torch.int16), new.base.probs.view(torch.int16)),
                    checkpoints=torch.equal(old.base.checkpoints, new.base.checkpoints),
                    ends=torch.equal(old.base.offsets, new.base.offsets),
                    count=count == int(new.count),
                    exceptions=torch.equal(old.exceptions[:count].sort().values, new.exceptions[:count].sort().values),
                    flips=(not tie_bits) or torch.equal(old.flips, new.flips))
                rows.append(dict(model=model, sample=sample, probabilities=kind, tokens=tokens, experts=experts,
                                 top_k=ids.shape[1], window=window, tie_bits=tie_bits, exceptions_found=count,
                                 used_words=used, **checks, all_equal=all(checks.values())))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not r["all_equal"]]
    print(len(rows), "rows,", len(failed), "failures")
    for r in failed[:10]:
        print(r)


if __name__ == "__main__":
    main()
