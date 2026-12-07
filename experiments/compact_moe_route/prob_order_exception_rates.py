"""Exception rate of the probability-order rule by stored dtype and tie-break (CPU).

A token is an exception when its slot order differs from "descending stored
probability, ties by expert ID". Granite uses its real probabilities; the
Qwen IDs get softmax probabilities of synthetic logits, top-k selected and
renormalized as the Hugging Face router does, then cast to the stored dtype.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.compact_moe_route.id_entropy import load_granite


def fails(ids, probs, descending_ids):
    p = probs.float()
    tie = (ids[:, None, :] > ids[:, :, None]) if descending_ids else (ids[:, None, :] < ids[:, :, None])
    before = (p[:, None, :] > p[:, :, None]) | ((p[:, None, :] == p[:, :, None]) & tie)
    return (before.sum(2) != torch.arange(ids.shape[1])).any(1)


def exceptions(ids, probs, rule):
    """rule "either" is the per-token tie-direction bit: an exception only if both directions fail."""
    if rule == "either":
        return int((fails(ids, probs, False) & fails(ids, probs, True)).sum())
    return int(fails(ids, probs, rule == "descending").sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for model, layer, split, ids, experts, probs in load_granite(args.granite, with_probs=True):
        for dtype in (torch.float16, torch.bfloat16):
            for rule in ("ascending", "descending", "either"):
                rows.append(dict(model=model, sample=f"{split}{layer}", probabilities="real", dtype=str(dtype).split(".")[1],
                                 tie_break=rule, tokens=len(ids),
                                 exceptions=exceptions(ids, probs.to(dtype), rule)))
    layers = torch.tensor([json.loads(line)["layers"] for line in args.qwen.read_text().splitlines()], dtype=torch.int32)
    ids = layers[64:64 + 12288, 19]
    for scale in (0.5, 1.0, 2.0, 4.0):
        g = torch.Generator().manual_seed(1)
        top = (torch.randn(12288, 256, generator=g) * scale).softmax(-1).topk(8, dim=-1).values
        top = top / top.sum(-1, keepdim=True)
        for dtype in (torch.float16, torch.bfloat16):
            for rule in ("ascending", "descending", "either"):
                rows.append(dict(model="qwen36", sample="layer19", probabilities=f"synthetic_std{scale}",
                                 dtype=str(dtype).split(".")[1], tie_break=rule, tokens=len(ids),
                                 exceptions=exceptions(ids, top.to(dtype), rule)))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for r in rows:
        g = groups.setdefault((r["model"], r["probabilities"], r["dtype"], r["tie_break"]), [0, 0, 0.0])
        g[0] += r["tokens"]; g[1] += r["exceptions"]; g[2] = max(g[2], r["exceptions"] / r["tokens"])
    for key, (tokens, count, worst) in groups.items():
        print(*key, tokens, count, f"{100 * count / tokens:.2f}%", f"worst layer {100 * worst:.2f}%")


if __name__ == "__main__":
    main()
