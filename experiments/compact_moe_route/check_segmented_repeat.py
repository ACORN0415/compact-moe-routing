"""Repeat segmented checkpoint preparation and lookups many times to expose launch-order races.

Every repetition must reproduce the first preparation bit for bit and both
maps must equal the stable sort. The scan kernel loads and stores the same
checkpoint memory in one program, which is the pattern that raced in
section 41, so one pass is not evidence.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.compact_moe_route import segmented_checkpoint_route as seg
from experiments.compact_moe_route.bench_checkpoint_route import stable_maps


def cases(qwen):
    layers = torch.tensor([json.loads(line)["layers"] for line in qwen.read_text().splitlines()], dtype=torch.int32)
    stream = layers.permute(1, 0, 2).reshape(-1, layers.shape[-1])
    yield "qwen_concat", stream[:131072].contiguous(), 256, 512, 65536
    yield "qwen_concat", stream[:262144].contiguous(), 256, 512, 65536
    yield "qwen_concat_w32", stream[:140000].contiguous(), 256, 32, 65536
    yield "qwen_layer19_seg2048", layers[64:64 + 12288, 19].contiguous(), 256, 512, 2048
    yield "qwen_layer0_seg512", layers[:13000, 0].contiguous(), 256, 512, 512
    yield "same_experts", torch.arange(8, dtype=torch.int32).repeat(131072, 1), 32, 512, 65536
    g = torch.Generator().manual_seed(3)
    yield "uniform_8x2", torch.rand(200000, 8, generator=g).topk(2, 1).indices.int().contiguous(), 8, 128, 65536
    yield "uniform_256x32", torch.rand(70000, 256, generator=g).topk(32, 1).indices.int().contiguous(), 256, 128, 65536


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=300)
    args = parser.parse_args()
    rows = []
    for name, ids, experts, window, segment_tokens in cases(args.qwen):
        ids = ids.cuda()
        expected = stable_maps(ids, experts)
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        first = seg.prepare(ids, experts, window_tokens=window, segment_tokens=segment_tokens)
        wrong_prepare = wrong_fc1 = wrong_rank = 0
        for _ in range(args.trials):
            route = seg.prepare(ids, experts, window_tokens=window, segment_tokens=segment_tokens)
            same = torch.equal(route.offsets, first.offsets) and torch.equal(route.checkpoints, first.checkpoints) \
                and (first.bases is None or torch.equal(route.bases, first.bases))
            wrong_prepare += not same
            wrong_fc1 += not torch.equal(seg.expand(ids, route, out, expert_order=True), expected[1])
            wrong_rank += not torch.equal(seg.expand(ids, route, out, expert_order=False), expected[2])
        rows.append(dict(sample=name, tokens=ids.shape[0], experts=experts, top_k=ids.shape[1], window=window,
                         segment_tokens=segment_tokens, trials=args.trials,
                         offsets_equal=torch.equal(first.offsets, expected[0]), wrong_prepare=wrong_prepare,
                         wrong_fc1=wrong_fc1, wrong_rank=wrong_rank))
        print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "cases;", sum(r["trials"] for r in rows), "preparations; failures:",
          sum(r["wrong_prepare"] + r["wrong_fc1"] + r["wrong_rank"] + (not r["offsets_equal"]) for r in rows))


if __name__ == "__main__":
    main()
