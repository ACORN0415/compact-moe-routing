"""Capture the router output of JetMoE-8B's first MoE layer on WikiText prompts.

Writes a list of dicts (split, tokens, ids int32 (tokens, 2), probabilities
(tokens, 2) in the model dtype) for the route experiments. The router selects
with topk and applies softmax to the selected logits, so slots are in
descending probability order.
"""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from experiments.compact_moe_route.bench_jetmoe import load_prefix


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=(512, 2048, 4096))
    parser.add_argument("--offsets", type=int, nargs="+", default=(0, 3072, 6144, 9216))
    args = parser.parse_args()
    model, capture, _ = load_prefix(args.model)
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=max(args.offsets) + max(args.sizes)).input_ids.cuda()
    routes = []
    for offset in args.offsets:
        split = f"offset{offset}"
        for size in args.sizes:
            prompt = ids[:, offset:offset + size]
            if prompt.shape[-1] != size:
                raise ValueError("corpus too short")
            model(input_ids=prompt, use_cache=False)
            torch.cuda.empty_cache()
            _, chosen, probabilities = capture.inputs
            routes.append(dict(split=split, tokens=size, experts=capture.router.layer.out_features,
                               ids=chosen.int().cpu(), probabilities=probabilities.cpu()))
            print(split, size, probabilities.dtype, "ties", int((probabilities[:, 0] == probabilities[:, 1]).sum()),
                  "descending", int((probabilities[:, 0] >= probabilities[:, 1]).sum()))
    torch.save(routes, args.output)


if __name__ == "__main__":
    main()
