"""Verify and time the model's complete vocabulary projection with shared weights."""

import argparse
from itertools import accumulate
import json
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_exact_decode_gemv import compare
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import advance, prefill
from experiments.compact_moe_route.exact_decode_gemv import DecodeProjections, LANES
from experiments.compact_moe_route.reconstruct_decode_gemv import Triplets, build_tree, stripe_width, validate_triplets


def model_head_inputs(model, corpus, offset, lengths):
    positions = accumulate((offset, *lengths[:-1]))
    cohorts = [prefill(model, prompt_batch(corpus, start, length, 1))[0]
               for start, length in zip(positions, lengths, strict=True)]
    inputs = []

    def remember(module, args):
        inputs.append(args[0].detach())

    with model.lm_head.register_forward_pre_hook(remember):
        for cohort in cohorts:
            advance(model, cohort)
    if len(inputs) != len(lengths):
        raise RuntimeError("Each decode must invoke the vocabulary projection once")
    return inputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, default=(112640, 174080))
    parser.add_argument("--lengths", type=int, nargs="+", default=(337, 572, 767, 971, 1173, 1761, 2137, 2961))
    parser.add_argument("--batches", type=int, nargs="+", default=(2, 4, 8))
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    if (torch.cuda.get_device_capability() != (8, 9) or max(args.batches) > len(args.lengths) or
            min(args.batches) < 2 or args.repeats < 1 or min(args.lengths) < 1 or min(args.offsets) < 0 or
            abs(args.offsets[0]-args.offsets[1]) < sum(args.lengths)):
        parser.error("Use the measured Ada geometry and independent text windows")
    devices = DecodeProjections(args.library)
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets)+sum(args.lengths))
    ExpertPath(model, False)
    shape = tuple(model.lm_head.weight.shape)
    oracle = Triplets(model.lm_head.weight)
    tree = build_tree(shape[1], oracle)
    agreement = validate_triplets(oracle, tree, seed=871, samples=8192)
    lanes = stripe_width(shape[1], tree)
    with args.output.with_suffix(".tree.json").open("w") as output:
        json.dump(dict(columns=shape[0], features=shape[1], lanes=lanes,
                       held_triplets=8192, agreement=agreement, tree=tree), output, separators=(",", ":"))
    if lanes != LANES.get(shape) or agreement != 8192:
        raise ValueError(f"The measured head uses {lanes} lanes and classifies {agreement}/8192 correctly")
    del oracle
    measured = []
    for offset in args.offsets:
        inputs = model_head_inputs(model, corpus, offset, args.lengths)
        for batch in args.batches:
            entries = [(0, model.lm_head, inputs[:batch])]
            for row in compare(entries, devices, batch, ("pointers", "gather"), (1, 2, 4, 8), (4, 8, 16),
                               args.repeats, seed=offset+batch):
                measured.append(dict(model=model.config.model_type, hidden=shape[1], vocab=shape[0],
                                     offset=offset, batch=batch, projection="lm_head", **row))
    write_csv(args.output, measured)


if __name__ == "__main__":
    main()
