"""Measure the exact expert-overlap headroom of partitioning eight decode requests."""

import argparse
from functools import reduce
from itertools import accumulate, combinations
from operator import or_
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import advance, prefill


GROUPS = tuple(((0, *picked), tuple(i for i in range(1, 8) if i not in picked))
               for picked in combinations(range(1, 8), 3))


def expert_mask(ids):
    return reduce(or_, (1 << expert for expert in ids), 0)


def cost(masks, partition):
    return sum(reduce(or_, (masks[index] for index in group), 0).bit_count() for group in partition)


def capture_routes(model, tokens, offsets, prefixes, steps):
    architecture = model.config.model_type
    block = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[architecture]
    ExpertPath(model, False)
    hooks = []
    recording = None

    def recorder(layer):
        def hook(_module, args):
            if recording is not None:
                recording[layer] = args[1].reshape(-1)
        return hook

    for index, layer in enumerate(model.model.layers):
        hooks.append(getattr(layer, block).experts.register_forward_pre_hook(recorder(index)))
    captured = {}
    for address, offset in enumerate(offsets):
        starts = accumulate((offset, *prefixes))
        states = [prefill(model, prompt_batch(tokens, start, prefix, 1))[0]
                  for start, prefix in zip(starts, prefixes)]
        for step in range(steps):
            requests = []
            for state in states:
                recording = {}
                advance(model, state)
                requests.append(recording)
            recording = None
            for layer in range(model.config.num_hidden_layers):
                assigned = torch.stack([request[layer] for request in requests]).cpu().tolist()
                captured[address, step, layer] = assigned
        print(architecture, offset, "captured", steps, "decode rounds", flush=True)
    for hook in hooks:
        hook.remove()
    return captured


def compare(captured, offsets, layers, steps):
    masks = {key: tuple(expert_mask(row) for row in value) for key, value in captured.items()}
    scores = {key: tuple(cost(row, group) for group in GROUPS) for key, row in masks.items()}
    oracle = {key: min(range(len(GROUPS)), key=ranks.__getitem__) for key, ranks in scores.items()}
    fixed = {}
    for layer in range(layers):
        aggregate = tuple(sum(scores[address, step, layer][partition] for address in (0, 1) for step in range(steps))
                          for partition in range(len(GROUPS)))
        fixed[layer] = min(range(len(GROUPS)), key=aggregate.__getitem__)
    for (address, step, layer), row in sorted(masks.items()):
        ranks = scores[address, step, layer]
        peer = address ^ 1
        previous = oracle[address, step - 1, layer] if step else fixed[layer]
        yield {
            "split": "development" if address < 2 else "held",
            "offset": offsets[address], "step": step, "layer": layer,
            "fifo_tiles": ranks[0], "frozen_tiles": ranks[fixed[layer]], "previous_round_tiles": ranks[previous],
            "swapped_oracle_tiles": ranks[oracle[peer, step, layer]], "oracle_tiles": ranks[oracle[address, step, layer]],
            "fused_eight_tiles": cost(row, (tuple(range(8)),)),
            "individual_tiles": sum(bits.bit_count() for bits in row),
            "oracle_first_group": "|".join(map(str, GROUPS[oracle[address, step, layer]][0])),
            "route_masks": "|".join(f"{x:x}" for x in row),
        }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--offsets", type=int, nargs=4, default=(149504, 180224, 217088, 250880))
    parser.add_argument("--prefixes", type=int, nargs=8, default=(512, 768, 1024, 1536, 640, 896, 1152, 1408))
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    span = sum(args.prefixes)
    ordered = sorted(args.offsets)
    if min(args.steps, *args.prefixes) < 1 or ordered[0] < 0 or any(b - a < span for a, b in zip(ordered, ordered[1:])):
        parser.error("Use positive lengths and disjoint fixture groups")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if max(args.prefixes) + args.steps > model.config.max_position_embeddings:
        parser.error("Prompt and decode steps must fit the checkpoint context")
    records = capture_routes(model, tokens, args.offsets, args.prefixes, args.steps)
    write_csv(args.output, [dict(model=args.checkpoint, prefixes="|".join(map(str, args.prefixes)), **row)
                            for row in compare(records, args.offsets, model.config.num_hidden_layers, args.steps)])


if __name__ == "__main__":
    main()
