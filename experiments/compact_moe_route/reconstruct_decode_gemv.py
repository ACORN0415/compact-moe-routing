"""Reconstruct the reduction tree selected for a one-token FP16 projection."""

import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from experiments.compact_moe_route.bench_decode_linear import snapshot
from experiments.compact_moe_route.bench_decode_workspace import load_inputs
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv


class Triplets:
    """A rounded unit survives exactly when the two large terms cancel first."""

    def __init__(self, weight):
        self.columns, self.features = weight.shape
        self.weights = torch.zeros_like(weight)
        self.inputs = torch.full((1, 1, self.features), 8192., device=weight.device, dtype=weight.dtype)
        self.positions = torch.arange(self.columns, device=weight.device)
        self.count = 0
        self.calls = 0

    def __call__(self, queries):
        answers = []
        self.count += len(queries)
        for start in range(0, len(queries), self.columns):
            batch = queries[start:start+self.columns]
            idx = torch.tensor(batch, dtype=torch.int64, device=self.weights.device)
            rows = self.positions[:len(batch)]
            self.weights.zero_()
            self.weights[rows, idx[:, 0]] = 4096.
            self.weights[rows, idx[:, 1]] = -4096.
            self.weights[rows, idx[:, 2]] = 2. ** -13
            observed = F.linear(self.inputs, self.weights).view(-1)[:len(batch)].tolist()
            if any(value not in (0., 1.) for value in observed):
                raise ValueError("The scalar output did not classify a three-term cancellation")
            answers.extend(value == 1. for value in observed)
            self.calls += 1
        return answers


def build_tree(features, probe):
    """Use a farthest pair in each subtree to identify its two child groups."""
    children = {}
    frontier = {features: tuple(range(features))}
    next_index = features + 1
    while frontier:
        pivots = {node: group[-1] for node, group in frontier.items()}
        tested = {node: {pivot} for node, pivot in pivots.items()}
        refining = set(frontier)
        while refining:
            query, owners = [], []
            for node in sorted(refining):
                group = frontier[node]
                anchor, pivot = group[0], pivots[node]
                for leaf in group:
                    if leaf not in (anchor, pivot):
                        query.append((anchor, pivot, leaf))
                        owners.append(node)
            answers = probe(query)
            new_pivots = {node: triplet[2] for node, triplet, farther in zip(owners, query, answers, strict=True)
                          if farther}
            for node, pivot in new_pivots.items():
                if pivot in tested[node]:
                    raise ValueError("Pair precedence changed within the candidate reduction subtree")
                tested[node].add(pivot)
            pivots.update(new_pivots)
            refining = set(new_pivots)

        query, owners = [], []
        left, right = {}, {}
        for node, group in frontier.items():
            anchor, pivot = group[0], pivots[node]
            left[node], right[node] = [anchor], [pivot]
            for leaf in group:
                if leaf not in (anchor, pivot):
                    query.append((anchor, leaf, pivot))
                    owners.append(node)
        for node, triplet, in_left in zip(owners, query, probe(query), strict=True):
            (left if in_left else right)[node].append(triplet[1])

        frontier = {}
        for node in left:
            branches = []
            for child in (left[node], right[node]):
                if len(child) == 1:
                    branches.append(child[0])
                else:
                    branches.append(next_index)
                    frontier[next_index] = tuple(child)
                    next_index += 1
            children[node] = branches
    if len(children) != features-1:
        raise ValueError("The measured groups did not yield a full binary reduction")
    return {node: tuple(branches) for node, branches in children.items()}


def ordered_reduction(features, children):
    order, pending = [], [features]
    while pending:
        node = pending.pop()
        if node in children:
            order.append(node)
            pending.extend(children[node])
    depth = {}
    operations = []
    for node in reversed(order):
        left, right = children[node]
        operations.append((node, left, right))
        depth[node] = 1 + max(depth.get(left, 0), depth.get(right, 0))
    return operations, depth, depth[features]


def evaluate_tree(inputs, weight, tree):
    features = weight.shape[1]
    operations, _, _ = ordered_reduction(features, tree)
    source = (weight.float() * inputs.float().view(1, -1)).transpose(0, 1).contiguous()
    values = dict(enumerate(source.unbind()))
    for parent, left, right in operations:
        values[parent] = values.pop(left) + values.pop(right)
    return values[features].to(weight.dtype).view(1, 1, -1)


def stripe_width(features, tree):
    """Check a lane-local FMA chain and a halving-distance shuffle tree."""
    def merge(left, right):
        return sha256(b"".join(sorted((left, right)))).digest()

    @cache
    def measured(node):
        if node not in tree:
            return sha256(str(node).encode()).digest()
        return merge(*(measured(child) for child in tree[node]))

    expected = measured(features)
    for lanes in (8, 16, 32):
        partials = []
        for lane in range(lanes):
            value = measured(lane)
            for leaf in range(lane+lanes, features, lanes):
                value = merge(value, measured(leaf))
            partials.append(value)
        distance = lanes // 2
        while distance:
            partials = [merge(partials[i], partials[i+distance]) for i in range(distance)]
            distance //= 2
        if partials[0] == expected:
            return lanes
    return None


def validate_triplets(oracle, tree, seed, samples):
    paths = {}
    pending = [(oracle.features, ())]
    while pending:
        node, prefix = pending.pop()
        if node not in tree:
            paths[node] = prefix
        else:
            pending.extend((child, prefix+(side,)) for side, child in enumerate(tree[node]))
    random = Random(seed)
    query = [tuple(random.sample(range(oracle.features), 3)) for _ in range(samples)]
    agreement = 0
    for (positive, negative, unit), measured in zip(query, oracle(query), strict=True):
        parent = []
        for a, b in zip(paths[positive], paths[negative]):
            if a != b:
                break
            parent.append(a)
        expected = paths[unit][:len(parent)] != tuple(parent)
        agreement += expected == measured
    return agreement


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, default=(204800, 247808))
    parser.add_argument("--lengths", type=int, nargs="+", default=(512, 831, 1536))
    parser.add_argument("--triplets", type=int, default=8192)
    args = parser.parse_args()
    if min(args.offsets) < 0 or min(args.lengths) < 1 or args.triplets < 1:
        parser.error("Use positive verification sizes and nonnegative input offsets")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + sum(args.lengths))
    ExpertPath(model, False)
    indices = (0, model.config.num_hidden_layers//2, model.config.num_hidden_layers-1)
    held = defaultdict(list)
    for offset in args.offsets:
        offsets, start = [], offset
        for length in args.lengths:
            offsets.append(start)
            start += length
        for key, values in snapshot(model, corpus, indices, args.lengths, offsets).items():
            held[key].extend(values)
    tasks = defaultdict(list)
    for (index, name), values in held.items():
        layer = getattr(model.model.layers[index].self_attn, name)
        if layer.bias is not None:
            raise ValueError("The tree probe expects no bias epilogue")
        tasks[tuple(layer.weight.shape)].append((index, name, layer, values))
    summaries, trees = [], {}
    for (columns, features), modules in tasks.items():
        oracle = Triplets(modules[0][2].weight)
        tree = build_tree(features, oracle)
        agreed = validate_triplets(oracle, tree, seed=193, samples=args.triplets)
        _, depths, root_depth = ordered_reduction(features, tree)
        lanes = stripe_width(features, tree)
        model_key = f"{columns}x{features}"
        trees[model_key] = tree
        print(f"{model_key}: {agreed}/{args.triplets} held triplets, root depth {root_depth}, lanes {lanes}", flush=True)
        for index, name, layer, values in modules:
            for input_index, input_row in enumerate(values):
                expected = layer(input_row)
                candidate = evaluate_tree(input_row, layer.weight, tree)
                mismatch = int((expected.view(torch.int16) != candidate.view(torch.int16)).sum())
                summaries.append(dict(model=model.config.model_type, hidden=model.config.hidden_size,
                                      layer=index, projection=name, input_case=input_index,
                                      columns=columns, features=features, elements=expected.numel(), mismatch=mismatch,
                                      tree_depth=root_depth, shallowest_join=min(depths.values()),
                                      trial_triplets=args.triplets, agreed_triplets=agreed,
                                      total_queries=oracle.count, cuda_calls=oracle.calls))
    with args.output.with_suffix(".trees.json").open("w") as output:
        json.dump(trees, output, separators=(",", ":"))
    write_csv(args.output, summaries)


if __name__ == "__main__":
    main()
