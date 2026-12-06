"""Count real routed FC1 tiles and logical expert weight footprints by window."""

import argparse
import csv
from pathlib import Path

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import num_row_slots
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_split_fc1 import checkpoint_inputs


def geometries(path, methods):
    selections = set()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] in methods:
                selections.add((int(row["offset"]), int(row["tokens"]), int(row["layer"]),
                                row["arm"], tuple(map(int, row["chunk_tokens"].split("|")))))
    return sorted(selections)


def logical_counts(ids, weights, chunks, provenance):
    experts, intermediate, _ = weights[1].shape
    block_m, block_n = 16, 128
    bytes_per_expert = weights[0][0].numel() * weights[0].element_size()
    n_tiles = triton.cdiv(intermediate, block_n)
    first = 0
    for index, chunk in enumerate(chunks):
        last = first + chunk
        values = ids[first:last].reshape(-1)
        assignments = torch.bincount(values, minlength=experts)
        rounded_tiles = (assignments + block_m - 1) // block_m
        active_experts = int((assignments != 0).sum())
        useful_tiles = int(rounded_tiles.sum()) * n_tiles
        nominal_ctas = num_row_slots(values.numel(), experts, block_m) * n_tiles
        yield dict(**provenance, window=index, first=first, last=last,
                   assignments=values.numel(), active_experts=active_experts,
                   logical_expert_weight_bytes=active_experts * bytes_per_expert,
                   useful_ctas=useful_tiles, launched_ctas=nominal_ctas,
                   active_m_row_slots=int(rounded_tiles.sum()) * block_m,
                   unpadded_m_rows=values.numel())
        first = last
    if first != ids.shape[0]:
        raise ValueError("Window sizes do not match the captured sequence")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", default=("tuned", "tuned_terminal", "spill4", "spill3_joint"))
    args = parser.parse_args()
    selected = geometries(args.timings, set(args.arms))
    if not selected:
        parser.error("The timing CSV has no requested schedules")
    model, corpus = load_inputs(args.model, args.corpus, max(off + tokens for off, tokens, *_ in selected))
    ExpertPath(model, False)
    rows = []
    for offset, tokens in sorted({(off, t) for off, t, *_ in selected}):
        current = [item for item in selected if item[:2] == (offset, tokens)]
        layers = sorted({layer for _, _, layer, _, _ in current})
        sequence = prompt_batch(corpus, offset, tokens, 1)
        fixtures = checkpoint_inputs(model, sequence, layers)
        for _, _, layer, arm, chunks in current:
            _, ids, _, _, weights, _ = fixtures[layer]
            identity = dict(model=model.config.model_type, tokens=tokens, offset=offset, layer=layer, arm=arm)
            rows.extend(logical_counts(ids.cpu().to(torch.int64), weights, chunks, identity))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
