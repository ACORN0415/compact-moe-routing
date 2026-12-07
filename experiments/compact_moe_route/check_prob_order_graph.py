"""Replay one captured CUDA Graph of the probability-order route on changing routes.

The graph holds preparation, the restore step, both maps and the combine.
Each replay copies a different layer's IDs and probabilities into the static
input buffers, so the exception count, the packed widths and every lookup
change under a fixed graph. Outputs are compared with the stable-sort
reference after every replay.
"""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route import prob_order_route
from experiments.compact_moe_route.bench_checkpoint_route import stable_maps
from experiments.compact_moe_route.id_entropy import load_granite
from moe_forward import combine


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()
    layers = [(f"{split}{layer}", ids.cuda().contiguous(), probs.cuda().contiguous(), experts)
              for _, layer, split, ids, experts, probs in load_granite(args.granite, with_probs=True)]
    # adversarial replays under the same graph: every token an exception, and none
    name, ids, probs, experts = layers[0]
    layers.append(("all_equal", ids, torch.full_like(probs, 0.125), experts))
    layers.append(("all_equal_descending_ids", ids.sort(1, descending=True).values.contiguous(),
                   torch.full_like(probs, 0.125), experts))
    layers.append(("strictly_descending", ids.sort(1).values,
                   torch.arange(8, 0, -1, device="cuda").expand_as(probs).to(probs.dtype).div(36).contiguous(), experts))
    tokens, top_k = ids.shape
    source = torch.randn(ids.numel(), 1024, device="cuda", dtype=torch.float16,
                         generator=torch.Generator(device="cuda").manual_seed(17))
    rows = []
    for set_code, tie_bits in [(c, b) for c in ("alphabet", "mask", "ranked") for b in (False, True)]:
        ids_in, probs_in = torch.empty_like(ids), torch.empty_like(probs)
        ids_in.copy_(ids)
        probs_in.copy_(probs)
        fc1 = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        rank = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")

        def run():
            route = prob_order_route.prepare_prob_order_route(ids_in, probs_in, experts, window_tokens=args.window,
                                                              capacity=tokens, set_code=set_code, tie_bits=tie_bits)
            space = prob_order_route.workspaces(route, tokens)
            prob_order_route.expand_prob_order(route, tokens, space, fc1, expert_order=True)
            prob_order_route.expand_prob_order(route, tokens, space, rank, expert_order=False)
            out = prob_order_route.combine_prob_order(source, route, tokens, space)
            # Restore explicitly: single-launch lookups (bit masks, ranked masks) do not fill the workspace.
            slot_ids, slot_probs = prob_order_route.restore(route, tokens, space)
            return route.count, slot_ids, slot_probs, out

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            count, slot_ids, slot_probs, out = run()
        for replay in range(2):
            for name, layer_ids, layer_probs, _ in layers:
                ids_in.copy_(layer_ids)
                probs_in.copy_(layer_probs)
                graph.replay()
                expected = stable_maps(layer_ids, experts)
                reference = combine(source, expected[2], layer_probs, token_tiles=True)
                checks = dict(ids_equal=torch.equal(slot_ids.int(), layer_ids),
                              probs_bitwise=torch.equal(slot_probs.view(torch.int16), layer_probs.view(torch.int16)),
                              fc1_equal=torch.equal(fc1, expected[1]), rank_equal=torch.equal(rank, expected[2]),
                              combine_bitwise=torch.equal(out.view(torch.int16), reference.view(torch.int16)))
                rows.append(dict(set_code=set_code, tie_bits=tie_bits, replay=replay, sample=name, tokens=tokens, window=args.window,
                                 exceptions=int(count), **checks, all_equal=all(checks.values())))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "replays; failures:", sum(not r["all_equal"] for r in rows),
          "exceptions min/max:", min(r["exceptions"] for r in rows), max(r["exceptions"] for r in rows))


if __name__ == "__main__":
    main()
