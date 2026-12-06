"""Confirm disjoint FC2 panel timings through complete checkpoint CUDA Graphs."""

import argparse
from pathlib import Path
from random import Random

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import prefill_digest
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import make_plan, parse_candidate
from experiments.compact_moe_route.bench_output_workspace_model import OutputWorkspaceExperts
from experiments.compact_moe_route.bench_serving_workspace import prefill


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--fc2-block-n", type=int, choices=(64, 128), default=128)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--offsets", type=int, nargs=2, default=(167936, 233472))
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    if (min(args.tokens, args.samples) <= 0 or min(args.offsets) < 0
            or abs(args.offsets[1] - args.offsets[0]) < args.tokens):
        parser.error("Use positive lengths and disjoint input samples")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + args.tokens)
    config = model.config
    if args.tokens > config.max_position_embeddings:
        parser.error("The input exceeds the checkpoint context")
    path = OutputWorkspaceExperts(model, False)
    block = getattr(config, "num_local_experts", None) or config.num_experts
    shape = (args.tokens, config.hidden_size, config.intermediate_size, block, config.num_experts_per_tok)
    budget = int(args.budget * 2**20)
    candidate = parse_candidate(args.candidate)
    schedule = make_plan(shape, candidate, budget)
    path.block_m = candidate[2]
    path.fc2_block_n = args.fc2_block_n
    prompts = [prompt_batch(corpus, offset, args.tokens, 1) for offset in args.offsets]
    prompt = prompts[0].clone()
    graphs = {}
    for label in ("continuous", "continuous_repeat", "split_width", "matched_external"):
        path.schedule = schedule
        path.panel_mode = "continuous" if label == "continuous_repeat" else label
        graphs[label] = capture(lambda: prefill(model, prompt))
    rows = []
    for iteration, address in enumerate((0, 1, 0)):
        prompt.copy_(prompts[address])
        path.schedule = None
        expected = prefill_digest(*prefill(model, prompt))
        for graph, output in graphs.values():
            graph.replay()
            assert prefill_digest(*output) == expected
        if iteration == 2:
            continue
        rng = Random(791 + address)
        for sample in range(args.samples):
            names = list(graphs)
            rng.shuffle(names)
            for order, label in enumerate(names):
                graph, _ = graphs[label]
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end)
                rows.append(dict(model=config.model_type, tokens=args.tokens, fc2_block_n=args.fc2_block_n,
                                 candidate=args.candidate, expert_cap_bytes=budget, offset=args.offsets[address],
                                 sample=sample, order=order, mode=label, gpu_ms=elapsed,
                                 tokens_per_s=args.tokens * 1000 / elapsed, logits_and_kv_exact=True))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
