"""Apply the budgeted MoE schedules in every expert layer of model prefill."""

import argparse
from contextlib import contextmanager
import csv
from math import ceil
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.compact_moe_route.bench_checkpoint import WINDOWS, assert_bitwise_equal
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_output_workspace import make_plan, parse_candidate
from experiments.compact_moe_route.workspace_output import plan_workspace, run_output_workspace
from moe_forward import moe_forward


class OutputWorkspaceExperts(ExpertPath):
    schedule = None
    block_m = 32
    route_prepare = "existing"

    def make_forward(self, experts):
        up = experts.gate_up_proj.transpose(1, 2)
        down = experts.down_proj.transpose(1, 2)

        def forward(a, ids, probs):
            if self.schedule is None:
                return moe_forward(a, up, down, ids, probs, fused_swiglu=True,
                                   route_kernel_sort=True, config={"BLOCK_M": self.block_m})
            # The pinned Granite and OLMoE blocks pass the dead RMSNorm output
            # after routing, with the decoder residual in separate storage.
            return run_output_workspace(a, ids, probs, (up, down), self.schedule, self.block_m,
                                        donate_input=self.schedule.donate_input, route_prepare=self.route_prepare)

        return forward


@contextmanager
def capture_range(enabled):
    if enabled:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
    try:
        yield
    finally:
        if enabled:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, required=True, metavar="MIB")
    parser.add_argument("--candidates", nargs="+", required=True, metavar="POLICY:PANEL_COLS:BLOCK_M")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--nsight", action="store_true", help="Capture warmed prefill NVTX ranges")
    parser.add_argument("--route-ablation", action="store_true", help="Compare sorted route preparation with identical reuse")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().cuda()
    path = OutputWorkspaceExperts(model, False)
    config = model.config
    block_name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[config.model_type]
    down = getattr(model.model.layers[0], block_name).experts.down_proj
    experts, hidden, intermediate = down.shape
    del down
    budget = int(args.budget * 2**20)
    shape = (args.tokens, hidden, intermediate, experts, config.num_experts_per_tok)
    candidates = [parse_candidate(spec) for spec in args.candidates]
    policies = {policy for policy, _, _ in candidates}
    if not {"fixed", "reuse"} <= policies or len(policies) != len(candidates):
        parser.error("--candidates needs fixed and reuse configurations and one entry per policy")
    schedules = {
        policy: (make_plan(shape, (policy, width, m), budget), width, m)
        for policy, width, m in candidates
    }
    schedules["uncapped"] = (None, hidden, schedules["fixed"][2])
    route_options = {"reuse_tiled_private": "tiled_private", "reuse_tiled_lent": "tiled_lent"}
    if args.route_ablation:
        schedules.update({policy: schedules["reuse"] for policy in route_options})
    if "donate" in schedules:
        donated, width, block_m = schedules["donate"]
        schedules["donate_preserve"] = (
            plan_workspace(*shape, width, budget, reuse=False, fixed_schedule=donated), width, block_m,
        )
    if args.nsight:
        reused, width, block_m = schedules["reuse"]
        schedules["fixed_matched"] = (plan_workspace(*shape, width, budget, reuse=False), width, block_m)
        schedules["same_chunks_external"] = (
            plan_workspace(*shape, width, budget, reuse=False, fixed_schedule=reused), width, block_m,
        )
    raw = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(raw, return_tensors="pt", truncation=True,
                    max_length=max(WINDOWS.values()) + args.tokens).input_ids.cuda()
    rng = random.Random(args.seed)

    def warmup(prefill):
        path.route_prepare = "existing"
        path.schedule, _, path.block_m = schedules["uncapped"]
        expected = prefill().logits.cpu()
        for policy, (path.schedule, _, path.block_m) in schedules.items():
            path.route_prepare = route_options.get(policy, "existing")
            assert_bitwise_equal(prefill().logits.cpu(), expected)
        return expected

    cases = {}
    for split, offset in WINDOWS.items():
        sequence = ids[:, offset:offset + args.tokens]
        if sequence.shape[-1] != args.tokens:
            raise ValueError("Corpus cannot provide the requested input")

        def prefill(logits_to_keep=1, sequence=sequence):
            return model(sequence, use_cache=True, logits_to_keep=logits_to_keep)

        cases[split] = prefill

    if "donate" in schedules:
        for prefill in cases.values():
            # Compare every position in a separate check, outside the memory trials.
            path.schedule, _, path.block_m = schedules["uncapped"]
            expected = prefill(logits_to_keep=0).logits.cpu()
            path.schedule, _, path.block_m = schedules["donate"]
            assert_bitwise_equal(prefill(logits_to_keep=0).logits.cpu(), expected)

    traced_references = {split: warmup(prefill) for split, prefill in cases.items()} if args.nsight else {}
    layer_count = len(model.model.layers)
    with args.output.open("w", newline="") as file, capture_range(args.nsight):
        writer = None
        for split, prefill in cases.items():
            expected = traced_references[split] if args.nsight else warmup(prefill)
            for repeat in range(args.repeats + int(not args.nsight)):
                memory = repeat == args.repeats
                order = list(schedules)
                rng.shuffle(order)
                for policy in order:
                    path.schedule, width, path.block_m = schedules[policy]
                    path.route_prepare = route_options.get(policy, "existing")
                    panel_widths = [chunk.panel_cols for chunk in path.schedule.chunks] if path.schedule else [hidden]
                    chunk_count = len(panel_widths)
                    panels = sum(ceil(hidden / cols) for cols in panel_widths)
                    label = (f"output-workspace/{config.model_type}/{split}/{args.tokens}/{args.seed}/"
                             f"{repeat}/{policy}/{chunk_count}/{panels}p/{layer_count}")
                    output, stats = measure(prefill, label, args.nsight, memory)
                    assert_bitwise_equal(output.logits.cpu(), expected)
                    del output
                    row = {"model": config.model_type, "split": split, "tokens": args.tokens,
                           "seed": args.seed, "repeat": repeat,
                           "trial": "nsight" if args.nsight else ("memory" if memory else "timing"),
                           "policy": policy, "expert_cap_bytes": (
                               budget if path.schedule and path.schedule.allocated_bytes <= budget else None
                           ),
                           "chunk_count": chunk_count, "combine_launches_per_layer": panels,
                           "panel_cols": width, "block_m": path.block_m, "bitwise_equal": True,
                           "all_positions_bitwise_equal": True if policy == "donate" else None, **stats,
                           "tokens_per_s": args.tokens * 1000 / stats["wall_ms"]}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            file.flush()
            print(f"{config.model_type}: {split}, {args.tokens} tokens", flush=True)


if __name__ == "__main__":
    main()
