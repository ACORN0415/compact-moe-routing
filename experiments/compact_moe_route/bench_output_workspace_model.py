"""Apply the budgeted MoE schedules in every expert layer of model prefill."""

import argparse
import csv
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.compact_moe_route.bench_checkpoint import WINDOWS, assert_bitwise_equal
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_output_workspace import parse_candidate
from experiments.compact_moe_route.workspace_output import plan_workspace, run_output_workspace
from moe_forward import moe_forward


class OutputWorkspaceExperts(ExpertPath):
    schedule = None
    block_m = 32

    def make_forward(self, experts):
        up = experts.gate_up_proj.transpose(1, 2)
        down = experts.down_proj.transpose(1, 2)

        def forward(a, ids, probs):
            if self.schedule is None:
                return moe_forward(a, up, down, ids, probs, fused_swiglu=True,
                                   route_kernel_sort=True, config={"BLOCK_M": self.block_m})
            return run_output_workspace(a, ids, probs, (up, down), self.schedule, self.block_m)

        return forward


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=float, required=True, metavar="MIB")
    parser.add_argument("--candidates", nargs=2, required=True, metavar="POLICY:PANEL_COLS:BLOCK_M")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=4)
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
    if {policy for policy, _, _ in candidates} != {"fixed", "reuse"}:
        parser.error("--candidates needs one fixed and one reuse configuration")
    schedules = {
        policy: (plan_workspace(*shape, width, budget, reuse=policy == "reuse"), width, m)
        for policy, width, m in candidates
    }
    schedules["uncapped"] = (None, hidden, schedules["fixed"][2])
    raw = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(raw, return_tensors="pt", truncation=True,
                    max_length=max(WINDOWS.values()) + args.tokens).input_ids.cuda()
    rng = random.Random(args.seed)
    with args.output.open("w", newline="") as file:
        writer = None
        for split, offset in WINDOWS.items():
            sequence = ids[:, offset:offset + args.tokens]
            if sequence.shape[-1] != args.tokens:
                raise ValueError("Corpus cannot provide the requested input")
            def prefill():
                return model(sequence, use_cache=True, logits_to_keep=1)

            path.schedule, _, path.block_m = schedules["uncapped"]
            expected = prefill().logits.cpu()
            for schedule, _, path.block_m in schedules.values():
                path.schedule = schedule
                assert_bitwise_equal(prefill().logits.cpu(), expected)
            for repeat in range(args.repeats + 1):
                memory = repeat == args.repeats
                order = list(schedules)
                rng.shuffle(order)
                for policy in order:
                    path.schedule, width, path.block_m = schedules[policy]
                    output, stats = measure(prefill, policy, False, memory)
                    assert_bitwise_equal(output.logits.cpu(), expected)
                    del output
                    row = {"model": config.model_type, "split": split, "tokens": args.tokens,
                           "seed": args.seed, "repeat": repeat, "trial": "memory" if memory else "timing",
                           "policy": policy, "expert_cap_bytes": budget if path.schedule else None,
                           "chunk_count": len(path.schedule.chunks) if path.schedule else 1,
                           "panel_cols": width, "block_m": path.block_m, "bitwise_equal": True, **stats,
                           "tokens_per_s": args.tokens * 1000 / stats["wall_ms"]}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            file.flush()
            print(f"{config.model_type}: {split}, {args.tokens} tokens", flush=True)


if __name__ == "__main__":
    main()
