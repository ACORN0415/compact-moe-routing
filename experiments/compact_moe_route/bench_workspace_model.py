"""Compare ordered workspace schedules in a complete FP16 model prefill."""

import argparse
import csv
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.compact_moe_route.bench_checkpoint import WINDOWS, assert_bitwise_equal
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_workspace import candidate_options, run_workspace


class WorkspaceExpertPath(ExpertPath):
    options = {}

    def make_forward(self, experts):
        weights = (experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2))

        def forward(hidden_states, top_k_index, top_k_weights):
            return run_workspace(hidden_states, top_k_index, top_k_weights, weights,
                                 layout=self.layout, **self.options)
        return forward


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    methods = list(dict.fromkeys(("ordered", *args.methods)))
    configs = {m: candidate_options(m) for m in methods}
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().cuda()
    path = WorkspaceExpertPath(model, False)
    path.layout = "mixed"
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=6144).input_ids.cuda()
    rng = random.Random(args.seed)
    with args.output.open("w", newline="") as file:
        writer = None
        for split, offset in WINDOWS.items():
            seq = ids[:, offset:offset + 2048]
            if seq.shape[1] != 2048:
                raise ValueError("Corpus too short")
            def prefill():
                return model(seq, use_cache=True, logits_to_keep=1)

            path.options = configs["ordered"]
            baseline = prefill().logits.cpu()
            if not torch.isfinite(baseline).all():
                raise ValueError("Nonfinite baseline")
            for method in methods:
                path.options = configs[method]
                assert_bitwise_equal(prefill().logits.cpu(), baseline)

            for repeat in range(8):
                order = methods.copy()
                rng.shuffle(order)
                for method in order:
                    path.options = configs[method]
                    output, stats = measure(prefill, method, False, repeat == 7)
                    assert_bitwise_equal(output.logits.cpu(), baseline)
                    del output
                    row = {"model": model.config.model_type, "split": split, "repeat": repeat,
                           "trial": "memory" if repeat == 7 else "timing", "seed": args.seed,
                           "method": method, "tokens": 2048, "bitwise_equal": True, **stats}
                    if not writer:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
            file.flush()
            print(f"{model.config.model_type}: {split}", flush=True)


if __name__ == "__main__":
    main()
