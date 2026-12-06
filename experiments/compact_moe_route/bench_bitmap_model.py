"""Test stable sorting and the bitmap variants through complete model prefill."""

import argparse
import csv
import random
from contextlib import nullcontext
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench_checkpoint import WINDOWS, assert_bitwise_equal
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bitmap_route import bitmap_up, combine_bitmap, prepare_bitmap
from src.moe_forward import combine, prepare_route


class BitmapExpertPath(ExpertPath):
    method = "stable_sort"

    def make_forward(self, experts):
        up = experts.gate_up_proj.transpose(1, 2)
        down = experts.down_proj.transpose(1, 2)

        def forward(a, ids, probs):
            materialized = not self.method.startswith("bitmap_bidir")
            with torch.cuda.nvtx.range("route_prepare") if self.trace else nullcontext():
                if self.method == "stable_sort":
                    route = prepare_route(ids, up.shape[0], index_layout="mixed", kernel_sort=True)
                else:
                    route = prepare_bitmap(ids, up.shape[0], materialize=materialized,
                                           implicit_gather=not materialized)
            if materialized:
                first = grouped_gemm_direct(a, up, route.offsets, token_ids=route.tokens, swiglu=True)
            else:
                first = bitmap_up(a, up, route, ids.numel())
            second = grouped_gemm_direct(first, down, route.offsets)
            del first
            with torch.cuda.nvtx.range("route_combine") if self.trace else nullcontext():
                if materialized:
                    return combine(second, route.inverse, probs, token_tiles=True)
                block = 1024 if self.method == "bitmap_bidir_n1024" else 256
                return combine_bitmap(second, ids, probs, route, block=block)

        return forward


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=(128, 2048))
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--wider-combine", action="store_true")
    parser.add_argument("--trace-repeats", type=int, default=1)
    args = parser.parse_args()
    if args.trace_repeats < 1:
        parser.error("--trace-repeats must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa",
        experts_implementation="eager",
    ).eval().cuda()
    path = BitmapExpertPath(model, args.nsight)
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=6144).input_ids.cuda()
    cases = [(size, split, ids[:, offset:offset + size]) for size in args.sizes for split, offset in WINDOWS.items()]
    methods = ("stable_sort", "bitmap_materialized", "bitmap_bidir")
    if args.wider_combine:
        methods += ("bitmap_bidir_n1024",)
    expected = {}
    for size, split, sequence in cases:
        if sequence.shape[1] != size:
            raise ValueError("Corpus too short")
        for method in methods:
            path.method = method
            logits = model(sequence, use_cache=True, logits_to_keep=1).logits.cpu()
            if method == "stable_sort":
                expected[size, split] = logits
            else:
                assert_bitwise_equal(logits, expected[size, split])
    rng = random.Random(args.seed)
    if args.nsight:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
    try:
        with args.output.open("w", newline="") as file:
            writer = None
            for size, split, sequence in cases:
                def call():
                    return model(sequence, use_cache=True, logits_to_keep=1)
                for repeat in range(args.trace_repeats if args.nsight else 10):
                    memory = not args.nsight and repeat == 9
                    order = list(methods)
                    rng.shuffle(order)
                    for method in order:
                        path.method = method
                        label = f"{model.config.model_type}/{split}/{size}/{method}/prefill"
                        output, stats = measure(call, label, args.nsight, memory)
                        assert_bitwise_equal(output.logits.cpu(), expected[size, split])
                        del output
                        row = {"model": model.config.model_type, "split": split, "tokens": size,
                               "method": method, "repeat": repeat, "seed": args.seed,
                               "trial": "memory" if memory else "timing", "bitwise_equal": True,
                               **stats, "tokens_per_s": size * 1000 / stats["wall_ms"]}
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                file.flush()
                print(f"{model.config.model_type}: {split}, {size} tokens", flush=True)
    finally:
        if args.nsight:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
