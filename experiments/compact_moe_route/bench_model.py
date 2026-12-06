"""Benchmark complete FP16 inference with project experts and two index layouts."""

import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.compact_moe_route.bench_checkpoint import LAYOUTS, WINDOWS, assert_bitwise_equal
from src.granite_prepare import benchmark_provenance
from src.moe_forward import moe_forward, prepare_route


class ExpertPath:
    def __init__(self, model, trace):
        block_name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model.config.model_type]
        self.layout = "int32"
        self.trace = trace
        for layer in model.model.layers:
            experts = getattr(layer, block_name).experts
            experts.forward = self.make_forward(experts)

    def make_forward(self, experts):
        gate_up = experts.gate_up_proj.transpose(1, 2)
        down = experts.down_proj.transpose(1, 2)

        def forward(hidden_states, top_k_index, top_k_weights):
            with torch.cuda.nvtx.range("project_moe") if self.trace else nullcontext():
                route = prepare_route(top_k_index, down.shape[0], kernel_sort=True, index_layout=self.layout)
                return moe_forward(hidden_states, gate_up, down, top_k_index, top_k_weights,
                                   route=route, fused_swiglu=True)
        return forward


def measure(call, label, trace, measure_memory):
    torch.cuda.synchronize()
    if measure_memory:
        torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with torch.cuda.nvtx.range(label) if trace else nullcontext():
        cpu_start = time.perf_counter()
        start.record()
        result = call()
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter() - cpu_start) * 1000
    peak = torch.cuda.max_memory_allocated()
    return result, {
        "wall_ms": wall_ms, "cuda_ms": start.elapsed_time(end),
        "resident_bytes": resident, "peak_allocated_bytes": peak,
        "additional_peak_bytes": peak - resident,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def decode(model, first, cache, steps):
    token = first
    tokens = torch.empty((first.shape[0], steps), device=first.device, dtype=first.dtype)
    for step in range(steps):
        result = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        tokens[:, step:step + 1].copy_(token)
    return tokens, result.logits


def run_request(model, path, input_ids, layout, split, steps, trace, measure_memory):
    path.layout = layout
    prompt = input_ids.shape[1]
    mode = "cold_allocator" if measure_memory else "warm_allocator"
    label = f"{model.config.model_type}/{split}/{prompt}/{layout}/{mode}"
    prefill, prefill_stats = measure(lambda: model(input_ids, use_cache=True, logits_to_keep=1),
                                    f"{label}/prefill", trace, measure_memory)
    first = prefill.logits[:, -1].argmax(-1, keepdim=True)
    (tokens, last), decode_stats = measure(
        lambda: decode(model, first, prefill.past_key_values, steps), f"{label}/decode", trace, measure_memory,
    )
    return (prefill.logits.cpu(), first.cpu(), tokens.cpu(), last.cpu()), {
        "prefill": prefill_stats, "decode": decode_stats,
    }


def compare_outputs(reference, candidate):
    for expected, actual in zip(reference, candidate, strict=True):
        if actual.dtype == torch.float16:
            assert_bitwise_equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for logits in (candidate[0], candidate[-1]):
        if not torch.isfinite(logits).all():
            raise ValueError("Unexpected non-finite logits")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompts", type=int, nargs="+", default=(128, 2048))
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13, help="Shuffle seed for layout order")
    parser.add_argument("--nsight", action="store_true", help="Capture warmed, NVTX-annotated requests")
    args = parser.parse_args()
    if min(args.prompts) < 1 or args.steps < 1 or args.repeats < 1:
        parser.error("Prompt lengths, decode steps and repetitions must be positive")

    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().cuda()
    path = ExpertPath(model, args.nsight)
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=6144).input_ids.cuda()
    cases = [(split, ids[:, offset:offset + length].contiguous())
             for length in args.prompts for split, offset in WINDOWS.items()]
    if any(seq.shape[1] != length for (_, seq), length in zip(cases, [n for n in args.prompts for _ in WINDOWS])):
        raise ValueError("Corpus must provide the full requested prompts")
    if not args.nsight:
        provenance = benchmark_provenance(args.model, args.corpus)
        provenance.update({"model_type": model.config.model_type, "layers": len(model.model.layers),
                           "torch": torch.__version__, "cuda": torch.version.cuda,
                           "gpu": torch.cuda.get_device_name(), "dtype": "float16",
                           "attention": "sdpa", "decode_steps": args.steps, "order_seed": args.seed})
        args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")

    for split, sequence in cases:
        outputs = [run_request(model, path, sequence, layout, split, args.steps, False, False)[0]
                   for layout in LAYOUTS]
        compare_outputs(*outputs)

    rng = random.Random(args.seed)
    if args.nsight:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
    try:
        with args.output.open("w", newline="") as file:
            writer = None
            for split, sequence in cases:
                trials = [("trace", 0), ("trace_memory", 0)] if args.nsight else [
                    *(("timing", repeat) for repeat in range(args.repeats)), ("memory", 0),
                ]
                for trial, repeat in trials:
                    order = list(LAYOUTS)
                    rng.shuffle(order)
                    outputs = {}
                    for layout in order:
                        outputs[layout], stats = run_request(
                            model, path, sequence, layout, split, args.steps, args.nsight,
                            trial in ("memory", "trace_memory"),
                        )
                        for stage, values in stats.items():
                            work = sequence.shape[1] if stage == "prefill" else args.steps
                            row = {"model": model.config.model_type, "split": split,
                                   "prompt_tokens": sequence.shape[1], "trial": trial, "repeat": repeat,
                                   "layout": layout, "stage": stage, "tokens": work, **values,
                                   "tokens_per_s": work * 1000 / values["wall_ms"]}
                            if writer is None:
                                writer = csv.DictWriter(file, fieldnames=row.keys())
                                writer.writeheader()
                            writer.writerow(row)
                    compare_outputs(outputs["int32"], outputs["mixed"])
                    file.flush()
                print(f"{model.config.model_type}: {split}, {sequence.shape[1]} prompt tokens", flush=True)
    finally:
        if args.nsight:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
