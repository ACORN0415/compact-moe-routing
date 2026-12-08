"""A training step of the whole Granite model on release PyTorch: transformers' grouped_mm against the trainable Triton layer.

For each shape the benchmark runs forward, the language-model loss and
backward (no optimizer step; parameter gradients stay allocated) with each
experts implementation and records the step time in paired shuffled rounds,
the step peak above the model and its gradients (max_memory_allocated), the
bytes autograd retains per block type when each block returns, the loss, and
the relative L2 distance of three expert-weight gradients to grouped_mm's.
Budgets (fits_8gib, fits_10gib) are computed from the peak. The run stops
after the first shape where an implementation really runs out of memory; the
Triton layer is tried first so its row is kept when only grouped_mm fails.

Decision rule, the one of section 55: the memory result is a claim if the
step peak is at least 10% below grouped_mm's at the largest 512-token batch
both fit, dropped under 5%.
"""

import argparse
import csv
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from transformers.integrations import moe as hf_moe

from experiments.compact_moe_route import triton_train_layer



def grouped_mm_checkpointed_forward(self, hidden_states, top_k_index, top_k_weights):
    """Control for the recomputing Triton modes: transformers' grouped_mm under PyTorch's gradient checkpointing."""
    return checkpoint(hf_moe.grouped_mm_experts_forward, self, hidden_states, top_k_index, top_k_weights, use_reentrant=False)


hf_moe.ALL_EXPERTS_FUNCTIONS.register("grouped_mm_checkpointed", grouped_mm_checkpointed_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_train", triton_train_layer.triton_train_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_gemm_only", triton_train_layer.triton_gemm_only_train_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("padded_bmm", triton_train_layer.padded_bmm_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_train_projected", triton_train_layer.triton_train_projected_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_train_output", triton_train_layer.triton_train_output_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_train_none", triton_train_layer.triton_train_none_experts_forward)
NAMES = ("grouped_mm", "triton_train")


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return out.replace(", ", "/")


def main():
    global NAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--shapes", nargs="*", default=["1x128", "1x256", "1x512", "2x512", "1x1024", "3x512", "4x512", "2x1024", "5x512", "6x512"],
                        help="in growing order; the run stops after the first shape where an implementation does not fit")
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--names", nargs="*", default=list(NAMES))
    args = parser.parse_args()
    NAMES = tuple(args.names)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().train()
    stream = torch.load(args.tokens).cuda()
    layers = model.model.layers
    probes = {index: layers[index].block_sparse_moe.experts.down_proj for index in (0, len(layers) // 2, len(layers) - 1)}
    retained = {"moe": 0, "attention": 0}
    measuring = [False]

    def watch(kind):
        def before(module, inputs):
            if measuring[0]:
                module._allocated_before = torch.cuda.memory_allocated()

        def after(module, inputs, output):
            if measuring[0]:
                retained[kind] += torch.cuda.memory_allocated() - module._allocated_before
        return before, after

    for layer in layers:
        for kind, module in (("moe", layer.block_sparse_moe), ("attention", layer.self_attn)):
            before, after = watch(kind)
            module.register_forward_pre_hook(before)
            module.register_forward_hook(after)

    def step(ids):
        model.zero_grad(set_to_none=False)
        loss = model(ids, labels=ids, use_cache=False).loss
        loss.backward()
        return float(loss)

    step(stream[:64].view(1, 64))  # allocate every parameter gradient once
    rows = []
    for shape in args.shapes:
        batch, length = map(int, shape.split("x"))
        ids = stream[: batch * length].view(batch, length)
        facts = {}
        failed = None
        for name in sorted(NAMES, key=lambda name: name == "grouped_mm"):  # the Triton layers first: when grouped_mm does not fit, its row is still recorded
            try:
                model.set_experts_implementation(name)
                step(ids)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                retained.update(moe=0, attention=0)
                measuring[0] = True
                loss = step(ids)
                measuring[0] = False
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - before
                facts[name] = dict(model_and_gradient_bytes=before, step_peak_bytes=peak,
                                   fits_8gib=before + peak <= 8 * 2**30, fits_10gib=before + peak <= 10 * 2**30,
                                   moe_retained_bytes=retained["moe"], attention_retained_bytes=retained["attention"], loss=loss,
                                   grads={index: p.grad.double().cpu() for index, p in probes.items()})
            except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
                measuring[0] = False
                failed = name
                print(f"{name} {shape}: {type(error).__name__}", flush=True)
                break
        names = [name for name in NAMES if name in facts]
        if not names:
            break
        samples = {name: [] for name in names}
        order = list(names)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(0 if failed else args.rounds):  # a CUDA out-of-memory error leaves the context unusable
            rng.shuffle(order)
            for name in order:
                model.set_experts_implementation(name)
                torch.cuda.synchronize()
                begin = time.perf_counter()
                for _ in range(args.repeats):
                    step(ids)
                torch.cuda.synchronize()
                samples[name].append((time.perf_counter() - begin) / args.repeats * 1e3)
        end = telemetry()
        if failed:
            samples = {name: [float("nan")] for name in names}
        paired = "grouped_mm" in facts
        for name in names:
            ratios = [a / b for a, b in zip(samples[name], samples["grouped_mm"])] if paired else []
            mine = facts[name]
            row = dict(batch=batch, length=length, tokens=batch * length, implementation=name,
                       step_ms=statistics.median(samples[name]),
                       ratio_to_grouped_mm=statistics.median(ratios) if paired else "",
                       grouped_q1=statistics.quantiles(ratios, n=4)[0] if paired else "",
                       grouped_q3=statistics.quantiles(ratios, n=4)[2] if paired else "",
                       **{key: mine[key] for key in ("model_and_gradient_bytes", "step_peak_bytes", "fits_8gib", "fits_10gib",
                                                     "moe_retained_bytes", "attention_retained_bytes", "loss")},
                       peak_ratio_to_grouped_mm=mine["step_peak_bytes"] / facts["grouped_mm"]["step_peak_bytes"] if paired else "",
                       grouped_mm_ran=paired)
            for index in probes:
                base = facts["grouped_mm"]["grads"][index] if paired else None
                row[f"grad_rel_l2_layer{index}"] = float((mine["grads"][index] - base).norm() / base.norm()) if paired else ""
            row.update(torch=torch.__version__, gpu_start=start, gpu_end=end)
            rows.append(row)
            print(row, flush=True)
        if failed:
            break
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
