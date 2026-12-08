"""How many tokens a training step of the whole Granite model fits: transformers' grouped_mm against the checkpoint ops.

For growing batches the benchmark runs forward, the language-model loss and
backward through GraniteMoeForCausalLM with each experts implementation and
records, per step:

  step_peak_bytes        torch.cuda.max_memory_allocated above the model and its
                         already allocated parameter gradients (not reserved
                         memory, and independent of other processes)
  fits_8gib / fits_10gib whether model + gradients + peak is within that budget,
                         computed from the peak, not from an actual OOM
  moe_retained_bytes     bytes still allocated when each MoE block returns,
  attention_retained_bytes   summed over the 24 layers (what autograd holds for
                         backward), and the same for the attention blocks
  forward_retained_bytes everything alive after the forward, before backward
  loss, grad_rel_l2      loss and relative L2 distance of one expert weight's
                         gradient to grouped_mm's; grouped_mm's own row holds the
                         distance between two of its runs (the noise floor)

Decision rule fixed before the run: the memory result is kept as a claim if
the checkpoint step peak is at least 10% below grouped_mm's at the largest
512-token batch that fits, dropped if the difference is under 5%, and
reported as inconclusive in between.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from experiments.compact_moe_route.bench_aten_model import telemetry  # also registers moe_checkpoint

NAMES = ("grouped_mm", "moe_checkpoint")
GIB = 2**30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--shapes", nargs="*", default=["1x128", "1x256", "1x512", "2x512", "1x1024", "3x512", "4x512"],
                        help="in growing order; the run stops at the first shape that does not fit the card")
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().train()
    stream = torch.load(args.tokens).cuda()
    probe = model.model.layers[0].block_sparse_moe.experts.down_proj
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

    for layer in model.model.layers:
        for kind, module in (("moe", layer.block_sparse_moe), ("attention", layer.self_attn)):
            before, after = watch(kind)
            module.register_forward_pre_hook(before)
            module.register_forward_hook(after)

    def step(ids):
        model.zero_grad(set_to_none=False)
        loss = model(ids, labels=ids, use_cache=False).loss
        alive = torch.cuda.memory_allocated()
        loss.backward()
        return float(loss), alive

    step(stream[:64].view(1, 64))  # allocate every parameter gradient once
    rows = []
    for shape in args.shapes:
        batch, length = map(int, shape.split("x"))
        ids = stream[: batch * length].view(batch, length)
        results = {}
        reference = None
        failed = False
        for name in NAMES:
            model.set_experts_implementation(name)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = telemetry()
            try:
                retained.update(moe=0, attention=0)
                measuring[0] = True
                loss, alive = step(ids)
                measuring[0] = False
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - before
                gradient = probe.grad.float().clone()
                if name == "grouped_mm":
                    step(ids)
                    reference = gradient
                    distance = float((probe.grad.float() - reference).norm() / reference.norm())
                else:
                    distance = float((gradient - reference).norm() / reference.norm()) if reference is not None else ""
                times = []
                for _ in range(args.steps):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    step(ids)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - begin) * 1e3)
                results[name] = dict(
                    ran=True, model_and_gradient_bytes=before, step_peak_bytes=peak,
                    fits_8gib=before + peak <= 8 * GIB, fits_10gib=before + peak <= 10 * GIB,
                    forward_retained_bytes=alive - before, moe_retained_bytes=retained["moe"],
                    attention_retained_bytes=retained["attention"], step_ms=statistics.median(times), loss=loss,
                    grad_rel_l2=distance)
                del gradient
            except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
                measuring[0] = False
                results[name] = dict(ran=False, model_and_gradient_bytes=before, step_peak_bytes="", fits_8gib="",
                                     fits_10gib="", forward_retained_bytes="", moe_retained_bytes="",
                                     attention_retained_bytes="", step_ms="", loss="", grad_rel_l2="")
                print(f"{name} {shape}: {type(error).__name__}", flush=True)
                failed = True  # a CUDA out-of-memory error leaves the context unusable: stop and write what ran
                break
            results[name]["gpu"] = start
        if failed:
            break
        reference = None
        for name in NAMES:
            base, mine = results["grouped_mm"], results[name]
            both = base["ran"] and mine["ran"]
            rows.append(dict(
                batch=batch, length=length, tokens=batch * length, implementation=name, **mine,
                peak_ratio_to_grouped_mm=mine["step_peak_bytes"] / base["step_peak_bytes"] if both else "",
                time_ratio_to_grouped_mm=mine["step_ms"] / base["step_ms"] if both else ""))
            print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
