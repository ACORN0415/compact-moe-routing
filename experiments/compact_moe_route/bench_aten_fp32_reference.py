"""Which bfloat16 experts implementation is closer to the FP32 model?

The checkpoint combine accumulates the top-k weighted rows in FP32 and rounds
once; transformers' grouped_mm multiplies and sums in bfloat16. Section 55
found their gradients 10-16% apart while grouped_mm repeats exactly. This
benchmark measures both against the same model converted to FP32:

  1. FP32 model: logits, loss and the gradients of three expert weights
     (down_proj of the first, middle and last layer) with grouped_mm (the
     reference) and with the eager loop, whose distance to the reference is
     the FP32 floor.
  2. The same model converted to bfloat16: each implementation, and
     grouped_mm a second time.

Distances are relative L2 to the FP32 grouped_mm reference. Only the three
probe weights require gradients, so the FP32 model fits a 10 GB card.
"""

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from experiments.compact_moe_route import bench_aten_model  # noqa: F401  registers moe_checkpoint

BF16_NAMES = ("eager", "grouped_mm", "moe_checkpoint")


def relative(value, reference):
    return float((value - reference).norm() / reference.norm())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="*", default=[128, 512])
    parser.add_argument("--prompts", type=int, default=8)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).cuda().train()
    stream = torch.load(args.tokens).cuda()
    layers = model.model.layers
    probes = {index: layers[index].block_sparse_moe.experts.down_proj for index in (0, len(layers) // 2, len(layers) - 1)}
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in probes.values():
        parameter.requires_grad_(True)
    cases = []
    for length in args.lengths:
        stride = (stream.numel() - length) // max(args.prompts - 1, 1)
        cases += [(length, prompt, stream[prompt * stride: prompt * stride + length].view(1, length))
                  for prompt in range(args.prompts)]

    def run(name, ids):
        model.set_experts_implementation(name)
        model.zero_grad()
        out = model(ids, labels=ids, use_cache=False)
        out.loss.backward()
        return dict(logits=out.logits.detach().float().cpu(), loss=float(out.loss),
                    grads={index: p.grad.detach().double().cpu() for index, p in probes.items()})

    rows = []

    def record(length, prompt, name, dtype, mine, reference):
        row = dict(length=length, prompt=prompt, implementation=name, dtype=dtype, loss=mine["loss"],
                   loss_abs_diff=abs(mine["loss"] - reference["loss"]),
                   logits_rel_l2=relative(mine["logits"].double(), reference["logits"].double()),
                   logits_max_abs_diff=float((mine["logits"] - reference["logits"]).abs().max()),
                   argmax_agreement=float((mine["logits"].argmax(-1) == reference["logits"].argmax(-1)).double().mean()))
        for index in probes:
            row[f"grad_rel_l2_layer{index}"] = relative(mine["grads"][index], reference["grads"][index])
        rows.append(row)
        print(row, flush=True)

    # The checkpoint is bfloat16, so loading it as FP32 and converting back is exact.
    references = {}
    for length, prompt, ids in cases:
        references[(length, prompt)] = run("grouped_mm", ids)
        record(length, prompt, "eager", "float32", run("eager", ids), references[(length, prompt)])
    model.to(torch.bfloat16)
    for length, prompt, ids in cases:
        for name in BF16_NAMES + ("grouped_mm",):
            label = "grouped_mm_again" if len([r for r in rows if r["length"] == length and r["prompt"] == prompt and r["implementation"] == name and r["dtype"] == "bfloat16"]) else name
            record(length, prompt, label, "bfloat16", run(name, ids), references[(length, prompt)])
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
