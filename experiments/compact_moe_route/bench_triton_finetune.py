"""Does training with the Triton layer follow the same loss curve as with grouped_mm?

A short fine-tuning run of Granite on WikiText tokens, once per experts
implementation from the same weights, the same batches in the same order and
the same optimizer: AdamW on the expert weights and routers of the last
--layers layers (the optimizer state of the whole model does not fit a 10 GB
card). Everything else is frozen. Each run records the training loss of every
step and the loss on held-out batches before, during and after. A second
grouped_mm run with the same seed gives the run-to-run floor.
"""

import argparse
import csv
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.integrations import moe as hf_moe

from experiments.compact_moe_route import triton_train_layer

hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_train", triton_train_layer.triton_train_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_train_none", triton_train_layer.triton_train_none_experts_forward)
RUNS = (("grouped_mm", "grouped_mm"), ("grouped_mm_again", "grouped_mm"), ("triton_train", "triton_train"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--triton", default="triton_train", help="registered name of the Triton layer to run")
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().train()
    stream = torch.load(args.tokens).cuda()
    per_batch = args.batch * args.length
    held_out = [stream[-(i + 1) * per_batch: stream.numel() - i * per_batch].view(args.batch, args.length)
                for i in range(args.eval_batches)]
    available = (stream.numel() - args.eval_batches * per_batch) // per_batch
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = [p for layer in model.model.layers[-args.layers:] for p in layer.block_sparse_moe.parameters()]
    for parameter in trainable:
        parameter.requires_grad_(True)
    initial = [p.detach().clone() for p in trainable]

    @torch.no_grad()
    def evaluate():
        model.eval()
        loss = sum(float(model(ids, labels=ids, use_cache=False).loss) for ids in held_out) / len(held_out)
        model.train()
        return loss

    rows = []
    for label, name in RUNS[:2] + ((args.triton, args.triton),):
        with torch.no_grad():
            for parameter, start in zip(trainable, initial):
                parameter.copy_(start)
        model.set_experts_implementation(name)
        torch.manual_seed(args.seed)
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
        generator = torch.Generator().manual_seed(args.seed)  # more steps than batches: further shuffled passes
        order = torch.cat([torch.randperm(available, generator=generator) for _ in range(-(-args.steps // available))])[: args.steps].tolist()
        held = evaluate()
        begin = time.perf_counter()
        for step, index in enumerate(order):
            ids = stream[index * per_batch: (index + 1) * per_batch].view(args.batch, args.length)
            optimizer.zero_grad(set_to_none=True)
            loss = model(ids, labels=ids, use_cache=False).loss
            loss.backward()
            optimizer.step()
            evaluated = (step + 1) % args.eval_every == 0
            if evaluated:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                held = evaluate()
                begin = time.perf_counter() - elapsed
            rows.append(dict(seed=args.seed, run=label, step=step, train_loss=float(loss), held_out_loss=held if evaluated or step == 0 else "",
                             seconds=time.perf_counter() - begin if evaluated else ""))
            if evaluated:
                print(rows[-1], flush=True)
        del optimizer
        torch.cuda.empty_cache()
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
