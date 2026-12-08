"""One MoE layer, forward plus backward, on real Granite and Qwen weights: is the Triton result specific to Granite?

Sections 56-62 use one model. This runs a training step of a single experts
layer (loss = sum of output times a fixed random tensor; gradients for the
input, both weights and the router probabilities) on dumped real weights and
routes of Granite (32 experts, hidden 1,024) and Qwen layer 19 (256 experts,
hidden 2,048), with transformers' own grouped_mm function called on a shim
module and the implementations of triton_train_layer.py. Times are paired
shuffled rounds; the step peak is max_memory_allocated above inputs, weights
and their gradients.
"""

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import torch
from transformers.integrations import moe as hf_moe

from experiments.compact_moe_route import triton_train_layer as layer


class Experts:
    """The attributes transformers' experts functions read, around dumped weights in (experts, out, in) layout."""

    has_gate, has_bias, is_transposed, has_post_expert_norm, _is_expert_parallel = True, False, False, False, False

    def __init__(self, gate_up, down):
        self.gate_up_proj, self.down_proj, self.num_experts = gate_up, down, gate_up.shape[0]

    @staticmethod
    def _apply_gate(gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up


METHODS = {
    "grouped_mm": hf_moe.grouped_mm_experts_forward,
    "padded_bmm": layer.padded_bmm_experts_forward,
    "triton_gemm_only": layer.triton_gemm_only_train_experts_forward,
    "triton_fused": layer.triton_train_experts_forward,
    "triton_fused_keep_none": layer.triton_train_none_experts_forward,
    "triton_fused_keep_projected": layer.triton_train_projected_experts_forward,
}


def cases(args):
    for item in torch.load(args.real_granite, map_location="cpu"):
        yield item["model"], item["sample"], item["a"], item["ids"], item["probs"], item["gate_up"], item["down"]
    qwen = torch.load(args.real_qwen, map_location="cpu")
    for item in qwen["batches"]:
        yield item["model"], item["sample"], item["a"], item["ids"], item["probs"], qwen["gate_up"], qwen["down"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--real-granite", type=Path, required=True)
    parser.add_argument("--real-qwen", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="*", default=[512, 2048])
    parser.add_argument("--models", nargs="*", default=["granite", "qwen36"])
    parser.add_argument("--methods", nargs="*", default=list(METHODS), help="grouped_mm is always needed as the baseline")
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = []
    cached = (None, None)
    for model, sample, a, ids, probs, gate_up, down in cases(args):
        if model not in args.models:
            continue
        if cached[0] is not gate_up:  # dumps are (experts, in, out) float16
            del cached
            torch.cuda.empty_cache()
            weights = [w.cuda().to(torch.bfloat16).transpose(1, 2).contiguous().requires_grad_() for w in (gate_up, down)]
            cached = (gate_up, weights)
        experts = Experts(*cached[1])
        for tokens in args.tokens:
            hidden = a[:tokens].cuda().to(torch.bfloat16).requires_grad_()
            index = ids[:tokens].cuda().long()
            weight = probs[:tokens].cuda().to(torch.bfloat16).requires_grad_()
            target = torch.randn(tokens, hidden.shape[1], device="cuda", generator=torch.Generator("cuda").manual_seed(0)).to(torch.bfloat16)
            leaves = (hidden, weight, *cached[1])

            def step(name):
                for leaf in leaves:
                    leaf.grad = None
                out = METHODS[name](experts, hidden, index, weight)
                (out * target).sum().backward()
                return out

            facts, names = {}, []
            for name in args.methods:
                print(f"measuring {name}: {sample} {tokens}", flush=True)
                try:
                    step(name)
                    for leaf in leaves:
                        leaf.grad = None
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    out = step(name)
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() - before - sum(leaf.grad.numel() * leaf.grad.element_size() for leaf in leaves) - out.numel() * out.element_size()
                    # Baseline gradients wait on the host: Qwen's weight gradients are 1.6 GB per method.
                    if name == "grouped_mm":
                        reference = [out.detach().cpu()] + [leaf.grad.cpu() for leaf in leaves]
                    distances = []
                    for mine, theirs in zip([out.detach()] + [leaf.grad for leaf in leaves], reference):
                        theirs = theirs.cuda()
                        distances.append(float((mine.float() - theirs.float()).norm() / theirs.float().norm()))
                        del theirs
                    facts[name] = dict(peak=peak, distances=distances)
                    names.append(name)
                    del out
                except torch.OutOfMemoryError:
                    print(f"{name} does not fit: {sample} {tokens}", flush=True)
                    torch.cuda.empty_cache()
            samples = {name: [] for name in names}
            order = list(names)
            rng = random.Random(11)
            for _ in range(args.rounds):
                rng.shuffle(order)
                for name in order:
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    for _ in range(args.repeats):
                        step(name)
                    torch.cuda.synchronize()
                    samples[name].append((time.perf_counter() - begin) / args.repeats * 1e3)
            base = facts["grouped_mm"]
            for name in names:
                ratios = [x / y for x, y in zip(samples[name], samples["grouped_mm"])]
                mine = facts[name]
                relative = mine["distances"][1:]
                rows.append(dict(
                    model=model, sample=sample, tokens=tokens, experts=experts.num_experts, method=name,
                    step_ms=statistics.median(samples[name]), step_ratio=statistics.median(ratios),
                    q1=statistics.quantiles(ratios, n=4)[0], q3=statistics.quantiles(ratios, n=4)[2],
                    step_peak_bytes=mine["peak"], peak_ratio=mine["peak"] / base["peak"],
                    output_rel_l2=mine["distances"][0],
                    grad_input_rel_l2=relative[0], grad_probs_rel_l2=relative[1],
                    grad_gate_up_rel_l2=relative[2], grad_down_rel_l2=relative[3], torch=torch.__version__))
                print(rows[-1], flush=True)
            del facts, reference
            with args.output.open("w", newline="") as f:  # rewritten per case: a CUDA out-of-memory error ends the process
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
