"""Whole Granite model on a release PyTorch build: transformers' grouped_mm against the Triton fused layer.

Runs with stock PyTorch, Triton and transformers (no fork). The model is the
unmodified GraniteMoeForCausalLM; only the experts implementation changes:

  grouped_mm         transformers' default: sort, torch grouped_mm, inverse gather, sum
  triton_checkpoint  this repository's layer: checkpoint route (no sort), the FC1
                     gather and SwiGLU fused into the first grouped GEMM, a second
                     grouped GEMM, and the fused slot-order FP32 combine
  triton_mixed       the same GEMMs with stored mixed-width maps instead of
                     checkpoints (kernel sort, fused token-tile combine)
  triton_gemm_only   (--split) transformers' grouped path with only torch's
                     grouped_mm replaced by the unfused Triton GEMM: what the
                     GEMM kernel alone is worth

SonicMoE and DeepGEMM, the fused paths transformers ships, need SM90 or newer
and do not load on this GPU. The Triton paths are forward only. Expert
weights are transposed once per layer into the (experts, in, out) layout the
Triton GEMM reads; that copy is made before timing and counted in no peak.
"""

import argparse
import csv
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.integrations import moe as hf_moe

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.triton_train_layer import padded_bmm_experts_forward
from moe_forward import combine, prepare_route


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return out.replace(", ", "/")


def _weights(self):
    if not hasattr(self, "_triton_gate_up"):
        self._triton_gate_up = self.gate_up_proj.detach().transpose(1, 2).contiguous()
        self._triton_down = self.down_proj.detach().transpose(1, 2).contiguous()
    return self._triton_gate_up, self._triton_down


def triton_checkpoint_forward(self, hidden_states, top_k_index, top_k_weights):
    gate_up, down = _weights(self)
    ids = top_k_index.to(torch.uint8)
    route = prepare_checkpoints(ids, self.num_experts, window_tokens=512)
    fc1 = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
    expand_checkpoints(ids, route, fc1, expert_order=True, tile_tokens="auto")
    activated = grouped_gemm_direct(hidden_states, gate_up, route.offsets, token_ids=fc1, swiglu=True)
    return combine_checkpoints(grouped_gemm_direct(activated, down, route.offsets), ids, top_k_weights, route)


def triton_mixed_forward(self, hidden_states, top_k_index, top_k_weights):
    gate_up, down = _weights(self)
    route = prepare_route(top_k_index.int(), self.num_experts, kernel_sort=True, index_layout="mixed")
    activated = grouped_gemm_direct(hidden_states, gate_up, route.offsets, token_ids=route.tokens, swiglu=True)
    return combine(grouped_gemm_direct(activated, down, route.offsets), route.inverse, top_k_weights, token_tiles=True)


def triton_gemm_only_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' grouped path with only torch's grouped_mm replaced by the Triton GEMM (nothing fused)."""
    gate_up, down = _weights(self)
    tokens, top_k = top_k_index.shape
    expert_ids, perm = torch.sort(top_k_index.reshape(-1))
    counts = torch.histc(expert_ids.int(), bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
    projected = self._apply_gate(grouped_gemm_direct(hidden_states[perm // top_k], gate_up, offsets))
    weighted = grouped_gemm_direct(projected, down, offsets) * top_k_weights.reshape(-1)[perm].unsqueeze(-1)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), device=perm.device)
    return weighted[inverse].view(tokens, top_k, -1).sum(dim=1).to(hidden_states.dtype)


hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_gemm_only", triton_gemm_only_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("padded_bmm", padded_bmm_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_checkpoint", triton_checkpoint_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("triton_mixed", triton_mixed_forward)
NAMES = ("eager", "grouped_mm", "triton_checkpoint", "triton_mixed")


def timed(run, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e6


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True, help="1D tensor of token IDs")
    parser.add_argument("--shapes", nargs="*", default=["1x128", "1x512", "1x2048", "8x512", "4x2048"])
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--split", action="store_true",
                        help="replace triton_mixed by triton_gemm_only: transformers' path with only the GEMM swapped")
    parser.add_argument("--names", nargs="*", help="implementations to time besides eager and grouped_mm")
    args = parser.parse_args()
    global NAMES
    if args.split:
        NAMES = ("eager", "grouped_mm", "triton_gemm_only", "triton_checkpoint")
    if args.names:
        NAMES = ("eager", "grouped_mm", *args.names)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    stream = torch.load(args.tokens).cuda()
    rows = []
    for shape in args.shapes:
        batch, length = map(int, shape.split("x"))
        ids = stream[: batch * length].view(batch, length)

        def run():
            return model(ids, use_cache=False).logits[:, -1]

        outputs = {}
        for name in NAMES:
            model.set_experts_implementation(name)
            try:
                run()
                outputs[name] = run().float()
            except torch.OutOfMemoryError:
                print(f"{name} does not fit at {shape}", flush=True)
                torch.cuda.empty_cache()
        names = tuple(outputs)
        samples = {name: [] for name in names}
        order = list(names)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                model.set_experts_implementation(name)
                samples[name].append(timed(run, args.repeats if name != "eager" else 1))
        end = telemetry()
        for name in names:
            model.set_experts_implementation(name)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - before
            ratios = [a / b for a, b in zip(samples[name], samples["grouped_mm"])]
            rows.append(dict(
                batch=batch, length=length, tokens=batch * length, implementation=name,
                forward_us=statistics.median(samples[name]), ratio_to_grouped_mm=statistics.median(ratios),
                grouped_q1=statistics.quantiles(ratios, n=4)[0], grouped_q3=statistics.quantiles(ratios, n=4)[2],
                forward_peak_bytes=peak,
                logits_max_abs_diff_to_eager=float((outputs[name] - outputs["eager"]).abs().max()),
                logits_max_abs_diff_to_grouped_mm=float((outputs[name] - outputs["grouped_mm"]).abs().max()),
                logits_max_abs=float(outputs["eager"].abs().max()),
                next_token_agrees=bool((outputs[name].argmax(-1) == outputs["eager"].argmax(-1)).all()),
                torch=torch.__version__, gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
