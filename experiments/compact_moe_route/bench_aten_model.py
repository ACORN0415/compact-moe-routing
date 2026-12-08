"""Whole Granite model: transformers' experts implementations against the fork's checkpoint ops.

Runs with the source-built PyTorch fork and transformers. The model is the
unmodified GraniteMoeForCausalLM; only `config._experts_implementation`
changes between runs:

  eager            the model's own loop over the experts that were hit
  grouped_mm       transformers' default: sort + grouped_mm + inverse gather + sum
  batched_mm       transformers' decode path: per-route expert weights and bmm,
                   no sort; generate() switches grouped_mm to this while decoding
  checkpoint_or_batched  (generation only) checkpoint ops, batched_mm below 64 tokens
  moe_checkpoint   registered here: _moe_checkpoint_route / _permute, the same
                   grouped linears, _moe_checkpoint_combine

With --split two hybrids are added: transformers' sort with the experimental
fused combine over a stored inverse map, and checkpoint-built maps with the
same combine.

Reported per batch shape: paired forward times of the whole model, the peak
allocation of one forward, and the logits against the eager implementation
(largest absolute difference and next-token agreement). Decode rows time one
new token on a cached prefix. With --train the benchmark times forward, the
language-model loss and backward through the whole model instead, and
compares the loss and one expert weight's gradient with eager.
"""

import argparse
import copy
import csv
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import _moe_routing as moe
from transformers import AutoModelForCausalLM
from transformers.integrations import moe as hf_moe


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return out.replace(", ", "/")


def checkpoint_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    route = moe.checkpoint_route(top_k_index, self.num_experts)
    rows = hidden_states.index_select(0, moe.checkpoint_permute(top_k_index, route, expert_order=True))
    out = hf_moe._grouped_linear(rows, self.gate_up_proj, route.offsets, is_transposed=self.is_transposed)
    out = hf_moe._grouped_linear(self._apply_gate(out), self.down_proj, route.offsets, is_transposed=self.is_transposed)
    return moe.checkpoint_combine(out, top_k_index, top_k_weights, route)


def sort_map_combine_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """transformers' sort and offsets, then the fused combine over the stored inverse map."""
    top_k = top_k_index.size(-1)
    ids, perm = torch.sort(top_k_index.reshape(-1))
    offsets = torch.cumsum(torch.histc(ids.int(), bins=self.num_experts, min=0, max=self.num_experts - 1), dim=0,
                           dtype=torch.int32)
    out = hf_moe._grouped_linear(hidden_states[perm // top_k], self.gate_up_proj, offsets,
                                 is_transposed=self.is_transposed)
    out = hf_moe._grouped_linear(self._apply_gate(out), self.down_proj, offsets, is_transposed=self.is_transposed)
    inverse = torch.empty(perm.numel(), dtype=torch.int32, device=perm.device)
    inverse[perm] = torch.arange(perm.numel(), dtype=torch.int32, device=perm.device)
    return torch._moe_map_combine(out, inverse.view_as(top_k_index), top_k_weights)


def checkpoint_maps_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Both maps from the checkpoint ops and kept, fused combine over the inverse map."""
    route = moe.checkpoint_route(top_k_index, self.num_experts)
    rows = hidden_states.index_select(0, moe.checkpoint_permute(top_k_index, route, expert_order=True))
    inverse = moe.checkpoint_permute(top_k_index, route, expert_order=False).view_as(top_k_index)
    out = hf_moe._grouped_linear(rows, self.gate_up_proj, route.offsets, is_transposed=self.is_transposed)
    out = hf_moe._grouped_linear(self._apply_gate(out), self.down_proj, route.offsets, is_transposed=self.is_transposed)
    return torch._moe_map_combine(out, inverse, top_k_weights)


def checkpoint_or_batched_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Checkpoint ops for grouped work, transformers' batched_mm below 64 tokens (what generate() does to grouped_mm)."""
    if hidden_states.size(0) < 64:
        return hf_moe.batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    return checkpoint_experts_forward(self, hidden_states, top_k_index, top_k_weights)


hf_moe.ALL_EXPERTS_FUNCTIONS.register("moe_checkpoint", checkpoint_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("checkpoint_or_batched", checkpoint_or_batched_experts_forward)
GENERATE_NAMES = ("eager", "grouped_mm", "moe_checkpoint", "checkpoint_or_batched")
hf_moe.ALL_EXPERTS_FUNCTIONS.register("sort_map_combine", sort_map_combine_experts_forward)
hf_moe.ALL_EXPERTS_FUNCTIONS.register("checkpoint_maps", checkpoint_maps_experts_forward)
NAMES = ("eager", "grouped_mm", "batched_mm", "moe_checkpoint")
SPLIT_NAMES = ("eager", "grouped_mm", "sort_map_combine", "checkpoint_maps", "moe_checkpoint")


def timed(run, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e6


def train_main(args, model, stream, use):
    """Forward, loss and backward through the whole model; no optimizer step."""
    probe = model.model.layers[0].block_sparse_moe.experts.down_proj
    rows = []
    for batch, length in ((1, 128), (1, 512)):
        ids = stream[: batch * length].view(batch, length)

        def run():
            model.zero_grad(set_to_none=False)  # gradients stay allocated, so the peak below is activations
            loss = model(ids, labels=ids, use_cache=False).loss
            loss.backward()
            return loss

        grads, losses = {}, {}
        for name in NAMES:
            use(name)
            run()
            losses[name] = float(run())
            grads[name] = probe.grad.float().clone()
        samples = {name: [] for name in NAMES}
        order = list(NAMES)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                use(name)
                samples[name].append(timed(run, args.repeats))
        end = telemetry()
        for name in NAMES:
            use(name)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - before
            ratios = [a / b for a, b in zip(samples[name], samples["grouped_mm"])]
            rows.append(dict(
                batch=batch, tokens=length, implementation=name, step_us=statistics.median(samples[name]),
                ratio_to_grouped_mm=statistics.median(ratios), grouped_q1=statistics.quantiles(ratios, n=4)[0],
                grouped_q3=statistics.quantiles(ratios, n=4)[2], step_peak_bytes=peak, loss=losses[name],
                loss_eager=losses["eager"],
                grad_rel_l2_to_eager=float((grads[name] - grads["eager"]).norm() / grads["eager"].norm()),
                gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
    return rows


@torch.inference_mode()
def generate_main(args, model, stream, use):
    """Greedy generation of new tokens from a 512-token prompt."""
    rows = []
    NAMES = GENERATE_NAMES
    for batch in (1, 8):
        ids = stream[: batch * 512].view(batch, 512)

        def run():
            return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.generate,
                                  min_new_tokens=args.generate, do_sample=False, pad_token_id=0)[:, 512:]

        tokens = {}
        for name in NAMES:
            use(name)
            run()
            tokens[name] = run()
        samples = {name: [] for name in NAMES}
        order = list(NAMES)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                use(name)
                samples[name].append(timed(run, 1))
        end = telemetry()
        for name in NAMES:
            ratios = [a / b for a, b in zip(samples[name], samples["grouped_mm"])]
            same = (tokens[name] == tokens["eager"])
            rows.append(dict(
                batch=batch, prompt_tokens=512, new_tokens=args.generate, implementation=name,
                generate_us=statistics.median(samples[name]),
                tokens_per_second=batch * args.generate / statistics.median(samples[name]) * 1e6,
                ratio_to_grouped_mm=statistics.median(ratios), grouped_q1=statistics.quantiles(ratios, n=4)[0],
                grouped_q3=statistics.quantiles(ratios, n=4)[2],
                sequences_equal_to_eager=int(same.all(1).sum()),
                first_difference=int((~same).float().argmax(1).min()) if not same.all() else -1,
                gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True, help="1D tensor of token IDs")
    parser.add_argument("--prefill", type=int, nargs="*", default=[128, 512, 2048])
    parser.add_argument("--batch-prefill", type=int, nargs="*", default=[8], help="batches of 512 tokens")
    parser.add_argument("--decode-batch", type=int, nargs="*", default=[1, 16])
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--train", action="store_true", help="time forward, loss and backward instead")
    parser.add_argument("--generate", type=int, default=0, help="time greedy generation of this many tokens instead")
    parser.add_argument("--split", action="store_true",
                        help="add two hybrids (needs the fork's moe-map-combine-experiment branch)")
    args = parser.parse_args()
    global NAMES
    if args.split:
        NAMES = SPLIT_NAMES
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    stream = torch.load(args.tokens).cuda()

    def use(name):
        model.config._experts_implementation = name
        for module in model.modules():
            if hasattr(module, "_experts_implementation"):
                module._experts_implementation = name
            if getattr(module, "config", None) is not None and hasattr(module.config, "_experts_implementation"):
                module.config._experts_implementation = name

    if args.train or args.generate:
        rows = train_main(args, model, stream, use) if args.train else generate_main(args, model, stream, use)
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return
    torch.set_grad_enabled(False)
    shapes = [("prefill", 1, n) for n in args.prefill] + [("prefill", b, 512) for b in args.batch_prefill]
    shapes += [("decode", b, 512) for b in args.decode_batch]
    rows = []
    for kind, batch, length in shapes:
        ids = stream[: batch * (length + 1)].view(batch, length + 1)
        if kind == "prefill":
            def run(ids=ids[:, :length]):
                return model(ids, use_cache=False).logits[:, -1]
        else:
            use("eager")
            cache = model(ids[:, :length], use_cache=True).past_key_values

            def run(ids=ids, cache=cache):
                return model(ids[:, length:], past_key_values=copy.deepcopy(cache), use_cache=True).logits[:, -1]
        outputs = {}
        for name in NAMES:
            use(name)
            try:
                run()
                outputs[name] = run().float()
            except (torch.OutOfMemoryError, torch.AcceleratorError):
                print(f"{name} does not fit at {kind} {batch} x {length}", flush=True)
                torch.cuda.empty_cache()
        names = tuple(outputs)
        samples = {name: [] for name in names}
        order = list(names)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                use(name)
                samples[name].append(timed(run, args.repeats))
        end = telemetry()
        for name in names:
            use(name)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - before
            ratios = {base: [a / b for a, b in zip(samples[name], samples[base])] for base in ("eager", "grouped_mm")}
            rows.append(dict(
                kind=kind, batch=batch, tokens=length if kind == "prefill" else 1, context=length,
                moe_tokens=batch * (length if kind == "prefill" else 1), implementation=name,
                forward_us=statistics.median(samples[name]),
                ratio_to_eager=statistics.median(ratios["eager"]),
                ratio_to_grouped_mm=statistics.median(ratios["grouped_mm"]),
                grouped_q1=statistics.quantiles(ratios["grouped_mm"], n=4)[0],
                grouped_q3=statistics.quantiles(ratios["grouped_mm"], n=4)[2],
                forward_peak_bytes=peak,
                logits_max_abs_diff_to_eager=float((outputs[name] - outputs["eager"]).abs().max()),
                logits_max_abs=float(outputs["eager"].abs().max()),
                next_token_agrees=bool((outputs[name].argmax(-1) == outputs["eager"].argmax(-1)).all()),
                gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
