"""Evaluate output donation during real KV-cached FP16 decoding."""

import argparse
from itertools import permutations
from pathlib import Path
import random
from statistics import median

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.decode_slots import decode_slots
from src.moe_forward import combine, moe_forward, prepare_route


def load_inputs(model_path, corpus, max_tokens):
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().cuda()
    text = "\n\n".join(pq.read_table(corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens).input_ids[0]
    if ids.numel() < max_tokens:
        raise ValueError("WikiText corpus is shorter than the requested prompt windows")
    return model, ids


def prompt_batch(ids, offset, prompt, batch):
    return ids[offset:offset + prompt * batch].reshape(batch, prompt).cuda()


def cache_bytes(cache):
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)


def decode_expert(a, ids, probs, weights, block_m, layout, donate, slots=None):
    if slots is not None:
        return decode_slots(a, ids, probs, weights, block_m, method=slots, donate=donate)
    up, down = weights
    route = prepare_route(ids, down.shape[0], kernel_sort=True, index_layout=layout)
    config = {"BLOCK_M": block_m}
    activated = grouped_gemm_direct(a, up, route.offsets, config=config, token_ids=route.tokens,
                                    swiglu=True)
    projected = grouped_gemm_direct(activated, down, route.offsets, config=config)
    del activated
    return combine(projected, route.inverse, probs.contiguous(), out=a if donate else None)


class DecodeExperts(ExpertPath):
    def __init__(self, model):
        self.choice = None
        super().__init__(model, False)

    def make_forward(self, experts):
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def forward(a, ids, probs):
            if self.choice is None:
                return moe_forward(a, *weights, ids, probs, fused_swiglu=True, route_kernel_sort=True)
            return decode_expert(a, ids, probs, weights, *self.choice)

        return forward


def choices_for_decode():
    return {
        f"{policy}_m{block_m}": (block_m, layout, donate)
        for block_m in (16, 32, 64)
        for policy, layout, donate in (
            ("int32", "int32", False), ("preserve", "mixed", False), ("donate", "mixed", True)
        )
    }


def prefill(model, sequence):
    result = model(sequence, use_cache=True, logits_to_keep=1)
    return result.logits.argmax(dim=-1), result.past_key_values


def decode_loop(model, first, cache, steps, *, events=None, check_logits=False):
    token = first
    generated = torch.empty((first.shape[0], steps), device=first.device, dtype=first.dtype)
    logits = []
    for step in range(steps):
        if events is not None:
            events[step].record()
        result = model(token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        token = result.logits.argmax(dim=-1)
        generated[:, step:step + 1].copy_(token)
        if check_logits:
            logits.append(result.logits.cpu())
        last_logits = result.logits if step == steps - 1 else None
        del result
    if events is not None:
        events[-1].record()
    return generated, torch.cat(logits, dim=1) if check_logits else last_logits, cache


def verify_decode(model, path, sequence, selected, steps):
    expected = None
    for choice in (None, *selected):
        path.choice = None
        first, cache = prefill(model, sequence)
        path.choice = choice
        tokens, logits, cache = decode_loop(model, first, cache, steps, check_logits=True)
        actual = tokens.cpu(), logits
        if expected is None:
            expected = actual
        else:
            torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
            assert_bitwise_equal(actual[1], expected[1])
    return expected


def measure_decode(model, path, sequence, choice, steps, memory, expected):
    path.choice = None
    first, cache = prefill(model, sequence)
    resident_kv = cache_bytes(cache)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
    path.choice = choice
    (tokens, logits, final_cache), stats = measure(
        lambda: decode_loop(model, first, cache, steps, events=events),
        "decode", False, memory,
    )
    torch.testing.assert_close(tokens.cpu(), expected[0], rtol=0, atol=0)
    assert_bitwise_equal(logits.cpu(), expected[1][:, -1:].contiguous())
    step_ms = sorted(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    return {
        **stats, "start_kv_bytes": resident_kv, "end_kv_bytes": cache_bytes(final_cache),
        "step_p50_cuda_ms": median(step_ms),
        "step_p95_cuda_ms": step_ms[(95 * steps + 99) // 100 - 1],
        "tokens_per_s": sequence.shape[0] * steps * 1000 / stats["wall_ms"],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", nargs="+", default=("1:512", "4:512", "8:256"))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--compare-slot-dispatch", action="store_true")
    parser.add_argument("--stage-dispatch", action="store_true")
    parser.add_argument("--offsets", type=int, nargs=3, default=(34816, 38912, 43008))
    args = parser.parse_args()
    profiles = [tuple(map(int, profile.split(":"))) for profile in args.profiles]
    if args.steps < 1 or args.repeats < 1 or any(b < 1 or p < 1 or b * p > 4096 for b, p in profiles):
        parser.error("Use positive steps, repeats, batch and prompt, with at most 4096 prompt tokens per batch")
    span = max(b * p for b, p in profiles)
    ordered_offsets = sorted(args.offsets)
    if ordered_offsets[0] < 0 or any(right - left < span for left, right in zip(ordered_offsets, ordered_offsets[1:])):
        parser.error("Development and validation prompt groups must be disjoint")
    offsets = dict(zip(("development", "validation", "unseen"), args.offsets, strict=True))
    model, ids = load_inputs(args.model, args.corpus, max(offsets.values()) + max(b * p for b, p in profiles))
    if any(p + args.steps > model.config.max_position_embeddings for _, p in profiles):
        parser.error("Prompt and decode steps exceed the checkpoint context")
    path = DecodeExperts(model)
    options = choices_for_decode()
    families = ["int32", "preserve", "donate"]
    slot_methods = ("direct_slots", "expert_scan", "first_slot") if args.compare_slot_dispatch or args.stage_dispatch else ()
    if args.stage_dispatch:
        slot_methods += tuple(f"{up}+{down}" for up, down in permutations(slot_methods, 2))
    if slot_methods:
        if any(batch > 8 for batch, _ in profiles):
            parser.error("Slot dispatch supports at most eight decode tokens")
        families.extend(slot_methods)
        options.update({
            f"{method}_m{block}": (block, "mixed", False, method)
            for method in slot_methods for block in (16, 32, 64)
        })
    rows = []
    rng = random.Random(args.seed)
    for batch, prompt in profiles:
        development = prompt_batch(ids, offsets["development"], prompt, batch)
        expected = verify_decode(model, path, development, options.values(), args.steps)
        order = list(options)
        rng.shuffle(order)
        samples = {name: [] for name in options}
        for _ in range(2):
            rng.shuffle(order)
            for name in order:
                stats = measure_decode(model, path, development, options[name], args.steps, False, expected)
                samples[name].append(stats["wall_ms"])
                rows.append({"model": model.config.model_type, "batch": batch, "prompt": prompt,
                             "steps": args.steps, "split": "development", "offset": offsets["development"],
                             "seed": args.seed, "repeat": len(samples[name])-1, "trial": "timing",
                             "name": name, "policy": name, "bitwise_equal": True, **stats})
        picked = {}
        for family in families:
            picked[family] = min((name for name in options if name.rsplit("_m", 1)[0] == family),
                                 key=lambda name: median(samples[name]))
        picked["donate_matched"] = "donate_" + picked["preserve"].split("_", 1)[1]
        for family in slot_methods:
            picked[f"{family}_matched"] = f"{family}_{picked['preserve'].split('_', 1)[1]}"
        del development
        for split in ("validation", "unseen"):
            offset = offsets[split]
            seq = prompt_batch(ids, offset, prompt, batch)
            expected = verify_decode(model, path, seq, (options[n] for n in set(picked.values())), args.steps)
            order = list(picked)
            for repeat in range(args.repeats + 1):
                rng.shuffle(order)
                memory = repeat == args.repeats
                # If the best donation tile matches the preserve tile, reuse the measurement.
                measurements = {}
                for family in order:
                    name = picked[family]
                    if name not in measurements:
                        measurements[name] = measure_decode(
                            model, path, seq, options[name], args.steps, memory, expected,
                        )
                    rows.append({"model": model.config.model_type, "batch": batch, "prompt": prompt,
                                 "steps": args.steps, "split": split, "offset": offset,
                                 "seed": args.seed, "repeat": repeat, "trial": "memory" if memory else "timing",
                                 "name": name, "policy": family, "bitwise_equal": True, **measurements[name]})
            del seq
        print(f"{model.config.model_type} batch={batch} prompt={prompt}: {picked}", flush=True)
        write_csv(args.output, rows)


if __name__ == "__main__":
    main()
