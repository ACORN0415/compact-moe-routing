"""Measure staggered prefill and decode with real incumbent KV caches."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_decode_workspace import cache_bytes, decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import PeakBudgetExperts, RouteOption, peak_estimate, write_csv
from experiments.compact_moe_route.workspace_output import plan_workspace


PROMPT = 2048
BACKGROUND_PROMPT = 512
OFFSETS = {"development": 47104, "validation": 55296, "unseen": 63488}
DISPATCH_VALIDATION_OFFSETS = {"validation": 110592, "unseen": 118784}


class ServingExperts(PeakBudgetExperts):
    def __init__(self, model, fallback, block_m, options, decode_block_m):
        self.decoding = False
        self.decode_donation = False
        self.decode_slots = None
        self.decode_block_m = decode_block_m
        super().__init__(model, fallback, block_m, options)

    def make_forward(self, experts):
        prefill_forward = super().make_forward(experts)
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def forward(a, ids, probs):
            if self.decoding:
                return decode_expert(a, ids, probs, weights, self.decode_block_m, "mixed", self.decode_donation,
                                     self.decode_slots)
            return prefill_forward(a, ids, probs)

        return forward


@dataclass
class Cohort:
    token: torch.Tensor
    cache: object


def prefill(model, prompt, *, cache=None):
    output = model(prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return Cohort(output.logits.argmax(dim=-1), output.past_key_values), output.logits


def advance(model, cohort):
    output = model(cohort.token, past_key_values=cohort.cache, use_cache=True, logits_to_keep=1)
    cohort.token = output.logits.argmax(dim=-1)
    cohort.cache = output.past_key_values
    return output.logits


def start_incumbents(model, path, prompt, warm_steps, *, cache=None):
    if prompt is None:
        return None
    path.decoding = path.decode_donation = False
    path.decode_slots = None
    path.policy = ("uncapped",) * path.num_layers
    state, logits = prefill(model, prompt, cache=cache)
    del logits
    path.decoding = True
    for _ in range(warm_steps):
        advance(model, state)
    return state


def request(model, path, arriving_prompt, incumbents, steps, *, verify=False):
    """One arrival prefill, then one decode per active cohort in each round."""
    arrivals = []
    background_log = []
    arrivals_tokens = []
    background_tokens = []
    path.decoding = False
    started = perf_counter()
    arrival, logits = prefill(model, arriving_prompt)
    arrivals_tokens.append(arrival.token)
    torch.cuda.synchronize()
    ttft = (perf_counter() - started) * 1000
    prefill_peak = torch.cuda.max_memory_allocated()
    if verify:
        arrivals.append(logits.cpu())
    del logits
    path.decoding = True
    bg_delays = []
    fg_delays = []
    bg_previous = started
    fg_previous = perf_counter()
    for _ in range(steps):
        if incumbents is not None:
            logits = advance(model, incumbents)
            background_tokens.append(incumbents.token)
            torch.cuda.synchronize()
            now = perf_counter()
            bg_delays.append((now - bg_previous) * 1000)
            bg_previous = now
            if verify:
                background_log.append(logits.cpu())
            del logits
        logits = advance(model, arrival)
        arrivals_tokens.append(arrival.token)
        torch.cuda.synchronize()
        now = perf_counter()
        fg_delays.append((now - fg_previous) * 1000)
        fg_previous = now
        if verify:
            arrivals.append(logits.cpu())
        del logits

    def p95(samples):
        return sorted(samples)[(95 * len(samples) + 99) // 100 - 1] if samples else None

    stats = {"new_ttft_ms": ttft, "incumbent_next_ms": bg_delays[0] if bg_delays else None,
             "incumbent_p95_ms": p95(bg_delays), "new_p95_ms": p95(fg_delays),
             "prefill_peak_bytes": prefill_peak,
             "end_kv_bytes": cache_bytes(arrival.cache) + (cache_bytes(incumbents.cache) if incumbents else 0)}
    tokens = (torch.cat(arrivals_tokens, dim=1), torch.cat(background_tokens, dim=1) if background_tokens else None)
    exact = (torch.cat(arrivals, dim=1), torch.cat(background_log, dim=1) if background_log else None) if verify else None
    return tokens, exact, stats


def compare_outputs(actual, expected, *, fp16=False):
    for a, b in zip(actual, expected, strict=True):
        if a is None:
            assert b is None
        elif fp16:
            assert_bitwise_equal(a, b)
        else:
            torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fallback-mib", type=float, required=True)
    parser.add_argument("--fallback-width", type=int, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--decode-block-m", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--loads", type=int, nargs="+", default=(0, 2, 4))
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--decode-dispatch", nargs="+", choices=("direct_slots", "expert_scan", "first_slot"),
                        default=())
    args = parser.parse_args()
    if min(args.loads) < 0 or max(args.loads) * BACKGROUND_PROMPT >= 8192 - PROMPT:
        parser.error("Use incumbent counts that fit in disjoint corpus windows")
    if args.steps < 1 or args.repeats < 1:
        parser.error("Steps and repetitions must be positive")
    if args.decode_dispatch and max(args.loads) > 8:
        parser.error("Slot dispatch supports at most eight incumbent tokens")
    offsets = {**OFFSETS, **DISPATCH_VALIDATION_OFFSETS} if args.decode_dispatch else OFFSETS
    model, ids = load_inputs(args.model, args.corpus,
                             max(offsets.values()) + PROMPT + max(args.loads) * BACKGROUND_PROMPT)
    model_type = model.config.model_type
    if PROMPT + args.steps > model.config.max_position_embeddings:
        parser.error("Request outlives the checkpoint context")
    name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model_type]
    experts, hidden, intermediate = getattr(model.model.layers[0], name).experts.down_proj.shape
    top_k = model.config.num_experts_per_tok
    fallback = plan_workspace(PROMPT, hidden, intermediate, experts, top_k, args.fallback_width,
                              int(args.fallback_mib * 2**20), reuse=False, donate_input=True)
    options = {f"tokens{size}_cols{width}_m{block}": RouteOption(
        size, width, block, peak_estimate(size, hidden, intermediate, experts, top_k, width),
    ) for size in (512, 1024, PROMPT)
        for width in sorted({128, 256, 512, hidden // 2, hidden})
        for block in (16, 32, 64)}
    path = ServingExperts(model, fallback, args.block_m, options, args.decode_block_m)
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or hidden // cfg.num_attention_heads
    kv_per_token = 4 * path.num_layers * cfg.num_key_value_heads * head_dim
    uniform = {policy: (policy,) * path.num_layers for policy in ("donate", "uncapped", *options)}
    estimates = {"donate": fallback.allocated_bytes, **{k: option.extra_bytes for k, option in options.items()}}
    guard = 64 * 1024
    warm_steps = 2
    rng = random.Random(args.seed)
    rows = []
    plans = []

    def prompts(split, load):
        offset = offsets[split]
        arriving = prompt_batch(ids, offset, PROMPT, 1)
        bg_prompt = prompt_batch(ids, offset + PROMPT, BACKGROUND_PROMPT, load) if load else None
        return arriving, bg_prompt

    def sample(arriving, bg_prompt, policy, *, donate_decode=False, slots=None, memory=False, verify=False):
        incumbents = start_incumbents(model, path, bg_prompt, warm_steps)
        resident_kv = cache_bytes(incumbents.cache) if incumbents else 0
        path.policy = policy
        path.decode_donation = donate_decode
        path.decode_slots = slots
        output, stats = measure(lambda: request(model, path, arriving, incumbents, args.steps, verify=verify),
                                "arrival_and_decode", False, memory)
        tokens, exact, subsections = output
        tokens = tuple(t.cpu() if t is not None else None for t in tokens)
        load = bg_prompt.shape[0] if bg_prompt is not None else 0
        work = 1 + (load + 1) * args.steps
        assert resident_kv == load * (BACKGROUND_PROMPT + warm_steps) * kv_per_token
        end_tokens = PROMPT + args.steps + load * (BACKGROUND_PROMPT + warm_steps + args.steps)
        assert subsections["end_kv_bytes"] == end_tokens * kv_per_token
        return tokens, exact, {
            **stats, **subsections, "resident_incumbent_kv_bytes": resident_kv,
            "generated_tokens": work, "tokens_per_s": work * 1000 / stats["wall_ms"],
        }

    arriving, bg_prompt = prompts("development", max(args.loads))
    limit = max(sample(arriving, bg_prompt, uniform["donate"], memory=memory)[2]["peak_allocated_bytes"]
                for memory in (False, True))
    del arriving, bg_prompt
    print(f"{model_type} service cap: {limit}", flush=True)

    unloaded_plan = None
    for load in sorted(set(args.loads)):
        arriving, bg_prompt = prompts("development", load)
        incumbents = start_incumbents(model, path, bg_prompt, warm_steps)
        # Warm and compare incumbent caches as live, immutable residents through candidate arrivals.
        path.policy = uniform["uncapped"]
        path.decoding = False
        reference = prefill(model, arriving)[1].cpu()
        for config in uniform.values():
            path.policy = config
            assert_bitwise_equal(prefill(model, arriving)[1].cpu(), reference)
        path.policy = uniform["donate"]
        path.liveness = []
        prefill(model, arriving)
        liveness, path.liveness = path.liveness, None
        assert len(liveness) == path.num_layers
        incumbent_bytes = cache_bytes(incumbents.cache) if incumbents else 0
        calibration = {key: [] for key in uniform}
        for repeat in range(3):
            order = list(uniform)
            rng.shuffle(order)
            for key in order:
                path.policy = uniform[key]
                (state, logits), stats = measure(lambda: prefill(model, arriving), "arrival", False, repeat == 2)
                assert_bitwise_equal(logits.cpu(), reference)
                del state, logits
                calibration[key].append(stats)
                rows.append({"model": model_type, "load": load, "seed": args.seed, "split": "development",
                             "offset": offsets["development"], "repeat": repeat, "trial": "arrival_only",
                             "policy": key, "configuration": key, "limit_bytes": limit, "steps": 0,
                             **stats, "new_ttft_ms": stats["wall_ms"], "incumbent_next_ms": None,
                             "incumbent_p95_ms": None, "new_p95_ms": None,
                             "prefill_peak_bytes": stats["peak_allocated_bytes"], "end_kv_bytes": None,
                             "resident_incumbent_kv_bytes": incumbent_bytes,
                             "generated_tokens": 1, "tokens_per_s": None,
                             "fits_limit": stats["peak_allocated_bytes"] <= limit, "bitwise_equal": True})
        del incumbents, arriving, bg_prompt

        def latency(key):
            return median(row["wall_ms"] for row in calibration[key][:2])

        feasible = [key for key, stats in calibration.items()
                    if max(row["peak_allocated_bytes"] for row in stats) <= limit]
        if "donate" not in feasible:
            write_csv(args.output, rows)
            raise ValueError("Fallback did not fit the measured cap")
        best = min(feasible, key=latency)
        fastest = min(uniform, key=latency)
        ranked = sorted(estimates, key=latency)
        layer_plan = tuple(next((key for key in ranked if before + estimates[key] + guard <= limit), "donate")
                           for before in liveness)
        prefix = next((i for i, before in enumerate(liveness)
                       if before + estimates[ranked[0]] + guard > limit), path.num_layers)
        depth = (ranked[0],) * prefix + (best,) * (path.num_layers - prefix)
        plans.extend({"load": load, "layer": layer, "live_bytes": before, "policy": chosen,
                      "depth_policy": depth[layer], "best_uniform": best, "fastest_uniform": fastest}
                     for layer, (before, chosen) in enumerate(zip(liveness, layer_plan, strict=True)))
        compared = {
            "best_uniform": (uniform[best], best, False, None),
            "fastest_uniform": (uniform[fastest], fastest, False, None),
            "depth_cut": (depth, "depth_cut", False, None),
            "layer_plan": (layer_plan, "layer_plan", False, None),
            "layer_decode_donor": (layer_plan, "layer_plan", True, None),
        }
        for slots in args.decode_dispatch:
            compared[f"uniform_{slots}"] = (uniform[best], best, False, slots)
            compared[f"layer_{slots}"] = (layer_plan, "layer_plan", False, slots)
        if load == 0:
            unloaded_plan = layer_plan
        elif unloaded_plan is not None:
            compared["unloaded_plan"] = (unloaded_plan, "unloaded_plan", False, None)
        for split in ("validation", "unseen"):
            arriving, bg_prompt = prompts(split, load)
            reference_tokens, reference_logits, _ = sample(arriving, bg_prompt, uniform["uncapped"], verify=True)
            for config, _, donate_decode, slots in compared.values():
                tokens, logits, _ = sample(arriving, bg_prompt, config, donate_decode=donate_decode,
                                            slots=slots, verify=True)
                compare_outputs(tokens, reference_tokens)
                compare_outputs(logits, reference_logits, fp16=True)
                del tokens, logits
            for repeat in range(args.repeats + 1):
                order = list(compared)
                rng.shuffle(order)
                memory = repeat == args.repeats
                observed = {}
                for policy in order:
                    config, label, donate_decode, slots = compared[policy]
                    key = (config, donate_decode, slots)
                    if key not in observed:
                        tokens, _, stats = sample(arriving, bg_prompt, config, donate_decode=donate_decode,
                                                  slots=slots, memory=memory)
                        compare_outputs(tokens, reference_tokens)
                        del tokens
                        observed[key] = stats
                    stats = observed[key]
                    rows.append({"model": model_type, "load": load, "seed": args.seed, "split": split,
                                 "offset": offsets[split], "repeat": repeat, "trial": "memory" if memory else "timing",
                                 "policy": policy, "configuration": label, "limit_bytes": limit, "steps": args.steps,
                                 **stats, "fits_limit": stats["peak_allocated_bytes"] <= limit, "bitwise_equal": True})
            del arriving, bg_prompt
        print(f"{model_type} incumbents={load}: fastest feasible {best}, layers {layer_plan}", flush=True)
        write_csv(args.output, rows)
        write_csv(args.output.with_suffix(".layers.csv"), plans)


if __name__ == "__main__":
    main()
