"""Compare uniform and per-layer MoE policies under a model allocation limit."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
from statistics import median

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.workspace_output import (
    plan_workspace, round_allocation, run_output_workspace, workspace_sizes,
)
from src.moe_forward import combine, moe_forward, prepare_route


WINDOWS = {
    1024: {"development": 0, "validation": 22528, "unseen": 24576},
    2048: {"development": 0, "validation": 3072, "unseen": 6144},
    4096: {"development": 0, "validation": 8192, "unseen": 16384},
}


@dataclass(frozen=True)
class RouteOption:
    chunk_tokens: int
    panel_cols: int
    block_m: int
    extra_bytes: int


def full_route_donor(a, ids, probs, weights, width, block_m, *, scratch=None, pack_workspace=False,
                     scratch_parts=(True, True), indexed_scratch=None, fc1_block_n=None, route_store="sorted",
                     indexed_scratch_lease=None, route=None):
    """Consume the last-use RMSNorm output with optional FP16 scratch and prepared sorted routing."""
    up, down = weights
    scatter = route_store != "sorted"
    single_map = route_store == "single_map"
    if route is None:
        route = prepare_route(ids, down.shape[0], kernel_sort=True, index_layout="mixed",
                              keep_assignments=scatter, _keep_inverse=not scatter, _keep_tokens=not single_map)
    elif scatter:
        raise ValueError("Prepared routing uses the sorted expert path")
    config = {"BLOCK_M": block_m}
    rows, hidden = a.shape
    assignments = rows * ids.shape[1]
    activation = panel = None
    if scratch is not None or pack_workspace:
        intermediate = down.shape[1]
        activation_elements, panel_elements = workspace_sizes(rows, ids.shape[1], intermediate, width)
        activation_in_scratch, panel_in_scratch = scratch_parts
        offset = activation_elements if activation_in_scratch else 0
        needed = offset + (panel_elements if panel_in_scratch else 0)
        if scratch is None:
            scratch = a.new_empty(needed)
        if not (scratch.ndim == 1 and scratch.is_contiguous() and scratch.dtype == a.dtype
                and scratch.device == a.device and scratch.numel() >= needed):
            raise ValueError("Expected sufficient caller-owned FP16 workspace")
        if activation_in_scratch:
            activation = scratch[:assignments * intermediate].view(assignments, intermediate)
        if panel_in_scratch:
            panel = scratch[offset:offset + panel_elements].view(assignments, width)
    up_index = down_index = None
    if indexed_scratch is not None:
        slot, slots, stride = indexed_scratch
        if scratch is None or scratch_parts != (True, True):
            raise ValueError("Indexed scratch needs both expert slabs in the same backing")
        up_index = slot, slots, 0, stride
        down_index = slot, slots, stride, stride
    up_config = config if fc1_block_n is None else {**config, "BLOCK_N": fc1_block_n}
    activation = grouped_gemm_direct(a, up, route.offsets, token_ids=route.assignments if single_map else route.tokens,
                                    token_assignment_top_k=ids.shape[1] if single_map else 1, swiglu=True,
                                    out=activation, config=up_config, _indexed_workspace=up_index,
                                    _indexed_lease=indexed_scratch_lease)
    if panel is None:
        panel = a.new_empty((assignments, width))
    for start in range(0, hidden, width):
        stop = min(start + width, hidden)
        source = panel[:, :stop - start]
        grouped_gemm_direct(activation, down[..., start:stop], route.offsets, out=source, config=config,
                            _indexed_workspace=down_index, output_assignment_rows=route.assignments,
                            _indexed_lease=indexed_scratch_lease)
        combine(source, route.inverse, probs, out=a[:, start:stop], _indexed_workspace=indexed_scratch,
                _indexed_lease=indexed_scratch_lease)
    return a


class PeakBudgetExperts(ExpertPath):
    def __init__(self, model, schedule, block_m, options):
        self.num_layers = 0
        self.schedule = schedule
        self.block_m = block_m
        self.options = options
        self.policy = ("donate",) * len(model.model.layers)
        self.liveness = None
        self.events = None
        self.allocation_audit = None
        super().__init__(model, False)

    def make_forward(self, experts):
        layer = self.num_layers
        self.num_layers += 1
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def run(a, ids, probs):
            choice = self.policy[layer]
            if choice == "donate":
                return run_output_workspace(a, ids, probs, weights, self.schedule, self.block_m,
                                            donate_input=True)
            if choice == "uncapped":
                return moe_forward(a, *weights, ids, probs, fused_swiglu=True, route_kernel_sort=True,
                                   config={"BLOCK_M": self.block_m})
            option = self.options[choice]
            for start in range(0, a.shape[0], option.chunk_tokens):
                end = start + option.chunk_tokens
                full_route_donor(a[start:end], ids[start:end], probs[start:end], weights,
                                 option.panel_cols, option.block_m)
            return a

        def forward(a, ids, probs):
            if self.liveness is not None:
                self.liveness.append(torch.cuda.memory_allocated(a.device))
            if self.events is not None:
                start, end = self.events[layer]
                start.record()
                result = run(a, ids, probs)
                end.record()
                return result
            if self.allocation_audit is not None:
                entry = torch.cuda.memory_allocated(a.device)
                before = torch.cuda.max_memory_allocated(a.device)
                torch.cuda.reset_peak_memory_stats(a.device)
                result = run(a, ids, probs)
                during = torch.cuda.max_memory_allocated(a.device)
                self.allocation_audit.append((layer, entry, before, during))
                torch.cuda.reset_peak_memory_stats(a.device)
                return result
            return run(a, ids, probs)

        return forward


def peak_estimate(tokens, hidden, intermediate, experts, top_k, width):
    # Prepare the route before allocating either FP16 temporary. Budget
    # for two UInt16 maps and conservatively bound routing preparation.
    rows = tokens * top_k
    route = 2 * round_allocation(2 * rows) + round_allocation(4 * experts)
    compute = round_allocation(2 * rows * intermediate) + round_allocation(2 * rows * width) + route
    return max(compute, 64 * rows + round_allocation(4 * experts))


def write_csv(file, rows):
    with file.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    limits = parser.add_mutually_exclusive_group(required=True)
    limits.add_argument("--limit-bytes", type=int)
    limits.add_argument("--limit-from-donor", action="store_true")
    parser.add_argument("--fallback-mib", type=float, required=True)
    parser.add_argument("--fallback-width", type=int, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--block-m-catalog", type=int, nargs="+", choices=(16, 32, 64))
    parser.add_argument("--seed", type=int, default=277)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--tokens", type=int, choices=(1024, 2048, 4096), default=2048)
    parser.add_argument("--unseen-offset", type=int)
    parser.add_argument("--local-rank", action="store_true", help="Also rank choices with per-layer CUDA events")
    parser.add_argument("--audit", action="store_true", help="Separate expert and other peaks outside timed trials")
    parser.add_argument("--fastest-unrestricted", action="store_true",
                        help="Also test the fastest development uniform choice irrespective of its allocation")
    parser.add_argument("--validation-oracle", action="store_true",
                        help="Measure every development-feasible uniform policy on the held-out prompts")
    args = parser.parse_args()
    tokens = args.tokens
    windows = dict(WINDOWS[tokens])
    if args.unseen_offset is not None:
        windows["unseen"] = args.unseen_offset
    offsets = sorted(windows.values())
    if offsets[0] < 0 or any(later - earlier < tokens for earlier, later in zip(offsets, offsets[1:])):
        parser.error("Development and validation prompts must be disjoint")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().cuda()
    model_type = model.config.model_type
    block_name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model_type]
    experts, hidden, intermediate = getattr(model.model.layers[0], block_name).experts.down_proj.shape
    top_k = model.config.num_experts_per_tok
    shape = (tokens, hidden, intermediate, experts, top_k)
    fallback = plan_workspace(*shape, args.fallback_width, int(args.fallback_mib * 2**20),
                              reuse=False, donate_input=True)
    block_sizes = args.block_m_catalog or (args.block_m,)
    chunk_widths = (128, 256, 512, hidden)
    if args.block_m_catalog:
        chunk_widths = tuple(sorted({*chunk_widths, hidden // 2}))
    route_shapes = [(size, chunk_widths) for size in (512, 1024, 2048) if size < tokens]
    route_shapes.append((tokens, (64, *chunk_widths)))
    options = {
        f"tokens{size}_cols{width}" + (f"_m{block_m}" if args.block_m_catalog else ""): RouteOption(
            size, width, block_m, peak_estimate(size, hidden, intermediate, experts, top_k, width),
        )
        for size, widths in route_shapes
        for width in widths
        for block_m in block_sizes
    }
    path = PeakBudgetExperts(model, fallback, args.block_m, options)
    raw = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(raw, return_tensors="pt", truncation=True,
                    max_length=max(windows.values()) + tokens).input_ids
    if ids.shape[-1] < max(windows.values()) + tokens:
        raise ValueError("Corpus cannot provide the requested prompt windows")
    candidates = {policy: (policy,) * path.num_layers for policy in ("donate", "uncapped", *options)}
    estimates = {name: option.extra_bytes for name, option in options.items()}
    estimates["donate"] = fallback.allocated_bytes
    guard = 64 * 1024

    prompt = torch.empty((1, tokens), device="cuda", dtype=ids.dtype)

    def select_prompt(split):
        start = windows[split]
        prompt.copy_(ids[:, start:start + tokens])

    def prefill(logits_to_keep=1):
        return model(prompt, use_cache=True, logits_to_keep=logits_to_keep)

    rng = random.Random(args.seed)
    rows = []

    def run_trials(split, policies, expected, repeats):
        start = len(rows)
        for repeat in range(repeats + 1):
            memory = repeat == repeats
            order = list(policies)
            rng.shuffle(order)
            for policy in order:
                path.policy = candidates[policy]
                output, stats = measure(prefill, policy, False, memory)
                assert_bitwise_equal(output.logits.cpu(), expected)
                del output
                rows.append({
                    "model": model_type, "split": split, "offset": windows[split], "seed": args.seed, "policy": policy,
                    "tokens": tokens,
                    "repeat": repeat, "trial": "memory" if memory else "timing", "limit_bytes": args.limit_bytes,
                    "fits_limit": stats["peak_allocated_bytes"] <= args.limit_bytes,
                    "full_route_layers": sum(option in options and options[option].chunk_tokens == tokens
                                             for option in path.policy),
                    "bitwise_equal": True, **stats, "tokens_per_s": tokens * 1000 / stats["wall_ms"],
                })
        return rows[start:]

    select_prompt("development")
    path.policy = candidates["uncapped"]
    reference = prefill().logits.cpu()
    path.policy = candidates["donate"]
    path.liveness = []
    assert_bitwise_equal(prefill().logits.cpu(), reference)
    liveness, path.liveness = path.liveness, None
    if len(liveness) != path.num_layers:
        raise ValueError("Expected one observation at each expert entry")
    if args.limit_from_donor:
        peaks = []
        for memory in (False, True):
            output, stats = measure(prefill, "donate_cap", False, memory)
            assert_bitwise_equal(output.logits.cpu(), reference)
            del output
            peaks.append(stats["peak_allocated_bytes"])
        args.limit_bytes = max(peaks)

    for configuration in candidates.values():
        path.policy = configuration
        assert_bitwise_equal(prefill().logits.cpu(), reference)
    observed = run_trials("development", candidates, reference, 3)
    for policy in candidates:
        variants = [row for row in observed if row["policy"] == policy]
        print(f"{model_type} {policy}: max allocated {max(row['peak_allocated_bytes'] for row in variants)}",
              flush=True)
    feasible = [policy for policy in candidates
                if all(row["fits_limit"] for row in observed if row["policy"] == policy)]
    if "donate" not in feasible:
        write_csv(args.output, observed)
        raise ValueError("The fallback donation policy did not pass the requested model allocation limit")
    def latency(policy):
        return median(row["wall_ms"] for row in observed
                      if row["policy"] == policy and row["trial"] == "timing")

    best_uniform = min(feasible, key=latency)
    fastest_unrestricted = min(candidates, key=latency)
    ranked = sorted(("donate", *options), key=latency)
    layer_plan = [
        next((option for option in ranked if before + estimates[option] + guard <= args.limit_bytes), "donate")
        for before in liveness
    ]
    candidates["layer_plan"] = tuple(layer_plan)
    layer_times = {}
    if args.local_rank:
        trials = {option: [[] for _ in liveness] for option in ranked}
        path.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in liveness]
        for _ in range(3):
            order = list(ranked)
            rng.shuffle(order)
            for option in order:
                path.policy = candidates[option]
                assert_bitwise_equal(prefill().logits.cpu(), reference)
                for times, (begin, end) in zip(trials[option], path.events, strict=True):
                    times.append(begin.elapsed_time(end))
        path.events = None
        layer_times = {option: [median(times) for times in samples]
                       for option, samples in trials.items()}
        candidates["layer_calibrated"] = tuple(
            min((option for option in ranked if before + estimates[option] + guard <= args.limit_bytes),
                key=lambda option: layer_times[option][layer], default="donate")
            for layer, before in enumerate(liveness)
        )
    # Keep a prespecified simple depth cut as a competitor to per-layer selection.
    fast_prefix = next((i for i, before in enumerate(liveness)
                           if before + estimates[ranked[0]] + guard > args.limit_bytes), path.num_layers)
    # Restrict the depth cut to the fastest choice on the feasible prefix
    # and the best uniform, budget-feasible contender on all remaining layers.
    candidates["depth_cut"] = (
        (ranked[0],) * fast_prefix + (best_uniform,) * (path.num_layers - fast_prefix)
    )
    compared = [best_uniform, "donate", "uncapped", "depth_cut", "layer_plan"]
    if args.local_rank:
        compared.append("layer_calibrated")
    if args.fastest_unrestricted:
        compared.append(fastest_unrestricted)
    if args.validation_oracle:
        compared.extend(feasible)
    policies = tuple(dict.fromkeys(compared))
    audit_rows = []
    for split in ("validation", "unseen"):
        select_prompt(split)
        path.policy = candidates["uncapped"]
        expected = prefill(logits_to_keep=0).logits.cpu()
        expected_last = prefill().logits.cpu()
        for policy in policies:
            path.policy = candidates[policy]
            assert_bitwise_equal(prefill(logits_to_keep=0).logits.cpu(), expected)
        run_trials(split, policies, expected_last, args.repeats)
        if args.audit:
            for policy in policies:
                path.policy = candidates[policy]
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                path.allocation_audit = []
                torch.cuda.reset_peak_memory_stats()
                assert_bitwise_equal(prefill().logits.cpu(), expected_last)
                final_gap = torch.cuda.max_memory_allocated()
                audit_rows.extend({
                    "split": split, "policy": policy, "layer": layer,
                    "expert_entry_bytes": entry, "preceding_nonexpert_peak_bytes": before,
                    "expert_peak_bytes": during, "post_last_expert_peak_bytes": final_gap,
                } for layer, entry, before, during in path.allocation_audit)
                path.allocation_audit = None
        print(f"{model_type}: {split}, best uniform {best_uniform}, layer plan {layer_plan}", flush=True)

    write_csv(args.output, rows)
    write_csv(args.output.with_suffix(".layers.csv"), [
        {"layer": layer, "development_live_bytes": before, "selected_policy": option,
         "estimated_extra_bytes": estimates[option], "estimator_guard_bytes": guard,
         "depth_cut_policy": candidates["depth_cut"][layer], "best_uniform": best_uniform,
         "local_rank_policy": candidates["layer_calibrated"][layer] if args.local_rank else None,
         "fastest_unrestricted": fastest_unrestricted if args.fastest_unrestricted else None}
        for layer, (before, option) in enumerate(zip(liveness, layer_plan, strict=True))
    ])
    if layer_times:
        write_csv(args.output.with_suffix(".calibration.csv"), [
            {"layer": layer, "policy": option, "median_gpu_ms": latency}
            for option, samples in layer_times.items() for layer, latency in enumerate(samples)
        ])
    if audit_rows:
        write_csv(args.output.with_suffix(".audit.csv"), audit_rows)


if __name__ == "__main__":
    main()
