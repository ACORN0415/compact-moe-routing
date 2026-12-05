"""Batch only the expert computations for decode requests with different KV lengths."""

import argparse
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import random
from statistics import median

import torch
import triton
import triton.language as tl
from transformers.masking_utils import create_causal_mask

from experiments.compact_moe_route.bench_decode_workspace import DecodeExperts, cache_bytes, decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import compare_outputs, prefill
from experiments.compact_moe_route.decode_slots import decode_slot_pair, decode_slots


OFFSETS = {"validation": 126976, "unseen": 135168}
MODES = (
    "native_grouped", "native_direct_slots", "separate_grouped", "separate_direct_slots",
    "joint_grouped", "joint_direct_slots", "joint_expert_scan", "joint_first_slot",
)
FUSED_PACK_MODES = ("packed_grouped", "packed_expert_scan")
COHORT_MODES = ("split_first_slot", "shared_first_slot")
VIRTUAL_MODES = ("virtual_direct_slots", "virtual_expert_scan", "virtual_first_slot")
RESIDUAL_MODES = ("epilogue_direct_slots", "postadd_direct_slots", "virtualepilogue_direct_slots",
                  "virtualpostadd_direct_slots")


@triton.jit
def _scaled_residual_add(residual, experts, output, size, SCALE: tl.constexpr, TILE: tl.constexpr,
                         secondary=None, FIRST_ELEMENTS: tl.constexpr = 0):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    if secondary is not None:
        other = index >= FIRST_ELEMENTS
        residual = tl.where(other, secondary, residual)
        local = tl.where(other, index - FIRST_ELEMENTS, index)
    else:
        local = index
    skip = tl.load(residual + local, index < size, 0).to(tl.float32)
    expert = tl.load(experts + index, index < size, 0).to(tl.float32)
    if SCALE != 1.0:
        expert = (expert * SCALE).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + index, skip + expert, index < size)


def scaled_residual_add(residual, experts, scale, secondary=None):
    output = torch.empty_like(residual if secondary is None else experts)
    _scaled_residual_add[(triton.cdiv(output.numel(), 256),)](
        residual, experts, output, output.numel(), scale, 256,
        secondary=secondary, FIRST_ELEMENTS=residual.numel(),
    )
    return output


@triton.jit
def _pack_routed_rows(
    a_x, a_ids, a_probs, b_x, b_ids, b_probs, x, ids, probs,
    A_ROWS: tl.constexpr, HIDDEN: tl.constexpr, TOP_K: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, TILE)
    if row < A_ROWS:
        x_src, ids_src, probs_src = a_x, a_ids, a_probs
        src_row = row
    else:
        x_src, ids_src, probs_src = b_x, b_ids, b_probs
        src_row = row - A_ROWS
    activation = tl.load(x_src + src_row * HIDDEN + cols, cols < HIDDEN, other=0)
    expert = tl.load(ids_src + src_row * TOP_K + cols, cols < TOP_K, other=0)
    probability = tl.load(probs_src + src_row * TOP_K + cols, cols < TOP_K, other=0)
    tl.store(x + row * HIDDEN + cols, activation, cols < HIDDEN)
    tl.store(ids + row * TOP_K + cols, expert, cols < TOP_K)
    tl.store(probs + row * TOP_K + cols, probability, cols < TOP_K)


def pack_routed_rows(a, b):
    # Both inputs are contiguous outputs of the same layer, with the same dtypes.
    if any(not t.is_contiguous() for t in (*a, *b)):
        raise ValueError("Fused packing requires contiguous router outputs and activations")
    first_rows, hidden = a[0].shape
    rows = first_rows + b[0].shape[0]
    top_k = a[1].shape[1]
    out = (a[0].new_empty((rows, hidden)), a[1].new_empty((rows, top_k)), a[2].new_empty((rows, top_k)))
    _pack_routed_rows[(rows,)](*a, *b, *out, first_rows, hidden, top_k,
                             triton.next_power_of_2(max(hidden, top_k)), num_warps=4)
    return out


@triton.jit
def _pack_queue_rows(activations, expert_ids, probabilities, out_x, out_ids, out_probs,
                     ROWS: tl.constexpr, HIDDEN: tl.constexpr, TOP_K: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    activation, ids, probs = activations[0], expert_ids[0], probabilities[0]
    for index in tl.static_range(1, ROWS):
        selected = row == index
        activation = tl.where(selected, activations[index], activation)
        ids = tl.where(selected, expert_ids[index], ids)
        probs = tl.where(selected, probabilities[index], probs)
    columns = tl.arange(0, TILE)
    x = tl.load(activation + columns, columns < HIDDEN, 0)
    selected_ids = tl.load(ids + columns, columns < TOP_K, 0)
    scores = tl.load(probs + columns, columns < TOP_K, 0)
    tl.store(out_x + row * HIDDEN + columns, x, columns < HIDDEN)
    tl.store(out_ids + row * TOP_K + columns, selected_ids, columns < TOP_K)
    tl.store(out_probs + row * TOP_K + columns, scores, columns < TOP_K)


def pack_queue_rows(routed):
    activations, expert_ids, probabilities = zip(*routed, strict=True)
    rows = len(routed)
    hidden, top_k = activations[0].shape[1], expert_ids[0].shape[1]
    out = (activations[0].new_empty((rows, hidden)), expert_ids[0].new_empty((rows, top_k)),
           probabilities[0].new_empty((rows, top_k)))
    _pack_queue_rows[(rows,)](activations, expert_ids, probabilities, *out, rows, hidden, top_k,
                             triton.next_power_of_2(max(hidden, top_k)), num_warps=4)
    return out


@dataclass
class StepInputs:
    hidden: torch.Tensor
    position: torch.Tensor
    mask: torch.Tensor
    rotary: tuple
    cache: object


class LayerwiseDecoder:
    """Reuse the pinned model's modules with an explicit boundary at the routed experts."""

    def __init__(self, model, block_m):
        self.model = model
        self.body = model.model
        self.granite = model.config.model_type == "granitemoe"
        self.block_m = block_m
        name = "block_sparse_moe" if self.granite else "mlp"
        self.layers = []
        for layer in self.body.layers:
            block = getattr(layer, name)
            weights = block.experts.gate_up_proj.transpose(1, 2), block.experts.down_proj.transpose(1, 2)
            self.layers.append((layer, block, weights))

    def inputs(self, cohort):
        embedded = self.body.embed_tokens(cohort.token)
        position = (torch.arange(embedded.shape[1], device=embedded.device) + cohort.cache.get_seq_length()).unsqueeze(0)
        mask = create_causal_mask(self.model.config, embedded, None, cohort.cache, position_ids=position)
        if self.granite:
            embedded = embedded * self.body.embedding_multiplier
        return StepInputs(embedded, position, mask, self.body.rotary_emb(embedded, position), cohort.cache)

    def route(self, layer, block, state):
        hidden = state.hidden
        attention, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(hidden), attention_mask=state.mask,
            position_ids=state.position, past_key_values=state.cache, use_cache=True,
            position_embeddings=state.rotary,
        )
        residual = hidden + (attention * layer.residual_multiplier if self.granite else attention)
        activated = layer.post_attention_layernorm(residual).reshape(-1, residual.shape[-1])
        if self.granite:
            ids, probs, _ = block.router(activated)
        else:
            _, probs, ids = block.gate(activated)
        return residual, (activated, ids, probs)

    def finish_layer(self, layer, state, residual, expert_output):
        result = expert_output.view_as(residual)
        state.hidden = residual + (result * layer.residual_multiplier if self.granite else result)

    def output(self, state, cohort, *, last_only=False):
        normalized = self.body.norm(state.hidden)
        logits = self.model.lm_head(normalized[:, -1:, :] if last_only else normalized)
        if self.granite:
            logits = logits / self.model.config.logits_scaling
        cohort.token = logits.argmax(dim=-1)
        return logits

    def advance_many(self, cohorts, method):
        """Share experts for several independent, one-token attention calls."""
        if not 2 <= len(cohorts) <= 8 or any(cohort.token.shape != (1, 1) for cohort in cohorts):
            raise ValueError("Use two to eight single-token requests")
        states = [self.inputs(cohort) for cohort in cohorts]
        use_fused_pack = method == "fused_first_slot"
        if use_fused_pack:
            method = "first_slot"
        for layer, block, weights in self.layers:
            residuals, routed = zip(*(self.route(layer, block, state) for state in states), strict=True)
            if method == "layerwise":
                results = [decode_slots(*item, weights, self.block_m, method="direct_slots") for item in routed]
            else:
                packed = (pack_queue_rows(routed) if use_fused_pack
                          else tuple(torch.cat(parts, dim=0) for parts in zip(*routed, strict=True)))
                projected = (decode_expert(*packed, weights, self.block_m, "mixed", False)
                             if method == "grouped" else decode_slots(*packed, weights, self.block_m, method=method))
                results = projected.split(1)
                del projected
                del packed
            for state, residual, result in zip(states, residuals, results, strict=True):
                self.finish_layer(layer, state, residual, result)
            del residuals, routed, results, residual, result
        return [self.output(state, cohort, last_only=True) for state, cohort in zip(states, cohorts, strict=True)]

    def pair(self, cohorts, mode, *, verify=False, ready=None, audit=None):
        packing, method = mode.split("_", 1)
        epilogue = packing in ("epilogue", "virtualepilogue")
        postadd = packing in ("postadd", "virtualpostadd")
        if epilogue or postadd:
            packing = "virtual" if packing.startswith("virtual") else "separate"
        if packing.startswith("prefix"):
            prefix_layers = int(packing.removeprefix("prefix"))
            packing = "joint"
        else:
            prefix_layers = len(self.layers)
        slots = None if method == "grouped" else method
        states = [self.inputs(cohort) for cohort in cohorts] if prefix_layers else (None, None)
        for index, (layer, block, weights) in enumerate(self.layers[:prefix_layers]):
            residuals, routed = zip(*(self.route(layer, block, state) for state in states), strict=True)
            if audit is not None:
                a_ids, b_ids = (set(item[1].cpu().flatten().tolist()) for item in routed)
                audit.append((index, len(a_ids), len(b_ids), len(a_ids & b_ids)))
            scale = layer.residual_multiplier if self.granite else 1.0
            if packing != "separate":
                first_rows = routed[0][0].shape[0]
                if packing == "virtual":
                    skips = tuple(residual.flatten(0, 1) for residual in residuals) if epilogue else None
                    joint_output = decode_slot_pair(*routed, weights, self.block_m, method=slots,
                                                    residuals=skips, residual_scale=scale)
                    del skips
                    if postadd:
                        joint_output = scaled_residual_add(residuals[0], joint_output, scale, residuals[1])
                else:
                    if packing == "packed":
                        packed = pack_routed_rows(*routed)
                    else:
                        packed = tuple(torch.cat(pair, dim=0) for pair in zip(*routed, strict=True))
                    if packing in ("split", "shared"):
                        boundary = first_rows if packing == "split" else packed[0].shape[0]
                        joint_output = decode_slots(*packed, weights, self.block_m, method=slots, cohort_rows=boundary)
                    else:
                        joint_output = decode_expert(*packed, weights, self.block_m, "mixed", False, slots)
                    del packed
                outputs = joint_output[:first_rows], joint_output[first_rows:]
                del joint_output
            elif epilogue:
                outputs = tuple(decode_slots(*item, weights, self.block_m, method=slots,
                                             residual=residual.flatten(0, 1), residual_scale=scale)
                                for item, residual in zip(routed, residuals, strict=True))
            else:
                outputs = tuple(decode_expert(*item, weights, self.block_m, "mixed", False, slots)
                                for item in routed)
            for state, residual, result in zip(states, residuals, outputs, strict=True):
                if epilogue or (postadd and packing == "virtual"):
                    state.hidden = result.view_as(residual)
                elif postadd:
                    state.hidden = scaled_residual_add(residual, result, scale)
                else:
                    self.finish_layer(layer, state, residual, result)
            del residuals, routed, outputs, residual, result
        results = []
        suffix = self.layers[prefix_layers:]
        for index, (state, cohort) in enumerate(zip(states, cohorts, strict=True)):
            if state is None:
                state = self.inputs(cohort)
            for layer, block, weights in suffix:
                residual, routed = self.route(layer, block, state)
                expert_output = decode_expert(*routed, weights, self.block_m, "mixed", False, "direct_slots")
                self.finish_layer(layer, state, residual, expert_output)
                del residual, routed, expert_output
            logits = self.output(state, cohort)
            if verify:
                results.append(logits)
            del logits
            if ready is not None:
                ready[index].record()
        return results


def run_rounds(model, path, decoder, cohorts, mode, steps, *, verify=False, events=None, audit=None):
    tokens = [[], []]
    traces = [[], []]
    native = mode.startswith("native")
    path.choice = (decoder.block_m, "mixed", False, "direct_slots" if mode == "native_direct_slots" else None)
    for step in range(steps):
        ready = None
        if events is not None:
            start, *ready = events[step]
            start.record()
        if native:
            logits = []
            for i, cohort in enumerate(cohorts):
                output = model(cohort.token, past_key_values=cohort.cache, use_cache=True, logits_to_keep=1)
                cohort.token = output.logits.argmax(dim=-1)
                cohort.cache = output.past_key_values
                if verify:
                    logits.append(output.logits)
                del output
                if ready is not None:
                    ready[i].record()
        else:
            logits = decoder.pair(cohorts, mode, verify=verify, ready=ready,
                                  audit=audit if step == 0 else None)
        for i, cohort in enumerate(cohorts):
            tokens[i].append(cohort.token)
            if verify:
                traces[i].append(logits[i].cpu())
        del logits
    return tuple(torch.cat(items, dim=1) for items in tokens), (
        tuple(torch.cat(items, dim=1) for items in traces) if verify else None
    )


def choose_prefix(path, cuts, method, model_type, multiplier, workload, eval_offsets):
    """Freeze one cut from development timings and an incumbent-ready budget."""
    candidates = {cut: {} for cut in cuts}
    native = {}
    dev_offsets = set()
    prompt_span = workload["arrival_context"] + workload["background_context"] * workload["incumbents"]
    prefix_modes = {f"prefix{cut}_{method}": cut for cut in cuts}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["trial"] != "timing" or row["model"] != model_type:
                continue
            mode = row["mode"]
            if mode != "native_direct_slots" and mode not in prefix_modes:
                continue
            if any(int(row[key]) != value for key, value in workload.items()):
                raise ValueError("Calibration and evaluation need the same decode workload")
            offset = int(row["offset"])
            dev_offsets.add(offset)
            trial = offset, int(row["seed"]), int(row["repeat"])
            ready, wall = float(row["incumbent_ready_p95_ms"]), float(row["wall_ms"])
            results = native if mode == "native_direct_slots" else candidates[prefix_modes[mode]]
            if trial in results or not all(isfinite(x) and x > 0 for x in (ready, wall)):
                raise ValueError("Calibration contains a duplicate trial or invalid timing")
            results[trial] = ready, wall
    if not native or any(rows.keys() != native.keys() for rows in candidates.values()):
        raise ValueError("Calibration needs matched native direct and prefix trials")
    if any(abs(dev - test) < prompt_span for dev in dev_offsets for test in eval_offsets):
        raise ValueError("Evaluation prompts overlap the calibration token windows")
    budget = multiplier * median(r[0] for r in native.values())
    ready = {cut: median(r[0] for r in rows.values()) for cut, rows in candidates.items()}
    wall = {cut: median(r[1] for r in rows.values()) for cut, rows in candidates.items()}
    eligible = [cut for cut in cuts if ready[cut] <= budget]
    chosen = min(eligible, key=lambda cut: (wall[cut], cut), default=0)
    guarded = [cut for cut, rows in candidates.items() if max(r[0] for r in rows.values()) <= budget]
    guarded_cut = min(guarded, key=lambda cut: (wall[cut], cut), default=0)
    tail = max(cuts)
    linear = max((cut for cut in cuts if ready[0] + (ready[tail] - ready[0]) * cut / tail <= budget),
                 default=0)
    return chosen, linear, budget, bool(eligible), guarded_cut, bool(guarded)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-m", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--seed", type=int, default=557)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--incumbents", type=int, default=4)
    parser.add_argument("--fused-packing", action="store_true")
    parser.add_argument("--cohort-coalescing", action="store_true")
    parser.add_argument("--virtual-cohorts", action="store_true")
    parser.add_argument("--fused-residual", action="store_true")
    parser.add_argument("--prefix-cuts", type=int, nargs="+")
    parser.add_argument("--prefix-method", choices=("direct_slots", "expert_scan"), default="direct_slots")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--ready-multiplier", type=float, default=1.25)
    parser.add_argument("--guard-trial-p95", action="store_true")
    parser.add_argument("--offsets", type=int, nargs=2, default=tuple(OFFSETS.values()))
    args = parser.parse_args()
    if min(args.offsets) < 0 or len(set(args.offsets)) != 2:
        parser.error("Use two distinct nonnegative evaluation offsets")
    offsets = dict(zip(OFFSETS, args.offsets, strict=True))
    modes = MODES
    if args.fused_packing:
        modes += FUSED_PACK_MODES
    if args.cohort_coalescing:
        modes += COHORT_MODES
    if args.virtual_cohorts or args.fused_residual:
        modes += VIRTUAL_MODES
    if args.fused_residual:
        modes += RESIDUAL_MODES
    if args.calibration and (not args.prefix_cuts or not isfinite(args.ready_multiplier) or args.ready_multiplier < 1):
        parser.error("Calibration requires prefix cuts and a ready multiplier of at least one")
    if args.guard_trial_p95 and not args.calibration:
        parser.error("The development guard requires --calibration")
    if not (1 <= args.incumbents < 8 and args.steps > 0 and args.repeats > 0):
        parser.error("Use positive steps/repeats and 1–7 incumbent requests")
    arrival_context, background_context = 2048, 512
    if abs(args.offsets[0] - args.offsets[1]) < arrival_context + background_context * args.incumbents:
        parser.error("Evaluation prompt windows must not overlap")
    model, ids = load_inputs(args.model, args.corpus,
                             max(offsets.values()) + arrival_context + background_context * args.incumbents)
    if arrival_context + args.steps > model.config.max_position_embeddings:
        parser.error("Requested decode exceeds the checkpoint context")
    path = DecodeExperts(model)
    decoder = LayerwiseDecoder(model, args.block_m)
    selection = {}
    if args.prefix_cuts:
        cuts = sorted(set(args.prefix_cuts))
        if not all(0 <= cut <= len(decoder.layers) for cut in cuts):
            parser.error("A prefix cut must be between zero and the layer count")
        if args.calibration:
            if not (cuts[0] == 0 and cuts[-1] == len(decoder.layers)):
                parser.error("Calibration requires zero and full-depth cuts")
            workload = {"block_m": args.block_m, "incumbents": args.incumbents, "steps": args.steps,
                        "arrival_context": arrival_context, "background_context": background_context}
            chosen, linear, budget, feasible, guarded, guard_feasible = choose_prefix(
                args.calibration, cuts, args.prefix_method, model.config.model_type,
                args.ready_multiplier, workload, offsets.values(),
            )
            selection = {"calibrated_cut": chosen, "linear_cut": linear, "calibrated_ready_budget_ms": budget}
            cuts = {0, len(decoder.layers) // 2, len(decoder.layers), chosen, linear}
            if args.guard_trial_p95:
                cuts.add(guarded)
                selection["guarded_cut"] = guarded
                selection["guarded_calibration_feasible"] = guard_feasible
            if not feasible:
                print("No candidate meets development budget; using cut zero", flush=True)
            print(f"{model.config.model_type} development budget {budget:.4f} ms, selected {chosen}, linear {linear}",
                  flush=True)
            if args.guard_trial_p95:
                print(f"Guarded cut {guarded}, development feasible: {guard_feasible}", flush=True)
            cuts = sorted(cuts)
        modes += tuple(f"prefix{cut}_{args.prefix_method}" for cut in cuts)
    rows = []
    route_rows = []
    rng = random.Random(args.seed)

    def sample(prompts, mode, *, verify=False, memory=False, audit=None):
        path.choice = None
        cohorts = tuple(prefill(model, prompt)[0] for prompt in prompts)
        kv_at_start = sum(cache_bytes(cohort.cache) for cohort in cohorts)
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.steps)]
        (tokens, logits), stats = measure(
            lambda: run_rounds(model, path, decoder, cohorts, mode, args.steps,
                               verify=verify, events=None if verify else events, audit=audit),
            mode, False, memory,
        )
        for cohort, prompt in zip(cohorts, prompts, strict=True):
            assert all(layer.keys.shape[-2] == prompt.shape[-1] + args.steps for layer in cohort.cache.layers)
        if not verify:
            for index, cohort in enumerate(("incumbent", "arrival")):
                event_index = 1 + index
                offsets = [step[0].elapsed_time(step[event_index]) for step in events]
                gaps = [previous[event_index].elapsed_time(current[event_index])
                        for previous, current in zip(events, events[1:])]
                stats[f"{cohort}_first_ready_ms"] = offsets[0]
                for metric, samples in (("ready", offsets), ("gap", gaps)):
                    if not samples:
                        stats[f"{cohort}_{metric}_p50_ms"] = None
                        stats[f"{cohort}_{metric}_p95_ms"] = None
                        continue
                    stats[f"{cohort}_{metric}_p50_ms"] = median(samples)
                    stats[f"{cohort}_{metric}_p95_ms"] = sorted(samples)[(95 * len(samples) + 99) // 100 - 1]
        return tuple(x.cpu() for x in tokens), logits, {
            **stats, "start_kv_bytes": kv_at_start, "end_kv_bytes": sum(cache_bytes(c.cache) for c in cohorts),
            "tokens_per_s": (args.incumbents + 1) * args.steps * 1000 / stats["wall_ms"],
        }

    for split, offset in offsets.items():
        prompts = (prompt_batch(ids, offset + arrival_context, background_context, args.incumbents),
                   prompt_batch(ids, offset, arrival_context, 1))
        reference_tokens, reference_logits, _ = sample(prompts, "native_grouped", verify=True)
        for mode in modes:
            audit = [] if mode == "joint_grouped" else None
            tokens, logits, _ = sample(prompts, mode, verify=True, audit=audit)
            compare_outputs(tokens, reference_tokens)
            compare_outputs(logits, reference_logits, fp16=True)
            if audit:
                route_rows.extend({"model": model.config.model_type, "split": split, "layer": layer,
                                   "incumbent_experts": first, "arrival_experts": second, "shared_experts": intersection}
                                  for layer, first, second, intersection in audit)
        for repeat in range(args.repeats + 1):
            order = list(modes)
            rng.shuffle(order)
            memory = repeat == args.repeats
            for mode in order:
                tokens, _, stats = sample(prompts, mode, memory=memory)
                compare_outputs(tokens, reference_tokens)
                rows.append({"model": model.config.model_type, "split": split, "offset": offset,
                             "incumbents": args.incumbents, "background_context": background_context,
                             "arrival_context": arrival_context, "steps": args.steps, "seed": args.seed,
                             "trial": "memory" if memory else "timing", "repeat": repeat,
                             "mode": mode, "block_m": args.block_m, "bitwise_equal": True, **selection, **stats})
        del prompts
        print(f"{model.config.model_type} {split}: mixed context decode exact", flush=True)
        write_csv(args.output, rows)
        write_csv(args.output.with_suffix(".routes.csv"), route_rows)


if __name__ == "__main__":
    main()
