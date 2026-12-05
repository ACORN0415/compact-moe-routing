"""Replay frozen serving plans with serialized or overlapping first-token work."""

import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
import random
import re

import torch
from transformers.cache_utils import Cache, DynamicLayer

from experiments.compact_moe_route.bench_decode_workspace import cache_bytes, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import RouteOption, peak_estimate, write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_workspace import (
    BACKGROUND_PROMPT, PROMPT, ServingExperts, advance, compare_outputs, prefill, start_incumbents,
)
from experiments.compact_moe_route.workspace_output import plan_workspace


OFFSETS = {"validation": 86016, "unseen": 94208}
CALIBRATION_OFFSET = 102400
INCUMBENTS = 4


class CapacityKVLayer(DynamicLayer):
    """Keep exact live KV lengths while appending into fixed backing tensors."""

    is_croppable = False

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity

    def lazy_initialization(self, key_states, value_states):
        keys = key_states.new_empty((*key_states.shape[:-2], self.capacity, key_states.shape[-1]))
        values = value_states.new_empty((*value_states.shape[:-2], self.capacity, value_states.shape[-1]))
        self.bind_storage(keys, values)

    def bind_storage(self, keys, values):
        if keys.shape[-2] != self.capacity or values.shape[-2] != self.capacity:
            raise ValueError("KV storage does not match the configured capacity")
        self.dtype, self.device = keys.dtype, keys.device
        self.key_storage, self.value_storage = keys, values
        self.keys = keys[..., :0, :]
        self.values = values[..., :0, :]
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        start = self.get_seq_length()
        end = start + key_states.shape[-2]
        if end > self.capacity:
            raise ValueError("KV append exceeds the workload's fixed capacity")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.key_storage[..., start:end, :].copy_(key_states)
        self.value_storage[..., start:end, :].copy_(value_states)
        self.keys = self.key_storage[..., :end, :]
        self.values = self.value_storage[..., :end, :]
        return self.keys, self.values

    def reset(self):
        if self.is_initialized:
            self.keys = self.key_storage[..., :0, :]
            self.values = self.value_storage[..., :0, :]


def cache_capacity_bytes(cache):
    if isinstance(cache.layers[0], CapacityKVLayer):
        return sum(layer.key_storage.nbytes + layer.value_storage.nbytes for layer in cache.layers)
    return cache_bytes(cache)


def pending_free_metrics():
    device = torch.cuda.current_device()
    segments = torch.cuda.memory_snapshot(include_traces=False)
    blocks = [block for segment in segments if segment["device"] == device
              for block in segment["blocks"] if block["state"] == "active_awaiting_free"]
    return {"ingress_pending_blocks": len(blocks), "ingress_pending_bytes": sum(b["size"] for b in blocks)}


def kv_retirement_metrics(trace, original_sizes):
    """Track the first retirement of each KV allocation present at ingress."""
    outstanding = {}
    retired = set()
    delayed = set()
    maximum = 0
    pending_bytes = 0
    for index, record in enumerate(trace):
        address = record.get("addr")
        if address not in original_sizes:
            continue
        action = record["action"]
        if action == "free_requested" and address not in retired:
            retired.add(address)
            next_event = trace[index + 1] if index + 1 < len(trace) else {}
            if next_event.get("addr") == address and next_event.get("action") == "free_completed":
                continue
            size = original_sizes[address]
            outstanding[address] = size
            pending_bytes += size
            delayed.add(address)
            maximum = max(maximum, pending_bytes)
        elif action == "free_completed" and address in outstanding:
            pending_bytes -= outstanding.pop(address)
    return {
        "initial_kv_allocations": len(original_sizes),
        "retired_initial_kv_allocations": len(retired),
        "nonadjacent_initial_kv_frees": len(delayed),
        "retired_initial_kv_bytes": sum(original_sizes[address] for address in retired),
        "peak_nonadjacent_kv_bytes": maximum,
        "end_nonadjacent_kv_bytes": pending_bytes,
    }


def record_cohort(cohort, stream):
    cohort.token.record_stream(stream)
    for layer in cohort.cache.layers:
        layer.keys.record_stream(stream)
        layer.values.record_stream(stream)


def first_round(model, path, prompt, incumbents, streams, execution, trace, arrival_first, stream_local,
                arrival_cache, snapshot_pending):
    """Submit the same operations and time their corresponding device completions."""
    main = torch.cuda.current_stream()
    epoch, arrival_ready, incumbent_ready = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    epoch.record(main)
    if execution == "prefill_first":
        path.decoding = False
        arrival, arrival_logits = prefill(model, prompt, cache=arrival_cache)
        arrival_ready.record(main)
        path.decoding = True
        incumbent_logits = advance(model, incumbents)
        incumbent_ready.record(main)
    else:
        decode_stream, prefill_stream = streams

        def submit_incumbent():
            with torch.cuda.stream(decode_stream), (
                torch.cuda.nvtx.range("serving_incumbent_launch") if trace else nullcontext()
            ):
                decode_stream.wait_event(epoch)
                if execution == "streams_serial" and arrival_first:
                    decode_stream.wait_event(arrival_ready)
                if not stream_local:
                    record_cohort(incumbents, decode_stream)
                path.decoding = True
                logits = advance(model, incumbents)
                incumbent_ready.record(decode_stream)
                return logits

        def submit_arrival():
            with torch.cuda.stream(prefill_stream), (
                torch.cuda.nvtx.range("serving_arrival_launch") if trace else nullcontext()
            ):
                prefill_stream.wait_event(epoch)
                if execution == "streams_serial" and not arrival_first:
                    prefill_stream.wait_event(incumbent_ready)
                prompt.record_stream(prefill_stream)
                path.decoding = False
                state, logits = prefill(model, prompt, cache=arrival_cache)
                arrival_ready.record(prefill_stream)
                return state, logits

        if arrival_first:
            arrival, arrival_logits = submit_arrival()
            incumbent_logits = submit_incumbent()
        else:
            incumbent_logits = submit_incumbent()
            arrival, arrival_logits = submit_arrival()
        main.wait_event(incumbent_ready)
        main.wait_event(arrival_ready)
        if not stream_local:
            for cohort in (incumbents, arrival):
                record_cohort(cohort, main)
            incumbent_logits.record_stream(main)
            arrival_logits.record_stream(main)
    main.synchronize()
    ingress = torch.cuda.memory_stats()
    return arrival, arrival_logits, incumbent_logits, {
        "arrival_first_cuda_ms": epoch.elapsed_time(arrival_ready),
        "incumbent_first_cuda_ms": epoch.elapsed_time(incumbent_ready),
        "ingress_peak_allocated_bytes": ingress["allocated_bytes.all.peak"],
        "ingress_peak_active_bytes": ingress["active_bytes.all.peak"],
        **(pending_free_metrics() if snapshot_pending else {}),
    }


def request(model, path, prompt, incumbents, streams, execution, steps, *, verify=False, trace=False,
            arrival_first=False, stream_local=False, arrival_cache=None, snapshot_pending=False):
    start_incumbent_length = incumbents.cache.get_seq_length() if verify else None
    arrival, incoming, background, metrics = first_round(
        model, path, prompt, incumbents, streams, execution, trace, arrival_first, stream_local,
        arrival_cache, snapshot_pending,
    )
    incoming_trace = [incoming.cpu()] if verify else []
    background_trace = [background.cpu()] if verify else []
    del incoming, background
    incoming_tokens = [arrival.token]
    background_tokens = [incumbents.token]
    path.decoding = True
    decode_stream, prefill_stream = streams
    for step in range(steps):
        if step > 0:
            with torch.cuda.stream(decode_stream) if stream_local else nullcontext():
                logits = advance(model, incumbents)
            background_tokens.append(incumbents.token)
            torch.cuda.synchronize()
            if verify:
                background_trace.append(logits.cpu())
            del logits
        with torch.cuda.stream(prefill_stream) if stream_local else nullcontext():
            logits = advance(model, arrival)
        incoming_tokens.append(arrival.token)
        torch.cuda.synchronize()
        if verify:
            incoming_trace.append(logits.cpu())
        del logits
    if stream_local:
        with torch.cuda.stream(prefill_stream):
            foreground = torch.cat(incoming_tokens, dim=1)
        with torch.cuda.stream(decode_stream):
            background = torch.cat(background_tokens, dim=1)
        main = torch.cuda.current_stream()
        main.wait_stream(prefill_stream)
        main.wait_stream(decode_stream)
        tokens = foreground, background
    else:
        tokens = torch.cat(incoming_tokens, dim=1), torch.cat(background_tokens, dim=1)
    trace = None
    if verify:
        trace = torch.cat(incoming_trace, dim=1), torch.cat(background_trace, dim=1)
        for cache, expected in ((arrival.cache, prompt.shape[-1] + steps),
                                (incumbents.cache, start_incumbent_length + steps)):
            assert all(layer.get_seq_length() == expected for layer in cache.layers)
    metrics["end_kv_bytes"] = cache_bytes(arrival.cache) + cache_bytes(incumbents.cache)
    metrics["end_kv_capacity_bytes"] = cache_capacity_bytes(arrival.cache) + cache_capacity_bytes(incumbents.cache)
    return tokens, trace, metrics


def read_plans(path):
    with path.open(newline="") as file:
        layers = [r for r in csv.DictReader(file) if int(r["load"]) == INCUMBENTS]
    layers.sort(key=lambda row: int(row["layer"]))
    assert [int(row["layer"]) for row in layers] == list(range(len(layers))) and layers
    return {
        "best_uniform": (layers[0]["best_uniform"],) * len(layers),
        "fastest_uniform": (layers[0]["fastest_uniform"],) * len(layers),
        "depth_cut": tuple(row["depth_policy"] for row in layers),
        "layer_plan": tuple(row["policy"] for row in layers),
        "fallback": ("donate",) * len(layers),
    }


def frozen_serving_path(model, manifest, fallback_mib, width, block_m):
    name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model.config.model_type]
    experts, hidden, intermediate = getattr(model.model.layers[0], name).experts.down_proj.shape
    top_k = model.config.num_experts_per_tok
    fallback = plan_workspace(PROMPT, hidden, intermediate, experts, top_k, width,
                              int(fallback_mib * 2**20), reuse=False, donate_input=True)
    plans = read_plans(manifest)
    options = {}
    for choice in sorted({key for plan in plans.values() for key in plan} - {"uncapped", "donate"}):
        size, width, block_m = map(int, re.fullmatch(r"tokens(\d+)_cols(\d+)_m(\d+)", choice).groups())
        options[choice] = RouteOption(size, width, block_m,
                                      peak_estimate(size, hidden, intermediate, experts, top_k, width))
    path = ServingExperts(model, fallback, block_m, options, 16)
    if any(len(plan) != path.num_layers for plan in plans.values()):
        raise ValueError("Layer manifest does not match the checkpoint")
    return path, plans


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fallback-mib", type=float, required=True)
    parser.add_argument("--fallback-width", type=int, required=True)
    limits = parser.add_mutually_exclusive_group(required=True)
    limits.add_argument("--limit-bytes", type=int)
    limits.add_argument("--limit-from-overlap", action="store_true")
    parser.add_argument("--active-limit-bytes", type=int)
    parser.add_argument("--offsets", type=int, nargs=2, default=tuple(OFFSETS.values()))
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--seed", type=int, default=461)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--arrival-first-submit", action="store_true")
    parser.add_argument("--compare-cache-ownership", action="store_true")
    parser.add_argument("--kv-storage", choices=("dynamic", "append"), default="dynamic")
    parser.add_argument("--snapshot-pending", action="store_true")
    parser.add_argument("--trace-kv-retirement", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("Steps and repetitions must be positive")
    allocator_diagnostic = args.snapshot_pending or args.trace_kv_retirement
    if allocator_diagnostic and args.nsight:
        parser.error("Use separate runs for allocator diagnostics and Nsight")
    if len(set(args.offsets)) != 2 or min(args.offsets) < 0:
        parser.error("Use two distinct nonnegative evaluation offsets")
    if args.active_limit_bytes is not None and (args.limit_from_overlap or args.active_limit_bytes <= 0):
        parser.error("A positive fixed active limit requires --limit-bytes")
    offsets = dict(zip(OFFSETS, args.offsets, strict=True))
    final_offset = max(*offsets.values(), CALIBRATION_OFFSET) if args.limit_from_overlap else max(offsets.values())
    model, ids = load_inputs(args.model, args.corpus, final_offset + PROMPT + INCUMBENTS * BACKGROUND_PROMPT)
    model_type = model.config.model_type
    path, plans = frozen_serving_path(model, args.manifest, args.fallback_mib, args.fallback_width, args.block_m)
    if PROMPT + args.steps > model.config.max_position_embeddings:
        parser.error("Requested decode exceeds the checkpoint context")

    def make_cache(capacity, storage):
        if storage == "append":
            return Cache(layers=[CapacityKVLayer(capacity) for _ in range(path.num_layers)])
        return None

    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    rng = random.Random(args.seed)
    work = 1 + (1 + INCUMBENTS) * args.steps
    records = []
    def device_prompts(offset):
        return (prompt_batch(ids, offset, PROMPT, 1),
                prompt_batch(ids, offset + PROMPT, BACKGROUND_PROMPT, INCUMBENTS))

    def run(prompts, policy, execution, label, *, memory=False, verify=False, storage=None):
        prompt, incumbent_prompt = prompts
        stream_local = execution.endswith("_local")
        execution = execution.removesuffix("_local")
        storage = args.kv_storage if storage is None else storage
        incumbent_cache = make_cache(BACKGROUND_PROMPT + 2 + args.steps, storage)
        if stream_local:
            decode_stream = streams[0]
            decode_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(decode_stream):
                incumbent_prompt.record_stream(decode_stream)
                incumbents = start_incumbents(model, path, incumbent_prompt, 2, cache=incumbent_cache)
        else:
            incumbents = start_incumbents(model, path, incumbent_prompt, 2, cache=incumbent_cache)
        prior_cache = cache_bytes(incumbents.cache)
        prior_capacity = cache_capacity_bytes(incumbents.cache)
        path.policy = ("uncapped",) * path.num_layers if policy == "reference" else plans[policy]
        torch.cuda.synchronize()
        if memory:
            torch.cuda.empty_cache()
        baseline = torch.cuda.memory_stats()
        record_retirement = args.trace_kv_retirement and not verify
        retirement = {}
        if record_retirement:
            original_sizes = {t.data_ptr(): t.nbytes for layer in incumbents.cache.layers
                              for t in (layer.keys, layer.values)}
            torch.cuda.memory._record_memory_history(context=None, max_entries=250000, clear_history=True)

        try:
            output, stats = measure(
                lambda: request(model, path, prompt, incumbents, streams, execution, args.steps,
                                verify=verify, trace=args.nsight and not verify, arrival_first=args.arrival_first_submit,
                                stream_local=stream_local, arrival_cache=make_cache(PROMPT + args.steps, storage),
                                snapshot_pending=args.snapshot_pending and not verify),
                label, args.nsight and not verify, False,
            )
            if record_retirement:
                device = torch.cuda.current_device()
                trace = torch.cuda.memory._snapshot(device=device)["device_traces"][device]
                if len(trace) >= 250000:
                    raise ValueError("Allocator history exceeded capacity")
                retirement = kv_retirement_metrics(trace, original_sizes)
        finally:
            if record_retirement:
                torch.cuda.memory._record_memory_history(enabled=None)
        tokens, trace, timing = output
        end = torch.cuda.memory_stats()
        return tuple(t.cpu() for t in tokens), trace, {
            **stats, **timing, **retirement, "incumbent_kv_bytes": prior_cache,
            "incumbent_kv_capacity_bytes": prior_capacity,
            "resident_active_bytes": baseline["active_bytes.all.current"],
            "resident_reserved_bytes": baseline["reserved_bytes.all.current"],
            "peak_active_bytes": end["active_bytes.all.peak"],
            "end_active_bytes": end["active_bytes.all.current"],
        }

    references = {}
    dynamic_reference = {}
    executions = ("prefill_first", "streams_serial", "streams_overlap")
    if args.compare_cache_ownership:
        executions += ("streams_serial_local", "streams_overlap_local")
    keys = [(policy, execution) for policy in plans for execution in executions]

    active_limit = args.active_limit_bytes
    if args.limit_from_overlap:
        prompts = device_prompts(CALIBRATION_OFFSET)
        run(prompts, "fallback", "streams_overlap", "")
        if args.compare_cache_ownership:
            run(prompts, "fallback", "streams_overlap_local", "")
        calibration = [run(prompts, "fallback", "streams_overlap", "", memory=memory)[2]
                       for memory in (False, False, True, True)]
        args.limit_bytes = max(stats["peak_allocated_bytes"] for stats in calibration)
        active_limit = max(stats["peak_active_bytes"] for stats in calibration)
        for i, stats in enumerate(calibration):
            records.append({"model": model_type, "split": "development", "offset": CALIBRATION_OFFSET,
                            "seed": args.seed, "repeat": i, "policy": "fallback", "execution": "streams_overlap",
                            "kv_storage": args.kv_storage,
                            "submission": "arrival_first" if args.arrival_first_submit else "incumbent_first",
                            "trace_label": None, "trial": "calibration", "steps": args.steps,
                            "limit_bytes": args.limit_bytes, "active_limit_bytes": active_limit,
                            "bitwise_equal": None, "dynamic_reference_tokens_equal": None,
                            "dynamic_reference_bitwise": None, "dynamic_reference_max_abs": None,
                            **stats, "fits_limit": True, "fits_active_limit": True,
                            "tokens_per_s": work * 1000 / stats["wall_ms"]})
        del prompts

    for split, offset in offsets.items():
        prompts = device_prompts(offset)
        reference_tokens, reference_trace, _ = run(prompts, "reference", "prefill_first", "", verify=True)
        references[split] = reference_tokens
        if args.kv_storage == "append":
            dynamic_tokens, dynamic_logits, _ = run(prompts, "reference", "prefill_first", "", verify=True,
                                                    storage="dynamic")
            pairs = tuple(zip(reference_trace, dynamic_logits, strict=True))
            dynamic_reference[split] = {
                "dynamic_reference_tokens_equal": all(
                    torch.equal(a, b) for a, b in zip(reference_tokens, dynamic_tokens, strict=True)),
                "dynamic_reference_bitwise": all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                                                 for a, b in pairs),
                "dynamic_reference_max_abs": max((a.float() - b.float()).abs().max().item() for a, b in pairs),
            }
        for policy, execution in keys:
            tokens, trace, _ = run(prompts, policy, execution, "", verify=True)
            compare_outputs(tokens, reference_tokens)
            compare_outputs(trace, reference_trace, fp16=True)
        del prompts

    with capture_range(args.nsight):
        for split, offset in offsets.items():
            prompts = device_prompts(offset)
            for repeat in range(args.repeats + (0 if args.nsight else 1)):
                memory = repeat == args.repeats
                rng.shuffle(keys)
                seen = {}
                for policy, execution in keys:
                    key = (plans[policy], execution)
                    if key not in seen:
                        label = f"serving-overlap/{model_type}/{split}/{args.seed}/{repeat}/{policy}/{execution}"
                        tokens, _, stats = run(prompts, policy, execution, label, memory=memory)
                        compare_outputs(tokens, references[split])
                        seen[key] = stats, label
                    stats, label = seen[key]
                    records.append({"model": model_type, "split": split, "offset": offset,
                                    "seed": args.seed, "repeat": repeat, "policy": policy, "execution": execution,
                                    "kv_storage": args.kv_storage, "submission": "arrival_first" if execution == "prefill_first"
                                    or args.arrival_first_submit else "incumbent_first",
                                    "trace_label": label, "trial": "nsight" if args.nsight else
                                    ("diagnostic" if allocator_diagnostic else ("memory" if memory else "timing")),
                                    "steps": args.steps,
                                    "limit_bytes": args.limit_bytes, "active_limit_bytes": active_limit,
                                    "bitwise_equal": True,
                                    **dynamic_reference.get(split, {
                                        "dynamic_reference_tokens_equal": True, "dynamic_reference_bitwise": True,
                                        "dynamic_reference_max_abs": 0.0,
                                    }), **stats,
                                    "fits_limit": stats["peak_allocated_bytes"] <= args.limit_bytes,
                                    "fits_active_limit": (stats["peak_active_bytes"] <= active_limit
                                                          if active_limit is not None else None),
                                    "tokens_per_s": work * 1000 / stats["wall_ms"]})
            print(f"{model_type} {split}: verified frozen plans with 4 incumbent requests", flush=True)
            del prompts
    write_csv(args.output, records)


if __name__ == "__main__":
    main()
