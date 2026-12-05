"""Replay a prefill graph into a device-selected request KV slot."""

import argparse
from contextlib import nullcontext
import csv
from dataclasses import dataclass, field
from itertools import accumulate, chain
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns, process_time, sleep

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, DynamicLayer

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step
from experiments.compact_moe_route.bench_kv_graph_mixed_service import pool_reserved
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill
from experiments.compact_moe_route.indexed_kv_extents import LayerPageStorage, VariableKVStorage
from experiments.compact_moe_route.indexed_kv_storage import OverflowCapacityError, SplitKVStorage, WholeKVStorage


EXTENT_LAYOUTS = ("split_extents", "whole_extents_matched", "whole_extents",
                  "whole_extents_compact", "split_on_fragmentation", "layer_pages")


@triton.jit
def _write_slot(key, value, destinations, slot, staging, slots, slot_stride, pair_stride,
                seq, cap, heads, width: tl.constexpr, kh, ks, kd, vh, vs, vd, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    dim = index % width
    pos = index // width % seq
    head = index // (width * seq)
    live = head < heads
    target = tl.load(slot).to(tl.int64)
    owned = live & (target >= 0) & (target < slots)
    k = tl.load(key + head * kh + pos * ks + dim * kd, live, 0)
    v = tl.load(value + head * vh + pos * vs + dim * vd, live, 0)
    offset = (head * cap + pos) * width + dim
    base = destinations + target * slot_stride
    tl.store(base + offset, k, owned)
    tl.store(base + pair_stride + offset, v, owned)
    if staging is not None:
        tl.store(staging + offset, k, live)
        tl.store(staging + pair_stride + offset, v, live)


class IndexedFutureArena:
    """Expose the current request's unwritten layers through a slot-zero view and a device slot."""

    def __init__(self, storage, stream, first_layer=0):
        self.storage, self.stream = storage, stream
        self.first_layer = first_layer
        self.visible = 0

    def mark_written(self, index):
        if index != self.visible or torch.cuda.current_stream(self.storage.device) != self.stream:
            raise ValueError("Indexed KV writes must use the owning stream in layer order")
        self.visible += 1

    def scratch_after(self, layer, size):
        if layer + 1 != self.visible or torch.cuda.current_stream(self.storage.device) != self.stream:
            raise ValueError("Only the owning stream can borrow the selected request's future layers")
        written = max(0, self.visible - self.first_layer)
        return self.storage[0, written:].view(-1)[:size]


class IndexedPrefillLayer(DynamicLayer):
    def __init__(self, destinations, slot, staging, arena, index):
        super().__init__()
        self.destinations, self.slot, self.staging = destinations, slot, staging
        self.arena, self.index = arena, index
        self.length = 0

    def get_seq_length(self):
        return self.length

    def update(self, key, value, *args, **kwargs):
        slots, _, _, heads, cap, width = self.destinations.shape
        length = key.shape[-2]
        if self.length or key.shape != value.shape or key.shape != (1, heads, length, width) or length > cap:
            raise ValueError("Indexed cache accepts one full, unpadded prompt per replay")
        self.length = length
        _write_slot[(triton.cdiv(heads * length * width, 256),)](
            key, value, self.destinations, self.slot, self.staging, slots, self.destinations.stride(0),
            self.destinations.stride(1), length, cap, heads, width, *key.stride()[-3:], *value.stride()[-3:], 256,
        )
        if self.arena is not None:
            self.arena.mark_written(self.index)
        if self.staging is not None:
            return self.staging[0, ..., :length, :], self.staging[1, ..., :length, :]
        return key, value


@dataclass
class IndexedLane:
    storage: torch.Tensor
    prompt: torch.Tensor
    slot: torch.Tensor
    staging: torch.Tensor | None
    stream: torch.cuda.Stream
    graph: torch.cuda.CUDAGraph | None = None
    first: torch.Tensor | None = None
    token: torch.Tensor | None = None
    overflow: torch.Tensor | None = None
    overflow_slot: torch.Tensor | None = None
    extent_workspace: bool = False

    def prefill(self, model, path, policy):
        home_layers = self.storage.shape[1]
        work, work_slot, first_layer = self.storage, self.slot, 0
        destinations = [(self.storage[:, i], self.slot) for i in range(home_layers)]
        if self.overflow is not None:
            work, work_slot, first_layer = self.overflow, self.overflow_slot, home_layers
            destinations.extend((self.overflow[:, i], self.overflow_slot) for i in range(self.overflow.shape[1]))
        path.indexed_scratch = ((work_slot, work.shape[0], work.stride(0))
                                if policy == "arena_big_borrow" else None)
        path.indexed_scratch_lease = ((work.storage_offset(), work[0].numel())
                                      if self.extent_workspace else None)
        arena = None if policy == "arena_uniform" else IndexedFutureArena(work, self.stream, first_layer)
        cache = Cache(layers=[IndexedPrefillLayer(kv, selector, self.staging, arena, i)
                              for i, (kv, selector) in enumerate(destinations)])
        path.use_prefill = True
        path.mode, path.arena = policy, arena
        return prefill(model, self.prompt, cache=cache)

    def replay(self, index, prompt, length, overflow_index=None):
        if prompt.shape != self.prompt.shape or prompt.dtype != self.prompt.dtype or length != prompt.shape[-1]:
            raise ValueError("Prompt must match the captured shape and type")
        if not 0 <= index < self.storage.shape[0]:
            raise ValueError("The selected KV slot is outside its backing")
        if self.overflow is None:
            valid_overflow = overflow_index is None
        else:
            valid_overflow = overflow_index is not None and 0 <= overflow_index < self.overflow.shape[0]
        if not valid_overflow:
            raise ValueError("The selected overflow slot must match the captured backing")
        with torch.cuda.stream(self.stream):
            self.slot.fill_(index)
            if self.overflow is not None:
                self.overflow_slot.fill_(overflow_index)
            self.prompt.copy_(prompt)
            self.graph.replay()
            tail = () if self.overflow is None else self.overflow[overflow_index]
            return self.first.clone(), Cohort(self.token.clone(), bind_cache(self.storage[index], length, tail))


def cpu_cache_prefix(cache, length):
    for layer in cache.layers:
        for storage in (layer.key_storage, layer.value_storage):
            # Move the contiguous backing first. The CUDA allocator need not pack a strided prefix.
            yield storage.detach().cpu()[..., :length, :]


def prefix_digest(state, logits):
    return digest(chain((state.token, logits), cpu_cache_prefix(state.cache, state.cache.get_seq_length())))


def survivor_signature(survivors, *, allow_append):
    if allow_append:
        return [digest(cpu_cache_prefix(state.cache, prefix)) for _, _, state, prefix in survivors]
    return [prefix_digest(state, first) for _, first, state, _ in survivors]


def fits_decode_capacity(slots, victims, cut, extra_decode, steps):
    ages = [0] * slots
    for victim in victims:
        ages = [age + cut + (extra_decode and i != victim) for i, age in enumerate(ages)]
        if max(ages) > steps:
            return False
        ages[victim] = 0
    return True


def verify_continuations(model, retained, requests, history, expected, steps, stream):
    exact = 0
    with torch.cuda.stream(stream):
        for index, (out, state) in zip(requests, retained, strict=True):
            generated = history[index]
            target = expected[index]
            generated.extend(decode_step(model, state) for _ in range(steps - len(generated)))
            exact += generated == target[1] and prefix_digest(state, out) == target[2]
    stream.synchronize()
    return exact


def replay_with_decode(model, target, local_slot, prompt, length, peer, survivors, *,
                       order, lead_count=0, overflow_index=None, group_decode=None, publish_arrival=None,
                       publish_decode=None):
    start = torch.cuda.Event(enable_timing=True)
    prefill_ready = torch.cuda.Event(enable_timing=True)
    survivor_ready = [torch.cuda.Event(enable_timing=True) for _ in survivors]
    main_stream = torch.cuda.current_stream()
    # The peer may still read these allocations after advance replaces the tokens.
    prior_tokens = [state.token for _, state in survivors]

    def launch_prefill():
        arrival = target.replay(local_slot, prompt, length, overflow_index)
        prefill_ready.record(target.stream)
        if publish_arrival is not None:
            with torch.cuda.stream(target.stream):
                publish_arrival(arrival[1].token)
        return arrival

    tick = perf_counter()
    start.record()
    target.stream.wait_event(start)
    peer.wait_event(start)
    if order in ("overlap", "serial"):
        arrival = launch_prefill()
    if order == "serial":
        peer.wait_event(prefill_ready)
    with torch.cuda.stream(peer):
        decoded = []
        if group_decode is not None and len(survivors) > 1:
            if lead_count:
                raise ValueError("Joint decode cannot publish a survivor before the group finishes")
            decoded = group_decode(survivors)
            for ready in survivor_ready:
                ready.record()
        else:
            for position, ((index, state), ready) in enumerate(zip(survivors, survivor_ready, strict=True), 1):
                logits = advance(model, state)
                ready.record()
                decoded.append((index, state.token, logits))
                if position == lead_count:
                    target.stream.wait_event(ready if order == "lead" else start)
                    arrival = launch_prefill()
        if publish_decode is not None:
            publish_decode(decoded)
    if order == "decode_first":
        target.stream.wait_event(survivor_ready[-1])
        arrival = launch_prefill()
    main_stream.wait_event(prefill_ready)
    main_stream.wait_event(survivor_ready[-1])
    main_stream.synchronize()
    del prior_tokens
    return (arrival, decoded, 1000 * (perf_counter() - tick), start.elapsed_time(prefill_ready),
            [start.elapsed_time(ready) for ready in survivor_ready])


@dataclass
class QueuedRequest:
    logical: int
    first: torch.Tensor
    state: Cohort
    decoded_steps: int = 0
    digests: list = field(default_factory=list)


def relocate_one_extent(kv, plan, active, stream):
    _, moved, source, target = plan
    incumbent = active[moved].state
    written = incumbent.cache.get_seq_length()
    home, tail = kv.graph_storage(kv.sizes[moved])
    stores = (home,) if tail is None else (home, tail)
    copied = 0
    tick = perf_counter()
    with torch.cuda.stream(stream):
        for store in stores:
            prefix = store[source, ..., :written, :]
            store[target, ..., :written, :].copy_(prefix)
            copied += prefix.nbytes
        incumbent.cache = bind_cache(home[target], written, () if tail is None else tail[target])
    stream.synchronize()
    kv.finish_relocation(plan)
    return copied, 1000 * (perf_counter() - tick)


def mark_queue_phase(phase, path):
    if path is not None:
        with path.open("a") as file:
            file.write(f"{perf_counter_ns()} {phase}\n")


def run_complete_queue(model, prompts, lengths, expected, kv, slot_owner, streams, args, phase="timed_0"):
    """Drain the same FIFO arrival trace and output quotas."""
    if args.queue_host_delivery == "blocking":
        return drain_queue(model, prompts, lengths, expected, kv, slot_owner, streams, args, phase)
    from experiments.compact_moe_route.queue_host_delivery import QueueHostDelivery
    output_lengths = args.queue_output_lengths or [args.steps + 1] * len(prompts)
    producer_streams = streams if args.queue_host_delivery == "pinned_stream_event" else ()
    reorder = args.queue_host_delivery == "pinned_stream_reorder"
    with QueueHostDelivery(output_lengths, producer_streams, reorder_tokens=reorder) as delivery:
        return drain_queue(model, prompts, lengths, expected, kv, slot_owner, streams, args, phase, delivery)


def drain_queue(model, prompts, lengths, expected, kv, slot_owner, streams, args, phase, delivery=None):
    active = {}
    unused = set(range(args.slots))
    next_request = 0
    admission_times = [None] * len(prompts)
    first_times = [None] * len(prompts)
    completion_times = [None] * len(prompts)
    blocking_delivery = args.cpu_delivery and delivery is None
    sequences = [[] for _ in prompts] if blocking_delivery else None
    delivery_times = [[] for _ in prompts] if blocking_delivery else None
    publish_in_producer = args.queue_host_delivery.startswith("pinned_stream")
    output_lengths = args.queue_output_lengths or [args.steps + 1] * len(prompts)
    arrivals = args.queue_arrival_ms or [0.0] * len(prompts)
    peak_active = peak_long = prefill_matches = completions_exact = 0
    decode_calls = 0
    decode_widths = [0] * (args.slots + 1)
    admission_decode_widths = [0] * (args.slots + 1)
    long_capacity_blocked_rounds = 0
    fragmentation_blocked_rounds = 0
    run_limit_blocked_rounds = 0
    relocation_bytes = []
    relocation_times = []
    short_capacity_blocked_rounds = 0
    idle_wait = 0.0
    decode_profiled = False
    rounds = []
    scheduled_rounds = args.queue_replay
    decode_stream = streams[0]
    whole = isinstance(kv, WholeKVStorage)
    page_layers = isinstance(kv, LayerPageStorage)
    extents = page_layers or isinstance(kv, VariableKVStorage)
    previous_admission_runs = len(kv.admission_runs) if page_layers else 0
    if page_layers:
        kv.pool.peak_used = kv.pool.used
    if args.steps < 1:
        raise ValueError("At least one token after prefill is needed for this queue workload")
    group_decode = None
    if args.queue_decode_plan != "serial":
        from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder

        layerwise = LayerwiseDecoder(model, args.block_m)

        def group_decode(survivors):
            indices, states = zip(*survivors, strict=True)
            logits = layerwise.advance_many(states, args.queue_decode_plan)
            return [(index, state.token, output) for index, state, output in zip(indices, states, logits, strict=True)]

    def publish_arrival(logical, token):
        delivery.publish([(logical, 0, token)])

    def publish_decode(decoded):
        delivery.publish([(active[slot].logical, active[slot].decoded_steps + 1, token)
                          for slot, token, _ in decoded])

    torch.cuda.synchronize()
    mark_queue_phase(f"{phase}_start", args.phase_log)
    begin = perf_counter()
    cpu_begin = process_time()

    while next_request < len(prompts) or active:
        can_admit = False
        if next_request < len(prompts) and unused:
            size = lengths[next_request]
            long = size > kv.short
            now = 1000 * (perf_counter() - begin)
            due = arrivals[next_request]
            if scheduled_rounds is None and not active and now < due:
                wait_start = perf_counter()
                sleep((due - now) / 1000)
                idle_wait += perf_counter() - wait_start
                continue
            if extents:
                capacity = kv.can_admit(size)
                fragmented = (now >= due and not capacity
                              and kv.pool.pages - kv.pool.used >= kv.extent_pages[size])
                fragmentation_blocked_rounds += fragmented
                if page_layers and fragmented and kv.capacity(size) >= kv.layers:
                    run_limit_blocked_rounds += 1
            elif args.queue_whole_spill:
                capacity = kv.active_longs < len(kv.wide) if long else any(kv.free.values())
            elif whole:
                capacity = bool(kv.free[long])
            else:
                capacity = not long or bool(kv.free)
            long_capacity_blocked_rounds += now >= due and long and not capacity
            short_capacity_blocked_rounds += now >= due and not long and not capacity
            can_admit = now >= due and capacity
        if scheduled_rounds is not None:
            if len(rounds) == len(scheduled_rounds):
                raise RuntimeError("Recorded schedule ended before the queue completed")
            admit = scheduled_rounds[len(rounds)] == "A"
            if admit and not can_admit:
                raise RuntimeError("Recorded admission is incompatible with the request capacity")
            can_admit = admit
        rounds.append("A" if can_admit else "D")
        if can_admit:
            logical = next_request
            admission_times[logical] = now - arrivals[logical]
            slot = min(unused)
            size = lengths[logical]
            unused.remove(slot)
            if extents:
                move = kv.reserve_relocation(size)
                if move is not None:
                    copied, elapsed = relocate_one_extent(kv, move, active, streams[slot % args.lanes])
                    relocation_bytes.append(copied)
                    relocation_times.append(elapsed)
                overflow = kv.assign(slot, size)
            elif whole:
                location, relocation = kv.assign(slot, size)
                overflow = None
            else:
                overflow = kv.graph_overflow_slot(slot, kv.assign(slot, size))
            owner, local = slot_owner(slot, size)
            if whole and relocation is not None:
                moved, source, target = relocation
                incumbent = active[moved].state
                written = incumbent.cache.get_seq_length()
                old_storage, new_storage = kv.view(kv.short, source), kv.view(kv.short, target)
                if args.copy_whole_kv:
                    old_prefix, new_prefix = old_storage, new_storage
                else:
                    old_prefix = old_storage[..., :written, :]
                    new_prefix = new_storage[..., :written, :]
                started = perf_counter()
                with torch.cuda.stream(owner.stream):
                    new_prefix.copy_(old_prefix)
                    incumbent.cache = bind_cache(new_storage, written)
                owner.stream.synchronize()
                relocation_bytes.append(old_prefix.nbytes)
                relocation_times.append(1000 * (perf_counter() - started))
            if not args.timed_queue:
                with torch.cuda.stream(owner.stream):
                    if whole:
                        kv.view(size, location).fill_(float("nan"))
                    else:
                        kv.poison(slot, size, overflow)
            if active and args.survivor_decode != "none":
                peer = streams[1 - slot % args.lanes]
                survivors = [(i, request.state) for i, request in active.items()]
                (first, state), decoded, _, _, _ = replay_with_decode(
                    model, owner, local, prompts[logical], size, peer, survivors,
                    order=args.survivor_decode, overflow_index=overflow, group_decode=group_decode,
                    publish_arrival=(lambda token: publish_arrival(logical, token)) if publish_in_producer else None,
                    publish_decode=publish_decode if publish_in_producer else None,
                )
            else:
                first, state = owner.replay(local, prompts[logical], size, overflow)
                if publish_in_producer:
                    with torch.cuda.stream(owner.stream):
                        publish_arrival(logical, state.token)
                owner.stream.synchronize()
                decoded = []
            first_times[logical] = 1000 * (perf_counter() - begin) - arrivals[logical]
            active[slot] = QueuedRequest(logical, first, state)
            next_request += 1
            peak_active = max(peak_active, len(active))
            if extents:
                active_long = sum(value is not None and value > kv.short for value in kv.sizes)
            else:
                active_long = kv.active_longs if whole else sum(value is not None for value in kv.assignments)
            peak_long = max(peak_long, active_long)
            if not args.timed_queue:
                prefill_matches += prefix_digest(state, first) == expected[logical][0]
        else:
            if not active:
                raise RuntimeError("The queue cannot admit its next request")
            prior_tokens = [request.state.token for request in active.values()]
            profile = phase == "timed_0" and not decode_profiled and args.profile_decode_width == len(active)
            label = (f"kv-queue-decode/{model.config.model_type}/{args.queue_decode_plan}/{args.offset}/"
                     f"{len(rounds) - 1}/{len(active)}") if profile else None
            with capture_range(profile), torch.cuda.nvtx.range(label) if profile else nullcontext():
                with torch.cuda.stream(decode_stream):
                    if group_decode is not None and len(active) > 1:
                        decoded = group_decode([(slot, request.state) for slot, request in active.items()])
                    else:
                        decoded = []
                        for slot, request in active.items():
                            logits = advance(model, request.state)
                            decoded.append((slot, request.state.token, logits))
                    if publish_in_producer:
                        publish_decode(decoded)
                decode_stream.synchronize()
            if profile:
                decode_profiled = True
            del prior_tokens

        if decoded:
            decode_widths[len(decoded)] += 1
            if can_admit:
                admission_decode_widths[len(decoded)] += 1
        if args.queue_host_delivery == "pinned_round":
            if can_admit:
                publish_arrival(logical, state.token)
            publish_decode(decoded)
        if sequences is not None:
            ready = [(active[index].logical, token) for index, token, _ in decoded]
            if can_admit:
                ready.append((logical, state.token))
            host_tokens = torch.cat([token.view(-1) for _, token in ready]).cpu().tolist()
            delivered = 1000 * (perf_counter() - begin)
            for (request_index, _), token_id in zip(ready, host_tokens, strict=True):
                sequences[request_index].append(token_id)
                delivery_times[request_index].append(delivered - arrivals[request_index])
            if can_admit:
                first_times[logical] = delivery_times[logical][0]
        for slot, token, logits in decoded:
            request = active[slot]
            request.decoded_steps += 1
            decode_calls += 1
            if not args.timed_queue:
                request.digests.append(digest((token, logits)))
            if request.decoded_steps == output_lengths[request.logical] - 1:
                logical = request.logical
                if blocking_delivery:
                    completion_times[logical] = delivery_times[logical][-1]
                else:
                    completion_times[logical] = 1000 * (perf_counter() - begin) - arrivals[logical]
                if not args.timed_queue:
                    completions_exact += (request.digests == expected[logical][1]
                                          and prefix_digest(request.state, request.first) == expected[logical][2])
                del active[slot]
                unused.add(slot)
                kv.release(slot)
            del token, logits
        del decoded
    if delivery is not None:
        sequences, stamps = delivery.finish()
        delivery_times = [[1000 * (stamp - begin) - arrival for stamp in times]
                          for times, arrival in zip(stamps, arrivals, strict=True)]
        first_times = [times[0] for times in delivery_times]
        completion_times = [times[-1] for times in delivery_times]
    elapsed = perf_counter() - begin
    cpu_ms = 1000 * (process_time() - cpu_begin)
    mark_queue_phase(f"{phase}_end", args.phase_log)
    if decode_calls != sum(output_lengths) - len(prompts):
        raise RuntimeError("Some queued requests did not complete their fixed output workload")
    if scheduled_rounds is not None and rounds != list(scheduled_rounds):
        raise RuntimeError("The queue completed before the recorded schedule ended")
    row = {"queue_requests": len(prompts), "queue_prompt_tokens": sum(lengths), "queue_decode_calls": decode_calls,
           "queue_generated_tokens": len(prompts) + decode_calls, "queue_peak_active": peak_active,
           "queue_decode_width_counts": "|".join(map(str, decode_widths[1:])),
           "queue_admission_decode_width_counts": "|".join(map(str, admission_decode_widths[1:])),
           "queue_peak_long": peak_long, "queue_long_capacity_blocked_rounds": long_capacity_blocked_rounds,
           "queue_short_capacity_blocked_rounds": short_capacity_blocked_rounds, "queue_rounds": "".join(rounds),
           "kv_relocation_bytes": sum(relocation_bytes), "queue_kv_relocations": len(relocation_bytes),
           "queue_kv_relocation_ms": sum(relocation_times)}
    if page_layers:
        runs = kv.admission_runs[previous_admission_runs:]
        row.update({"queue_fragmentation_blocked_rounds": fragmentation_blocked_rounds,
                    "queue_run_limit_blocked_rounds": run_limit_blocked_rounds,
                    "queue_layer_fit_blocked_rounds": fragmentation_blocked_rounds - run_limit_blocked_rounds,
                    "queue_two_extent_admissions": runs.count(2),
                    "queue_largest_admission_run_count": max(runs),
                    "queue_admission_run_counts": "|".join(map(str, runs)),
                    "queue_peak_extent_bytes": kv.pool.peak_used * kv.page_bytes})
    elif extents:
        row.update({"queue_fragmentation_blocked_rounds": fragmentation_blocked_rounds,
                    "queue_two_extent_admissions": kv.two_extent_admissions,
                    "queue_peak_extent_bytes": kv.pool.peak_used * kv.page_bytes})
    if args.timed_queue:
        if phase == "timed_0" and args.profile_decode_width is not None and not decode_profiled:
            raise RuntimeError("No decode-only round matched the requested profile width")
        if delivery is not None:
            row["queue_host_pinned_bytes"] = delivery.values.nbytes
            row["queue_host_copy_packets"] = delivery.packets
            row["queue_host_waiters_cpu_ms"] = 1000 * sum(delivery.worker_cpu_seconds)
        row.update({"queue_wall_ms": elapsed * 1000, "queue_process_cpu_ms": cpu_ms,
                    "queue_completed_requests_per_s": len(prompts) / elapsed,
                    "queue_output_tokens_per_s": (len(prompts) + decode_calls) / elapsed,
                    "queue_idle_wait_ms": idle_wait * 1000,
                    "queue_drain_after_last_arrival_ms": elapsed * 1000 - arrivals[-1],
                    "queue_admission_each_ms": "|".join(map(str, admission_times)),
                    "queue_first_ready_each_ms": "|".join(map(str, first_times)),
                    "queue_completion_each_ms": "|".join(map(str, completion_times)), "status": "timed"})
        if sequences is not None:
            if [len(sequence) for sequence in sequences] != output_lengths:
                raise RuntimeError("Host delivery did not return every requested token")
            row["queue_generated_token_ids"] = json.dumps(sequences, separators=(",", ":"))
            row["queue_cpu_delivery_each_ms"] = json.dumps(delivery_times, separators=(",", ":"))
            row["queue_cpu_last_delivery_ms"] = max(arrival + times[-1]
                                                   for times, arrival in zip(delivery_times, arrivals, strict=True))
    else:
        row.update({"queue_prefills_exact": prefill_matches, "queue_completions_exact": completions_exact,
                    "status": "ok" if prefill_matches == completions_exact == len(prompts) else "mismatch"})
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--prefill-fc1-block-n", type=int, choices=(64, 128), default=128)
    parser.add_argument("--prefill-route-store", choices=("sorted", "token_order", "single_map"), default="sorted")
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--mode", choices=("direct", "one_layer_staging"), required=True)
    parser.add_argument("--prefill-policy", choices=("arena_uniform", "arena_big_borrow", "arena_big_same_schedule"),
                        default="arena_uniform")
    parser.add_argument("--prefill-window-limit", type=int, choices=(512, 768, 1024, 1536, 2048), default=2048)
    parser.add_argument("--match-static-output-copies", action="store_true",
                        help="Copy logits and token inside the graph as in the static-slot control")
    parser.add_argument("--slots", type=int, default=5)
    parser.add_argument("--lanes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--overlap-prefills", action="store_true")
    parser.add_argument("--first-prefill-alone", action="store_true",
                        help="Finish slot zero before overlapping the remaining prefills")
    parser.add_argument("--shared-external-expert-scratch", action="store_true",
                        help="Use one external MoE workspace across non-overlapping prefill graphs")
    parser.add_argument("--survivor-decode",
                        choices=("none", "serial", "decode_first", "overlap", "lead", "soft_lead"), default="none",
                        help="Run one decode step for each survivor during a replacement wave")
    parser.add_argument("--decode-lead-count", type=int, default=0,
                        help="Number of survivor launches preceding the prefill in a lead policy")
    parser.add_argument("--decode-on-prefill-stream", action="store_true",
                        help="Reuse lane zero for drained-group decode and its library workspaces")
    parser.add_argument("--admission-lane", type=int, choices=(0, 1),
                        help="Route incoming prefills through one fixed lane in the split KV layout")
    parser.add_argument("--decode-priority", action="store_true",
                        help="Give the fixed admission lane's decode peer high CUDA stream priority")
    parser.add_argument("--per-slot-graphs", action="store_true",
                        help="Capture one indexed-shaped graph per fixed slot with a shared pool on each lane")
    parser.add_argument("--share-shape-pools", action="store_true",
                        help="Share a graph pool across prompt lengths on each prefill stream")
    parser.add_argument("--kv-overflow", choices=("none", "dense", "shared", "whole", *EXTENT_LAYOUTS), default="none",
                        help="Compare dense, split KV, and whole size-class KV backing")
    parser.add_argument("--long-slot-count", type=int,
                        help="Long request quota, or maximum-length reference count for the extent budget")
    parser.add_argument("--short-limit", type=int,
                        help="Reserve a short KV class up to this prompt length")
    parser.add_argument("--extent-page-bytes", type=int, choices=(256, 4096, 65536))
    parser.add_argument("--extent-placement", choices=("first_fit", "best_fit", "two_ended", "alternating", "slot_ends"))
    parser.add_argument("--layer-page-runs", type=int, choices=(0, 1, 2),
                        help="Bound layer-page runs per request. Zero permits any number of runs.")
    parser.add_argument("--copy-whole-kv", action="store_true",
                        help="Relocate the contiguous short slab including its unused decode tail")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--prompt-lengths", type=int, nargs="+",
                        help="List the lengths for initial requests followed by replacement requests")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--complete-queue", action="store_true",
                        help="Drain an initially pending FIFO queue with identical output lengths")
    parser.add_argument("--timed-queue", action="store_true",
                        help="Time the queue without copying tensors for verification")
    parser.add_argument("--phase-log", type=Path, help="Append monotonic timestamps for an external memory sampler")
    parser.add_argument("--cpu-delivery", action="store_true", help="Deliver generated token IDs to the host")
    parser.add_argument("--queue-host-delivery",
                        choices=("blocking", "pinned_round", "pinned_stream",
                                 "pinned_stream_reorder", "pinned_stream_event"),
                        default="blocking", help="Choose when to copy tokens and how to wait for them")
    parser.add_argument("--queue-decode-plan",
                        choices=("serial", "layerwise", "direct_slots", "first_slot", "fused_first_slot",
                                 "grouped", "expert_scan"),
                        default="serial")
    parser.add_argument("--profile-decode-width", type=int, choices=range(1, 9),
                        help="Profile one decode-only queue round with this many live requests")
    parser.add_argument("--queue-warmup", action="store_true", help="Drain a warmup queue before measuring")
    parser.add_argument("--queue-warmup-all-ready", action="store_true",
                        help="Omit waiting for timed arrivals during warmup")
    parser.add_argument("--queue-output-lengths", type=int, nargs="+",
                        help="Output tokens for each queued request, including its prefill token")
    parser.add_argument("--queue-arrival-ms", type=float, nargs="+",
                        help="FIFO release times from the start of the queue benchmark")
    parser.add_argument("--queue-replay", type=Path,
                        help="Verify output using the admission/decode order of a timed CSV run")
    parser.add_argument("--queue-whole-spill", action="store_true",
                        help="Let short requests use empty long slabs and move them on long admission")
    parser.add_argument("--cut", type=int, default=4)
    parser.add_argument("--service-rate", action="store_true",
                        help="Time continuous replacement without per-wave validation copies")
    retire = parser.add_mutually_exclusive_group()
    retire.add_argument("--victim", type=int, default=0)
    retire.add_argument("--retire-sequence", type=int, nargs="+",
                        help="Replace the listed slots in order after each group of decode steps")
    parser.add_argument("--offset", type=int, default=237568)
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--nsight", action="store_true", help="Profile only the replacement prefill")
    trace.add_argument("--profile-prefills", action="store_true", help="Profile the initial prefill group")
    parser.add_argument("--nsight-wave", type=int, default=0, help="Index of the replacement to profile")
    parser.add_argument("--nsight-relocation", action="store_true",
                        help="Capture the whole-slab relocation at the selected replacement")
    args = parser.parse_args()
    victims = args.retire_sequence if args.retire_sequence else (args.victim,)
    count = len(args.prompt_lengths or ()) if args.complete_queue else args.slots + len(victims)
    lengths = args.prompt_lengths or [args.tokens] * count
    max_length = max(lengths, default=0)
    extra_decode = args.survivor_decode != "none"
    whole_kv = args.kv_overflow == "whole"
    split_kv = args.kv_overflow in ("dense", "shared")
    extent_kv = args.kv_overflow in EXTENT_LAYOUTS
    page_layers = args.kv_overflow == "layer_pages"
    if min(args.slots, args.tokens, args.steps, args.cap_mib) < 1 or args.offset < 0:
        parser.error("Use positive workload lengths, capacity, and a valid offset")
    if not args.complete_queue:
        if args.cut < 0 or args.cut + extra_decode < 1 or any(not 0 <= slot < args.slots for slot in victims):
            parser.error("Use a valid slot and advance at least one request per replacement")
        if not fits_decode_capacity(args.slots, victims, args.cut, extra_decode, args.steps):
            parser.error("The longest-lived request exceeds the decode capacity")
    if args.service_rate and (args.complete_queue or args.nsight or args.profile_prefills):
        parser.error("Measure the replacement service rate independently of the queue and profiler")
    if args.complete_queue and (
        not (split_kv or whole_kv or extent_kv) or count <= args.slots or args.lanes != 2 or args.per_slot_graphs
        or args.admission_lane is not None
        or args.nsight or args.profile_prefills or args.survivor_decode not in ("none", "serial", "overlap", "decode_first")
    ):
        parser.error("The fixed-output queue needs both dynamic lanes, size-aware KV and more requests than slots")
    if args.timed_queue and not args.complete_queue:
        parser.error("Time the fixed-output queue with --complete-queue")
    if args.queue_decode_plan != "serial" and (not args.complete_queue or args.slots > 8):
        parser.error("Layerwise queue decode supports the complete queue with up to eight live requests")
    if args.profile_decode_width is not None and (not args.timed_queue or args.profile_decode_width > args.slots):
        parser.error("Select an available decode-only width in a timed queue")
    if (args.cpu_delivery or args.queue_warmup or args.phase_log is not None) and not args.timed_queue:
        parser.error("Host delivery, warmup and phase logging apply to the timed queue")
    if args.queue_host_delivery != "blocking" and not args.cpu_delivery:
        parser.error("Pinned queue delivery requires --cpu-delivery")
    if args.queue_warmup_all_ready and not args.queue_warmup:
        parser.error("All-ready warmup requires --queue-warmup")
    if args.queue_whole_spill and not (args.complete_queue and whole_kv):
        parser.error("Queue slab spill requires the whole-slot KV backing")
    if args.queue_output_lengths is not None and (
        not args.complete_queue or len(args.queue_output_lengths) != count
        or min(args.queue_output_lengths) < 2 or max(args.queue_output_lengths) > args.steps + 1
    ):
        parser.error("The queue needs one output length of 2 through steps+1 per request")
    if args.queue_arrival_ms is not None and (
        not args.complete_queue or len(args.queue_arrival_ms) != count
        or any(not isfinite(t) or t < 0 for t in args.queue_arrival_ms)
        or sorted(args.queue_arrival_ms) != args.queue_arrival_ms
    ):
        parser.error("The queue needs one finite, nondecreasing arrival time per request")
    if args.queue_replay is not None:
        if not args.complete_queue or args.timed_queue or args.queue_arrival_ms is not None:
            parser.error("Verify a recorded schedule independently of arrival timers")
        with args.queue_replay.open(newline="") as file:
            timed = next(csv.DictReader(file))
        args.queue_replay = timed["queue_rounds"]
        if (timed["status"] != "timed" or int(timed["offset"]) != args.offset
                or timed["checkpoint"] != args.model.name or int(timed["cap_mib"]) != args.cap_mib
                or int(timed["requested_slots"]) != args.slots or timed["kv_overflow"] != args.kv_overflow
                or int(timed["long_slot_count"]) != args.long_slot_count
                or str(args.short_limit or min(lengths)) != timed["short_limit"]
                or timed["survivor_decode"] != args.survivor_decode
                or timed.get("queue_decode_plan", "serial") != args.queue_decode_plan
                or timed["queue_whole_spill"] != str(args.queue_whole_spill)
                or (page_layers and (timed.get("kv_layer_page_runs") != str(args.layer_page_runs)
                                    or timed.get("kv_extent_page_bytes") != str(args.extent_page_bytes or 256)))
                or timed["prompt_lengths"] != "|".join(map(str, lengths))
                or timed.get("queue_output_lengths", "") != "|".join(map(str, args.queue_output_lengths or []))
                or args.queue_replay.count("A") != count or set(args.queue_replay) - {"A", "D"}):
            parser.error("Recorded schedule must use the same queue inputs and allocation")
    if len(lengths) != count or min(lengths) < 1:
        parser.error("Map a positive prompt length to every initial and arriving request")
    if args.nsight and not 0 <= args.nsight_wave < len(victims):
        parser.error("Choose an existing replacement wave for profiling")
    if args.nsight_relocation and (not args.nsight or not whole_kv):
        parser.error("Relocation capture requires one profiled replacement with whole slabs")
    if args.copy_whole_kv and not whole_kv:
        parser.error("Whole-slab copy applies to the relocating baseline")
    if extent_kv and not args.complete_queue:
        parser.error("Variable KV extents require the complete queue")
    if page_layers != (args.layer_page_runs is not None):
        parser.error("Specify the run limit only with layer-page storage")
    if page_layers and (args.prefill_policy != "arena_big_borrow" or args.extent_placement is not None
                        or args.prefill_fc1_block_n != 128 or args.prefill_route_store != "sorted"):
        parser.error("The layer-page controls share the paged FC1/FC2 plan and placement")
    if not extent_kv and (args.extent_page_bytes is not None or args.extent_placement is not None):
        parser.error("Extent alignment and placement require variable KV storage")
    if split_kv or whole_kv or extent_kv:
        if (args.mode != "direct" or (args.short_limit is None and len(set(lengths)) != 2)
                or (args.short_limit is not None and not min(lengths) <= args.short_limit < max_length)):
            parser.error("Choose two KV capacity classes and direct layer views")
        if args.long_slot_count is None or not 1 <= args.long_slot_count <= args.slots:
            parser.error("Choose a positive number of overflow slots up to the active slot count")
        if whole_kv and args.long_slot_count == args.slots:
            parser.error("The whole-slab comparison needs some dedicated short slots")
    elif args.long_slot_count is not None or args.short_limit is not None:
        parser.error("KV size-class limits need a size-aware backing")
    if args.admission_lane is not None and (not split_kv or args.lanes != 2 or args.per_slot_graphs):
        parser.error("A fixed admission lane needs two dynamic Graph lanes with split KV")
    if args.decode_priority and args.admission_lane is None:
        parser.error("High decode priority needs a fixed admission lane")
    if args.lanes > args.slots or (args.overlap_prefills and args.lanes == 1):
        parser.error("Overlap needs two occupied prefill lanes")
    if args.first_prefill_alone and not args.overlap_prefills:
        parser.error("The first-prefill policy extends overlapped replay")
    if args.shared_external_expert_scratch and (
        args.overlap_prefills or args.prefill_policy != "arena_big_same_schedule"
    ):
        parser.error("Shared external scratch needs serialized prefills and the matched external policy")
    if extra_decode and (args.lanes != 2 or not args.decode_on_prefill_stream):
        parser.error("Survivor decode during admission needs two warmed, independently owned streams")
    if (args.per_slot_graphs or args.share_shape_pools) and not args.match_static_output_copies:
        parser.error("Graphs sharing a pool need persistent output copies outside that pool")
    if args.survivor_decode in ("lead", "soft_lead"):
        if not 0 < args.decode_lead_count < args.slots - 1:
            parser.error("Lead policies require at least one survivor before and one after the prefill launch")
    elif args.decode_lead_count:
        parser.error("Only lead policies take a decode lead count")
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("Use the native allocator for capacity experiments")
    cap = args.cap_mib * 2**20
    mark_queue_phase("construction_start", args.phase_log)
    free, total = torch.cuda.mem_get_info()
    row = {"checkpoint": args.model.name, "mode": args.mode, "offset": args.offset, "cap_mib": args.cap_mib,
           "device_free_at_admission": free, "requested_slots": args.slots, "tokens": max_length,
           "steps": args.steps, "retired_slot": victims[0], "retired_after_steps": args.cut,
           "queue_decode_plan": args.queue_decode_plan,
           "service_rate": args.service_rate,
           "replacements": len(victims), "retire_sequence": "|".join(map(str, victims)),
           "prompt_lengths": "|".join(map(str, lengths)), "arrival_tokens": "|".join(map(str, lengths[args.slots:])),
           "prefill_policy": args.prefill_policy, "packed_slots": True,
           "prefill_window_limit": args.prefill_window_limit,
           "prefill_fc1_block_n": args.prefill_fc1_block_n,
           "prefill_route_store": args.prefill_route_store,
           "lanes": args.lanes, "overlap_prefills": args.overlap_prefills,
           "shared_external_expert_scratch": args.shared_external_expert_scratch,
           "first_prefill_alone": args.first_prefill_alone,
           "decode_on_prefill_stream": args.decode_on_prefill_stream, "survivor_decode": args.survivor_decode,
           "admission_lane": args.admission_lane, "decode_priority": args.decode_priority,
           "decode_lead_count": args.decode_lead_count,
           "per_slot_graphs": args.per_slot_graphs,
           "share_shape_pools": args.share_shape_pools,
           "kv_overflow": args.kv_overflow, "long_slot_count": args.long_slot_count,
           "copy_whole_kv": args.copy_whole_kv,
           "slot_lanes": "|".join(str(i % args.lanes) for i in range(args.slots)),
           "match_static_output_copies": args.match_static_output_copies,
           "cublas_workspace_bytes": torch.backends.cuda.cublas_workspace_size(),
           "cublaslt_workspace_bytes": torch.backends.cuda.cublaslt_workspace_size(), "status": "headroom"}
    if args.complete_queue:
        row["queue_host_delivery"] = args.queue_host_delivery
        row["complete_queue"], row["timed_queue"] = True, args.timed_queue
        row["queue_whole_spill"] = args.queue_whole_spill
        for field_name in ("retired_slot", "retired_after_steps", "replacements", "retire_sequence", "arrival_tokens"):
            row.pop(field_name)
        if args.queue_output_lengths is not None:
            row["queue_output_lengths"] = "|".join(map(str, args.queue_output_lengths))
        if args.queue_arrival_ms is not None:
            row["queue_arrival_ms"] = "|".join(map(str, args.queue_arrival_ms))
        if args.queue_replay is not None:
            row["queue_replayed_schedule"] = True
    if cap + 512 * 2**20 > free:
        write_csv(args.output, [row])
        return
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    stage = "load"
    try:
        cap_tokens = max_length + args.steps
        *offsets, end = accumulate(lengths, initial=args.offset)
        model, ids = load_inputs(args.model, args.corpus, end)
        row["model"] = model.config.model_type
        config = model.config
        if cap_tokens > config.max_position_embeddings:
            raise ValueError("Workload exceeds the checkpoint context")
        windows = {size: tuple(w for w in (2048, 1536, 1024, 768, 512) if w <= min(size, args.prefill_window_limit))
                   for size in set(lengths)}
        if args.prefill_policy != "arena_uniform" and not all(windows.values()):
            raise ValueError("The large expert policy requires at least 512 prefill tokens")
        path_args = (model, args.block_m, max_length, int(args.low_mib * 2**20),
                     int(args.high_mib * 2**20), 256, windows[max_length])
        if page_layers:
            from experiments.compact_moe_route.bench_layer_pages import LayerPageExperts, PooledPrefill

            path = LayerPageExperts(*path_args, policy="paged", page_elements=0)
        else:
            path = KVArenaExperts(*path_args, prefill_fc1_block_n=args.prefill_fc1_block_n,
                                  prefill_route_store=args.prefill_route_store)
        prompts = [prompt_batch(ids, offset, size, 1) for offset, size in zip(offsets, lengths, strict=True)]
        ref = json.loads(args.oracle.read_text())
        fingerprint = {"model": row["model"], "offset": args.offset, "tokens": max_length,
                       "steps": args.steps, "block_m": args.block_m}
        if args.prompt_lengths is not None:
            fingerprint["prompt_lengths"] = lengths
        if args.queue_output_lengths is not None:
            fingerprint["output_lengths"] = args.queue_output_lengths
        if (any(ref[k] != v for k, v in fingerprint.items()) or ref.get("blas_workspace_bytes") is not None
                or ref["prompts"][:count] != [digest((p,)) for p in prompts] or len(ref["outputs"]) < count):
            raise ValueError("Oracle must match all original and replacement prompts")
        expected = ref["outputs"][:count]
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        arena_shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, cap_tokens, head_dim)
        stage = "slot_storage"
        if split_kv or whole_kv or extent_kv:
            short = min(lengths) if args.short_limit is None else args.short_limit
            row["short_limit"] = short
            short_shape = (*arena_shape[:-2], short + args.steps, head_dim)
            if whole_kv:
                kv = WholeKVStorage(args.slots, short, short_shape, arena_shape, args.long_slot_count,
                                    model.dtype, model.device)
            elif page_layers:
                kv = LayerPageStorage(args.slots, short, short_shape, arena_shape, lengths, args.steps,
                                      args.long_slot_count, model.dtype, model.device,
                                      intermediate=path.expert_shape[1], panel=path.panel,
                                      max_runs=args.layer_page_runs, page_bytes=args.extent_page_bytes or 256)
                row["kv_extent_page_bytes"] = kv.page_bytes
                row["kv_layer_page_runs"] = args.layer_page_runs
                row["kv_layer_quanta_by_length"] = "|".join(
                    f"{size}:{pages}" for size, pages in sorted(kv.layer_quanta.items())
                )
            elif extent_kv:
                kv = VariableKVStorage(args.slots, short, short_shape, arena_shape, lengths, args.steps,
                                       args.long_slot_count, model.dtype, model.device, layout=args.kv_overflow,
                                       page_bytes=args.extent_page_bytes or 65536,
                                       placement=args.extent_placement or "first_fit")
                row["kv_extent_page_bytes"] = kv.page_bytes
                row["kv_extent_pool_bytes"] = kv.pool.pages * kv.page_bytes
                row["kv_extent_placement"] = kv.placement
                row["kv_extent_pages_by_length"] = "|".join(
                    f"{size}:{pages}" for size, pages in sorted(kv.extent_pages.items())
                )
            else:
                kv = SplitKVStorage(args.slots, short, short_shape, arena_shape, args.long_slot_count,
                                    model.dtype, model.device, dense=(args.kv_overflow == "dense"))
                if args.prefill_policy != "arena_uniform" and path.window_elements[0][1] > kv.overflow[0].numel():
                    raise ValueError("Overflow layers must fit the largest long-context expert workspace")
                row["long_kv_home_layers"] = kv.long_view.shape[1]
                row["long_kv_overflow_layers"] = kv.overflow.shape[1]
            row["durable_kv_bytes"] = kv.nbytes
        else:
            storage = torch.empty((args.slots, *arena_shape), device="cuda", dtype=model.dtype)
            row["durable_kv_bytes"] = storage.nbytes
        if args.shared_external_expert_scratch:
            needed = 0
            for size, shape_windows in windows.items():
                path.set_prefill_shape(size, shape_windows)
                if whole_kv:
                    available = kv.graph_storage(size, True)[0, 1:].numel()
                elif split_kv or extent_kv:
                    home, overflow = kv.graph_storage(size)
                    available = home[0, 1:].numel() if overflow is None else overflow[0].numel()
                else:
                    available = storage[0, 1:].numel()
                usable = (elements for _, elements in path.window_elements if elements <= available)
                needed = max(needed, path.low.external_elements, max(usable, default=0))
            path.shared_workspace = torch.empty(needed, dtype=model.dtype, device=model.device)
        row["shared_external_expert_scratch_bytes"] = (
            path.shared_workspace.nbytes if path.shared_workspace is not None else 0
        )
        decode_lane = 0 if args.admission_lane is None else 1 - args.admission_lane
        streams = [torch.cuda.Stream(priority=-1 if args.decode_priority and i == decode_lane else 0)
                   for i in range(args.lanes)]
        share_pools = args.per_slot_graphs or args.share_shape_pools
        shared_pools = [torch.cuda.graph_pool_handle() if share_pools else None for _ in streams]
        staging = [torch.empty(arena_shape[1:], device="cuda", dtype=model.dtype)
                   if args.mode == "one_layer_staging" else None for _ in streams]
        by_shape = {}
        if args.complete_queue:
            cases = ((lane, size, prompts[lengths.index(size)]) for lane in range(args.lanes) for size in windows)
        else:
            cases = zip((*range(args.slots), *victims), lengths, prompts, strict=True)
        for logical, (slot, size, prompt) in enumerate(cases):
            lane_index = slot % args.lanes
            if logical >= args.slots and args.admission_lane is not None:
                lane_index = args.admission_lane
            owner_index = slot if args.per_slot_graphs else lane_index
            if whole_kv and args.complete_queue and not args.queue_whole_spill:
                banks = (size > short,)
            else:
                banks = ((False, True) if size <= short else (True,)) if whole_kv else (None,)
            for bank in banks:
                key = owner_index, size, bank
                if key in by_shape:
                    continue
                if page_layers:
                    page_bank, destinations = kv.views[size]
                    table = torch.arange(kv.layers, device=model.device, dtype=torch.int32) * kv.layer_quanta[size]
                    host_table = torch.empty(kv.layers, dtype=torch.int32, pin_memory=True)
                    owner = PooledPrefill(page_bank, destinations, table, (), (), prompt.clone(), streams[lane_index],
                                          host_table=host_table)
                    by_shape[key] = owner, shared_pools[lane_index]
                    continue
                overflow, overflow_selector = None, None
                if whole_kv:
                    destinations = kv.graph_storage(size, bank)
                elif split_kv or extent_kv:
                    destinations, overflow = kv.graph_storage(size)
                    if overflow is not None:
                        overflow_selector = torch.zeros((), device="cuda", dtype=torch.int32)
                else:
                    destinations = storage[slot:slot + 1] if args.per_slot_graphs else storage[lane_index::args.lanes]
                owner = IndexedLane(destinations, prompt.clone(), torch.zeros((), device="cuda", dtype=torch.int32),
                                    staging[lane_index], streams[lane_index], overflow=overflow,
                                    overflow_slot=overflow_selector, extent_workspace=extent_kv)
                by_shape[key] = owner, shared_pools[lane_index]
        captures = sorted(by_shape.values(), key=lambda entry: -entry[0].prompt.shape[-1])
        if page_layers:
            row["kv_layer_index_table_bytes"] = sum(lane.table.nbytes for lane, _ in captures)

        def slot_owner(index, size, *, admission=False):
            owner = index if args.per_slot_graphs else index % args.lanes
            if admission and args.admission_lane is not None:
                owner = args.admission_lane
            bank = None
            if whole_kv:
                location = kv.locations[index]
                bank, local = location.wide, location.index
            elif page_layers:
                local = index
            elif extent_kv:
                local = kv.home_index(index)
            elif split_kv:
                local = index
            else:
                local = 0 if args.per_slot_graphs else index // args.lanes
            return by_shape[owner, size, bank][0], local

        row["attention_staging_bytes"] = sum(tensor.nbytes for tensor in staging if tensor is not None)

        stage = "warmup"
        for lane, _ in captures:
            size = lane.prompt.shape[-1]
            path.set_prefill_shape(size, windows[size])
            lane.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(lane.stream):
                for _ in range(3):
                    warm, logits = lane.prefill(model, path, args.prefill_policy)
                    output_shapes = logits.shape, warm.token.shape
                    del warm, logits
            lane.stream.synchronize()
            if args.match_static_output_copies:
                lane.first = torch.empty(output_shapes[0], device=lane.prompt.device, dtype=model.dtype)
                lane.token = torch.empty(output_shapes[1], device=lane.prompt.device, dtype=torch.int64)
                lane.stream.wait_stream(torch.cuda.current_stream())

        torch.cuda.empty_cache()
        row["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        row["post_warmup_reserved_bytes"] = torch.cuda.memory_reserved()
        row["post_warmup_allocated_bytes"] = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stage = "capture"
        build_seconds = 0.0
        row["graphs_captured"] = 0
        for lane, pool in captures:
            size = lane.prompt.shape[-1]
            path.set_prefill_shape(size, windows[size])
            lane.graph = torch.cuda.CUDAGraph()
            t0 = perf_counter()
            with torch.cuda.graph(lane.graph, stream=lane.stream, pool=pool):
                captured, logit = lane.prefill(model, path, args.prefill_policy)
                if args.match_static_output_copies:
                    lane.first.copy_(logit)
                    lane.token.copy_(captured.token)
                else:
                    lane.first, lane.token = logit, captured.token
                del captured, logit
            build_seconds += perf_counter() - t0
            row["graphs_captured"] += 1
        graphs = {lane.graph.pool(): lane.graph for lane, _ in captures}
        row["capture_build_ms"] = 1000 * build_seconds
        row["graph_pool_bytes"] = sum(pool_reserved(graph) for graph in graphs.values())
        row["graph_pools"] = len(graphs)
        row["kv_relocation_bytes"] = 0
        if args.complete_queue:
            mark_queue_phase("construction_end", args.phase_log)
            stage = "queue"
            path.use_prefill = False
            if args.queue_warmup:
                warmup_args = argparse.Namespace(**vars(args))
                if args.queue_warmup_all_ready:
                    warmup_args.queue_arrival_ms = None
                warmup = run_complete_queue(model, prompts, lengths, expected, kv, slot_owner, streams,
                                            warmup_args, "warmup_0")
                row["queue_warmup_width_counts"] = warmup["queue_decode_width_counts"]
            row.update(run_complete_queue(model, prompts, lengths, expected, kv, slot_owner, streams, args))
            row.update(cuda_memory())
            write_csv(args.output, [row])
            print(f"{row['model']}: fixed-output queue {row['status']}", flush=True)
            return

        stage = "prefill"
        main_stream = torch.cuda.current_stream()
        overflow_ids = [None] * args.slots
        if whole_kv:
            for i, size in enumerate(lengths[:args.slots]):
                location, relocation = kv.assign(i, size)
                if relocation is not None:
                    raise RuntimeError("Initial admission must use empty slabs")
                if not args.service_rate:
                    kv.view(size, location).fill_(float("nan"))
        elif split_kv:
            overflow_ids = [kv.graph_overflow_slot(i, kv.assign(i, size))
                            for i, size in enumerate(lengths[:args.slots])]
            if not args.service_rate:
                for i, size in enumerate(lengths[:args.slots]):
                    kv.poison(i, size, overflow_ids[i])
        else:
            if not args.service_rate:
                storage.fill_(float("nan"))
        main_stream.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        ready = [torch.cuda.Event(enable_timing=True) for _ in range(args.slots)]
        if args.first_prefill_alone:
            replay_mode = "front_then_overlap"
        else:
            replay_mode = "overlap_streams" if args.overlap_prefills else "serialized_streams"
        trace_label = f"kv-graph-prefill/{row['model']}/indexed_lane/{replay_mode}/{args.slots}/{args.offset}/0"
        with capture_range(args.profile_prefills), torch.cuda.nvtx.range(trace_label) if args.profile_prefills else nullcontext():
            t0 = perf_counter()
            start.record(main_stream)
            for stream in streams:
                stream.wait_event(start)
            retained = []
            for i, prompt in enumerate(prompts[:args.slots]):
                size = lengths[i]
                target, local_slot = slot_owner(i, size)
                if i > 0 and args.lanes > 1:
                    if args.first_prefill_alone:
                        target.stream.wait_event(ready[0])
                    elif not args.overlap_prefills:
                        target.stream.wait_event(ready[i - 1])
                tag = f"kv-indexed-lane/{i % args.lanes}/{i}"
                with torch.cuda.nvtx.range(tag) if args.profile_prefills else nullcontext():
                    retained.append(target.replay(local_slot, prompt, size, overflow_ids[i]))
                ready[i].record(target.stream)
            for event in ready:
                main_stream.wait_event(event)
            main_stream.synchronize()
            row["prefill_wall_ms"] = 1000 * (perf_counter() - t0)
        ready_ms = [start.elapsed_time(event) for event in ready]
        row["slot_prefill_ready_ms"] = "|".join(map(str, ready_ms))
        row["first_prefill_ready_ms"] = min(ready_ms)
        row["slot_zero_ready_ms"] = ready_ms[0]
        row["all_prefill_gpu_ms"] = max(ready_ms)
        stage = "initial_verification"
        if not args.service_rate:
            row["prefixes_exact"] = sum(prefix_digest(state, out) == expected[i][0]
                                         for i, (out, state) in enumerate(retained))
        stage = "first_decode"
        path.use_prefill = False
        decode_stream = streams[decode_lane] if args.decode_on_prefill_stream else main_stream
        row["before_decode_reserved_bytes"] = torch.cuda.memory_reserved()
        row["before_decode_allocated_bytes"] = torch.cuda.memory_allocated()
        row["first_decode_completed_calls"] = 0
        requests = list(range(args.slots))
        history = [[] for _ in range(count)]
        replacement_times = []
        arrival_groups, prefill_times, survivor_times = [], [], []
        arrival_overflow_slots = []
        relocations, relocate_times, relocate_gpu_times = [], [], []
        admission_times = []
        replacement_matches = 0
        prefix_matches = 0
        unchanged = True
        service_start = perf_counter()
        for wave, victim in enumerate(victims):
            stage = "first_decode" if wave == 0 else "decode_between_replacements"
            with torch.cuda.stream(decode_stream):
                for _ in range(args.cut):
                    for logical, (_, state) in zip(requests, retained, strict=True):
                        if args.service_rate:
                            advance(model, state)
                        else:
                            history[logical].append(decode_step(model, state))
                        if wave == 0:
                            row["first_decode_completed_calls"] += 1
            decode_stream.synchronize()
            if not args.service_rate:
                matches = sum(history[index] == expected[index][1][:len(history[index])] for index in requests)
                prefix_matches += matches
                if wave == 0:
                    row["initial_decode_exact"] = matches

            stage = "replacement"
            survivors = [(requests[i], first, state, state.cache.get_seq_length())
                         for i, (first, state) in enumerate(retained) if i != victim]
            if not args.service_rate:
                survivor_digests = survivor_signature(survivors, allow_append=extra_decode)
            arriving = args.slots + wave
            size = lengths[arriving]
            begin_admission = perf_counter()
            profile = args.nsight and wave == args.nsight_wave
            relocation = None
            if split_kv or whole_kv:
                try:
                    if whole_kv:
                        location, relocation = kv.assign(victim, size)
                    else:
                        overflow_ids[victim] = kv.graph_overflow_slot(victim, kv.assign(victim, size))
                except OverflowCapacityError:
                    if not args.service_rate:
                        row["rejected_admission_continuations_exact"] = verify_continuations(
                            model, retained, requests, history, expected, args.steps, decode_stream,
                        )
                    raise
            target, local_slot = slot_owner(victim, size, admission=True)
            target.stream.wait_stream(decode_stream)
            with torch.cuda.stream(target.stream):
                if relocation is not None:
                    moved, source, destination = relocation
                    _, incumbent = retained[moved]
                    written = incumbent.cache.get_seq_length()
                    orig = kv.view(short, source)
                    dest = kv.view(short, destination)
                    if args.copy_whole_kv:
                        copy_from, copy_to = orig, dest
                    else:
                        copy_from, copy_to = orig[..., :written, :], dest[..., :written, :]
                    tick = perf_counter()
                    copy_start = torch.cuda.Event(enable_timing=True)
                    copy_end = torch.cuda.Event(enable_timing=True)
                    trace_copy = profile and args.nsight_relocation
                    label = f"kv-indexed-relocation/{row['model']}/{wave}"
                    with capture_range(trace_copy), torch.cuda.nvtx.range(label) if trace_copy else nullcontext():
                        copy_start.record()
                        copy_to.copy_(copy_from)
                        copy_end.record()
                        incumbent.cache = bind_cache(dest, written)
                        target.stream.synchronize()
                    relocate_times.append(1000 * (perf_counter() - tick))
                    relocate_gpu_times.append(copy_start.elapsed_time(copy_end))
                    relocations.append(copy_from.nbytes)
                else:
                    relocations.append(0)
                    relocate_times.append(0)
                    relocate_gpu_times.append(0)
                    if profile and args.nsight_relocation:
                        raise ValueError("The selected wave does not relocate an existing request")
                if not args.service_rate:
                    if whole_kv:
                        kv.view(size, location).fill_(float("nan"))
                    elif split_kv:
                        kv.poison(victim, size, overflow_ids[victim])
                    else:
                        storage[victim].fill_(float("nan"))
            arrival_overflow_slots.append(overflow_ids[victim])
            if not args.service_rate:
                target.stream.synchronize()
            label = (f"kv-indexed-arrival/{row['model']}/{args.survivor_decode}/{wave}" if extra_decode else
                     f"kv-expert-scratch/{row['model']}/{args.mode}/{args.prefill_policy}")
            profile = profile and not args.nsight_relocation
            with capture_range(profile), torch.cuda.nvtx.range(label) if profile else nullcontext():
                if extra_decode:
                    lane_index = victim % args.lanes if args.admission_lane is None else args.admission_lane
                    peer = streams[1 - lane_index]
                    active = [(index, state) for index, _, state, _ in survivors]
                    arrival, outputs, group, prefill_ms, decode_ms = replay_with_decode(
                        model, target, local_slot, prompts[arriving], size, peer, active,
                        order=args.survivor_decode, lead_count=args.decode_lead_count,
                        overflow_index=overflow_ids[victim],
                    )
                    retained[victim] = arrival
                    arrival_groups.append(group)
                    prefill_times.append(prefill_ms)
                    survivor_times.append(decode_ms)
                else:
                    tick = perf_counter()
                    retained[victim] = target.replay(local_slot, prompts[arriving], size, overflow_ids[victim])
                    target.stream.synchronize()
                    replacement_times.append(1000 * (perf_counter() - tick))
            admission_times.append(1000 * (perf_counter() - begin_admission))
            if extra_decode:
                if not args.service_rate:
                    for index, token, logits in outputs:
                        history[index].append(digest((token, logits)))
                    del token, logits
                del outputs
            requests[victim] = arriving
            if not args.service_rate:
                stage = "replacement_verification"
                unchanged &= survivor_digests == survivor_signature(survivors, allow_append=extra_decode)
                out, state = retained[victim]
                replacement_matches += prefix_digest(state, out) == expected[arriving][0]

        elapsed = perf_counter() - service_start
        if extra_decode:
            row["arrival_group_each_ms"] = "|".join(map(str, arrival_groups))
            row["arrival_prefill_ready_each_ms"] = "|".join(map(str, prefill_times))
            row["survivor_first_ready_each_ms"] = "|".join(str(times[0]) for times in survivor_times)
            row["survivor_decode_ready_each_ms"] = "|".join(str(times[-1]) for times in survivor_times)
            row["survivor_all_ready_by_wave_ms"] = "|".join(",".join(map(str, times)) for times in survivor_times)
        else:
            row["replacement_wall_ms"] = median(replacement_times)
            row["replacement_wall_each_ms"] = "|".join(map(str, replacement_times))
        row["kv_relocation_bytes"] = sum(relocations)
        row["kv_relocation_each_bytes"] = "|".join(map(str, relocations))
        row["kv_relocation_wall_each_ms"] = "|".join(map(str, relocate_times))
        row["kv_relocation_gpu_each_ms"] = "|".join(map(str, relocate_gpu_times))
        row["arrival_preparation_and_group_each_ms"] = "|".join(map(str, admission_times))
        if split_kv:
            row["arrival_overflow_slots"] = "|".join("-" if slot is None else str(slot) for slot in arrival_overflow_slots)
        if args.service_rate:
            decode_tokens = len(victims) * (args.cut * args.slots + extra_decode * (args.slots - 1))
            prefill_tokens = sum(lengths[args.slots:])
            row.update({"service_wall_ms": elapsed * 1000, "service_decoded_tokens": decode_tokens,
                        "service_prefill_tokens": prefill_tokens, "service_requests_per_s": len(victims) / elapsed,
                        "service_prefill_tokens_per_s": prefill_tokens / elapsed,
                        "service_decoded_tokens_per_s": decode_tokens / elapsed, "status": "timed"})
        else:
            row["decode_round_prefix_matches"] = prefix_matches
            row["live_kv_unchanged"] = unchanged
            row["replacement_prefix_exact"] = replacement_matches == len(victims)
            row["replacement_prefix_matches"] = replacement_matches
            stage = "continuations"
            exact = verify_continuations(model, retained, requests, history, expected, args.steps, decode_stream)
            row["continuations_exact"] = exact
            row["status"] = ("ok" if row["prefixes_exact"] == exact == args.slots
                             and prefix_matches == args.slots * len(victims)
                             and row["replacement_prefix_exact"] and unchanged else "mismatch")
    except OverflowCapacityError:
        row["status"] = f"overflow_capacity_{stage}"
    except torch.OutOfMemoryError as error:
        row["status"] = f"oom_{stage}"
        row["oom_allocation_detail"] = str(error).split(". GPU", 1)[0]
        print(f"{args.model.name}: {row['status']}: {error}", flush=True)
    row.update(cuda_memory())
    write_csv(args.output, [row])
    print(f"{row.get('model')}: {args.mode}, {row['status']}", flush=True)


if __name__ == "__main__":
    main()
