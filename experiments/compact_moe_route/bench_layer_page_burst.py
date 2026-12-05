"""Compare two simultaneous arrivals with a resident decoding request."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from math import lcm, prod
from os import environ
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import torch
import triton

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_indexed import mark_queue_phase, prefix_digest
from experiments.compact_moe_route.bench_layer_page_flow import GroupedPrefill, capture_grouped, replay_with_group_limit
from experiments.compact_moe_route.bench_layer_pages import LayerPageExperts, PagedPrefill, WINDOWS, capture, finish
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_workspace import advance


POLICIES = ("paged", "contiguous_lease", "external_separate", "external_shared", "external_transient")


@dataclass
class Burst:
    states: list
    older_outputs: list | None
    older_ms: tuple
    arrival_ms: tuple
    wall_ms: float
    host_ms: tuple = ()
    host_tokens: tuple = ()


class HostDelivery:
    """Read completed token copies without placing a wait on any GPU stream."""

    def __init__(self, steps, arrivals):
        count = steps + arrivals
        self.steps = steps
        self.values = torch.empty(count, dtype=torch.int64, pin_memory=True)
        self.events = [None] * count
        self.timestamps = [None] * count
        self.tokens = [None] * count
        self.closed = Event()
        self.started = Event()
        self.thread = Thread(target=self.observe)

    def __enter__(self):
        self.thread.start()
        self.started.wait()
        return self

    def __exit__(self, exc_type, _value, _traceback):
        if exc_type is not None:
            self.closed.set()
        self.thread.join()

    def publish(self, index, token, event):
        self.values[index:index + 1].copy_(token.flatten(), non_blocking=True)
        event.record()
        self.events[index] = event

    def observe(self):
        self.started.set()
        incumbent = 0
        pending = list(range(self.steps, len(self.events)))
        while (incumbent < self.steps or pending) and not self.closed.is_set():
            while incumbent < self.steps and self.deliver_if_ready(incumbent):
                incumbent += 1
            pending = [index for index in pending if not self.deliver_if_ready(index)]
            if incumbent < self.steps or pending:
                self.closed.wait(0.0001)

    def deliver_if_ready(self, index):
        event = self.events[index]
        if event is None or not event.query():
            return False
        self.tokens[index] = self.values[index].item()
        self.timestamps[index] = perf_counter()
        return True


def submit_decode(model, incumbent, events, outputs, delivery=None, start_index=0, lead_gate=None):
    for index, event in enumerate(events, start_index):
        logits = advance(model, incumbent)
        if lead_gate is not None:
            lead_gate.record()
        if delivery is None:
            event.record()
        else:
            delivery.publish(index, incumbent.token, event)
        if outputs is not None:
            outputs.append((incumbent.token, logits))


def replay_arrivals(lanes, memberships, prompts, incumbent, model, peer, order, *, steps, verify=False,
                    cpu_delivery=False, group_ahead=None, group_barrier=False):
    if group_ahead is not None:
        if cpu_delivery:
            raise ValueError("Grouped replay measures GPU events")
        return Burst(*replay_with_group_limit(lanes, memberships, prompts, incumbent, model, peer,
                                              steps=steps, ahead=group_ahead, barrier=group_barrier, verify=verify))
    main = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    decoded = tuple(torch.cuda.Event(enable_timing=True) for _ in range(steps))
    first_events = [torch.cuda.Event(enable_timing=True) for _ in lanes]
    outputs = [] if verify else None
    old_token = incumbent.token
    context = HostDelivery(steps, len(lanes)) if cpu_delivery else nullcontext()
    with context as delivery:
        begin = perf_counter()
        start.record()
        peer.wait_event(start)
        lead = order == "lead"
        tail = 1 if lead else 0
        gate = decoded[0]
        if lead:
            with torch.cuda.stream(peer):
                if cpu_delivery:
                    gate = torch.cuda.Event()
                submit_decode(model, incumbent, decoded[:1], outputs, delivery,
                              lead_gate=gate if cpu_delivery else None)
        states = []
        for index, (lane, slot, prompt, ready) in enumerate(zip(lanes, memberships, prompts, first_events, strict=True)):
            lane.stream.wait_event(gate if lead else start)
            states.append(lane.replay(slot, prompt, prompt.shape[-1]))
            if delivery is None:
                ready.record(lane.stream)
            else:
                with torch.cuda.stream(lane.stream):
                    delivery.publish(steps + index, states[-1][1].token, ready)
        with torch.cuda.stream(peer):
            submit_decode(model, incumbent, decoded[tail:], outputs, delivery, start_index=tail)
        for ready in (*first_events, decoded[-1]):
            main.wait_event(ready)
        main.synchronize()
    wall_ms = 1000 * (perf_counter() - begin)
    del old_token
    host_ms = () if delivery is None else tuple(1000 * (stamp - begin) for stamp in delivery.timestamps)
    host_tokens = () if delivery is None else tuple(delivery.tokens)
    return Burst(states, outputs, tuple(start.elapsed_time(event) for event in decoded),
                 tuple(start.elapsed_time(ready) for ready in first_events), wall_ms, host_ms, host_tokens)


def intervals(times):
    return [next_time - previous for previous, next_time in zip(times, times[1:])]


def replay_incumbent(lane, prompt, model, peer, tokens, steps):
    _, incumbent = lane.replay(0, prompt, tokens)
    lane.stream.synchronize()
    return replay_arrivals((), (), (), incumbent, model, peer, "overlap", steps=steps).older_ms


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--order", choices=("overlap", "lead"), default="overlap")
    parser.add_argument("--serial-arrivals", action="store_true", help="Reuse one prefill Graph for both arrivals")
    parser.add_argument("--decode-priority", action="store_true", help="Give the incumbent CUDA stream high priority")
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--window-limit", choices=WINDOWS, default=2048, type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=8, help="Number of reference decode steps per request")
    parser.add_argument("--incumbent-steps", type=int, default=1, help="Existing request steps in the timed burst")
    parser.add_argument("--cpu-delivery", action="store_true", help="Deliver token IDs to an in-process host reader")
    parser.add_argument("--layers-per-graph", type=int, choices=(2, 4, 8))
    parser.add_argument("--group-ahead", type=int, help="Number of prefill groups allowed ahead of decode events")
    parser.add_argument("--group-barrier", action="store_true", help="Also gate decode on the previous prefill groups")
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.cap_mib, args.repeats) < 1 or args.offset < 0:
        parser.error("Use a positive cap and number of repetitions with a valid offset")
    if args.nsight and args.repeats < 2:
        parser.error("Keep a separate unprofiled replay when collecting Nsight")
    if args.nsight and args.cpu_delivery:
        parser.error("Profile the GPU observation separately from host delivery")
    if not 1 <= args.incumbent_steps <= args.steps:
        parser.error("The timed decode must fit within the reference steps")
    grouped = args.layers_per_graph is not None
    if grouped and args.cpu_delivery:
        parser.error("Collect GPU event timing for the grouped prefill benchmark")
    if grouped and (args.serial_arrivals or args.policy == "external_shared" or args.order != "overlap"
                    or args.group_ahead is None or args.group_ahead < 1):
        parser.error("Grouped prefill requires two overlapping Graph lanes with a positive group limit")
    if not grouped and (args.group_ahead is not None or args.group_barrier):
        parser.error("Group limits and barriers require layered Graphs")
    tokens, steps, requests = 2048, args.steps, 3
    free, total = torch.cuda.mem_get_info()
    cap = args.cap_mib * 2**20
    if torch.cuda.get_allocator_backend() != "native" or cap + 512 * 2**20 > free:
        parser.error("Use the native CUDA allocator and free GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    row = {"policy": args.policy, "order": args.order, "offset": args.offset, "tokens": tokens,
           "steps": steps, "incumbent_steps": args.incumbent_steps,
           "cpu_delivery": args.cpu_delivery,
           "layers_per_graph": args.layers_per_graph, "group_ahead": args.group_ahead,
           "group_barrier": args.group_barrier,
           "cap_mib": args.cap_mib, "window_limit": args.window_limit,
           "block_m": args.block_m, "low_mib": args.low_mib, "panel_cols": 256,
           "decode_priority": args.decode_priority, "status": "starting"}
    phase_log = environ.get("MOE_PHASE_LOG")
    phase_log = Path(phase_log) if phase_log else None
    mark_queue_phase("construction_start", phase_log)
    stage = "model"
    try:
        model, token_ids = load_inputs(args.model, args.corpus, args.offset + requests * tokens)
        config = model.config
        row["model"] = config.model_type
        prompts = [prompt_batch(token_ids, args.offset + index * tokens, tokens, 1) for index in range(requests)]
        reference = json.loads(args.oracle.read_text())
        fingerprint = {"model": config.model_type, "offset": args.offset, "tokens": tokens, "steps": steps,
                       "block_m": args.block_m, "prompts": [digest((p,)) for p in prompts]}
        if any(reference[key] != value for key, value in fingerprint.items()):
            raise ValueError("The oracle must match all three prompts and model geometry")
        expected = reference["outputs"]
        heads = config.num_key_value_heads
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        shape = (2, 1, heads, tokens + steps, dim)
        layers = config.num_hidden_layers
        alignment = lcm(256, config.intermediate_size)
        page_elements = triton.cdiv(prod(shape), alignment) * alignment
        if grouped and triton.cdiv(layers, args.layers_per_graph) > args.incumbent_steps:
            parser.error("Decode must have at least one step per prefill group")
        stage = "storage"
        backing = torch.empty((requests * layers, page_elements), dtype=model.dtype, device=model.device)
        destinations = backing[:, :prod(shape)].unflatten(1, shape)
        row.update({"kv_backing_bytes": backing.nbytes, "page_bytes": page_elements * backing.element_size()})
        if args.policy == "external_transient":
            policy = "transient_external"
        elif args.policy.startswith("external"):
            policy = "matched_external"
        else:
            policy = args.policy
        windows = tuple(window for window in WINDOWS if window <= args.window_limit)
        path = LayerPageExperts(model, args.block_m, tokens, int(args.low_mib * 2**20), int(args.high_mib * 2**20),
                                256, windows, policy=policy, page_elements=page_elements)
        memberships = tuple(tuple(range(i, requests * layers, requests)) for i in range(requests))
        indices = tuple(torch.tensor(membership, device=model.device, dtype=torch.int32) for membership in memberships)
        prefill_graphs = 1 if args.serial_arrivals or args.policy == "external_shared" else 2
        lane_type = GroupedPrefill if grouped else PagedPrefill
        lanes = [lane_type(backing, destinations, indices[0].clone(), memberships, indices,
                           prompts[0].clone(), torch.cuda.Stream()) for _ in range(prefill_graphs)]
        peer = torch.cuda.Stream(priority=-1 if args.decode_priority else 0)
        external = []
        if policy == "matched_external":
            _, act, panel, _ = path.choose(layers - 1)
            external = [backing.new_empty(max(act + panel, path.low.external_elements)) for _ in lanes]
        row.update({"external_scratch_bytes": sum(buffer.nbytes for buffer in external),
                    "prefill_graphs": prefill_graphs,
                    "page_table_bytes": sum(t.nbytes for t in (*indices, *(lane.table for lane in lanes)))})
        stage = "capture"
        for i, lane in enumerate(lanes):
            path.shared_workspace = external[i] if external else None
            if grouped:
                capture_grouped(model, path, lane, args.layers_per_graph)
            else:
                capture(model, path, lane)
        row["graphs_per_prefill_lane"] = len(lanes[0].graphs) if grouped else 1
        row["layer_windows"] = "|".join(path.plans[layer].split(":", 1)[0] for layer in range(layers))
        row["layer_placements"] = "|".join(path.plans[layer].split(":", 1)[1] for layer in range(layers))
        arrival_lanes = lanes if prefill_graphs == 2 else [lanes[0], lanes[0]]
        path.use_prefill = False
        row["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        mark_queue_phase("construction_end", phase_log)
        torch.cuda.reset_peak_memory_stats()
        stage = "verify"
        permutations = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        expected_host = None
        expected_initial = None
        for permutation in permutations:
            older_first, incumbent = lanes[0].replay(permutation[0], prompts[0], tokens)
            lanes[0].stream.synchronize()
            if prefix_digest(incumbent, older_first) != expected[0][0]:
                raise AssertionError("The incumbent prefill differs from its eager oracle")
            if args.cpu_delivery and expected_initial is None:
                expected_initial = incumbent.token.item()
            burst = replay_arrivals(arrival_lanes, permutation[1:], prompts[1:], incumbent, model, peer, args.order,
                                    steps=args.incumbent_steps, verify=True, group_ahead=args.group_ahead,
                                    group_barrier=args.group_barrier)
            if any(prefix_digest(state, output) != expected[i][0]
                   for i, (output, state) in enumerate(burst.states, 1)):
                raise AssertionError("An admitted request differs from its eager oracle")
            if args.cpu_delivery and expected_host is None:
                expected_host = (
                    *(token.item() for token, _ in burst.older_outputs),
                    *(state.token.item() for _, state in burst.states),
                )
            with torch.cuda.stream(peer):
                history = [digest(output) for output in burst.older_outputs]
                exact = finish(model, older_first, incumbent, history, expected[0], steps)
                for i, (output, state) in enumerate(burst.states, 1):
                    exact &= finish(model, output, state, [], expected[i], steps)
            peer.synchronize()
            if not exact:
                raise AssertionError("Concurrent prefill changed a live request")
            del burst, incumbent, older_first, output, state, history
        row["exact_swaps"] = len(permutations)
        row["verify_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["before_replay_reserved_bytes"] = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        stage = "replay"
        measured = []
        decode_timelines = []
        alone_timelines = []
        host_timelines = []
        host_tokens = []
        for index in range(args.repeats):
            profile = args.nsight and index == 0
            measure_alone = not profile and args.incumbent_steps > 1
            alone_first = len(measured) % 2 == 0
            if measure_alone and alone_first:
                alone = replay_incumbent(lanes[0], prompts[0], model, peer, tokens, args.incumbent_steps)
            mark_queue_phase(f"timed_{index}_incumbent_start", phase_log)
            _, incumbent = lanes[0].replay(0, prompts[0], tokens)
            lanes[0].stream.synchronize()
            if args.cpu_delivery and incumbent.token.item() != expected_initial:
                raise AssertionError("The timed incumbent prompt differs from its verified token")
            mark_queue_phase(f"timed_{index}_incumbent_end", phase_log)
            label = f"kv-layer-page-burst/{row['model']}/{args.policy}/{args.order}/{args.offset}"
            mark_queue_phase(f"timed_{index}_start", phase_log)
            with capture_range(profile), torch.cuda.nvtx.range(label) if profile else nullcontext():
                burst = replay_arrivals(arrival_lanes, (1, 2), prompts[1:], incumbent, model, peer, args.order,
                                        steps=args.incumbent_steps, cpu_delivery=args.cpu_delivery,
                                        group_ahead=args.group_ahead, group_barrier=args.group_barrier)
            mark_queue_phase(f"timed_{index}_end", phase_log)
            if profile:
                row["profiled_group_ms"] = burst.wall_ms
            else:
                measured.append((burst.wall_ms, burst.older_ms[0], *burst.arrival_ms))
                decode_timelines.append(burst.older_ms)
                if args.cpu_delivery:
                    if burst.host_tokens != expected_host:
                        raise AssertionError("Host delivery differs from the verified burst")
                    if any(gap < 0 for gap in intervals(burst.host_ms[:args.incumbent_steps])):
                        raise AssertionError("Incumbent host delivery must preserve token order")
                    host_timelines.append(burst.host_ms)
                    host_tokens.append([(expected_initial, *burst.host_tokens[:args.incumbent_steps]),
                                        *((token,) for token in burst.host_tokens[args.incumbent_steps:])])
            del burst, incumbent
            if measure_alone:
                if not alone_first:
                    alone = replay_incumbent(lanes[0], prompts[0], model, peer, tokens, args.incumbent_steps)
                alone_timelines.append(alone)
        for label, samples in zip(("group_ms", "incumbent_decode_ms", "arrival_0_ms", "arrival_1_ms"), zip(*measured)):
            row[label] = median(samples)
            row[f"{label}_each"] = "|".join(map(str, samples))
        if alone_timelines:
            for label, timelines in (("incumbent", decode_timelines), ("alone", alone_timelines)):
                row[f"{label}_timeline_ms"] = "|".join(" ".join(map(str, timeline)) for timeline in timelines)
                row[f"{label}_last_ms"] = median(timeline[-1] for timeline in timelines)
                row[f"{label}_median_itl_ms"] = median(median(intervals(timeline)) for timeline in timelines)
                row[f"{label}_max_itl_ms"] = median(max(intervals(timeline)) for timeline in timelines)
                row[f"{label}_worst_wait_ms"] = median(max(timeline[0], *intervals(timeline)) for timeline in timelines)
        if host_timelines:
            row["host_token_timelines_ms"] = json.dumps(host_timelines)
            row["host_generated_token_ids"] = json.dumps(host_tokens)
        row["status"] = "ok"
    except torch.OutOfMemoryError:
        row["status"] = f"oom_{stage}"
    row.update(cuda_memory())
    write_csv(args.output, [row])
    print(row.get("model", args.model.name), args.policy, row["status"], flush=True)


if __name__ == "__main__":
    main()
