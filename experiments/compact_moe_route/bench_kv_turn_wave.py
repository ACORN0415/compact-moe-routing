"""Serve two cached continuations alongside independent resident decode requests."""

import argparse
from dataclasses import dataclass
from itertools import accumulate
import json
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter, sleep

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache
from experiments.compact_moe_route.bench_kv_suffix_reuse import (
    SuffixBank, SuffixExperts, plan_suffix, restore_prefix, snapshot_prefix,
)
from experiments.compact_moe_route.bench_kv_turn_chunk_reuse import Chunk, incumbent_fixture
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.queue_host_delivery import QueueHostDelivery


STEPS = 5
SCHEDULES = ("drain_decode_first", "ready_first", "boundary", "overlap")
POLICIES = ("external", "chunk_local", "future_tokens")


@dataclass(frozen=True)
class Launch:
    graph: torch.cuda.CUDAGraph
    outputs: tuple


class WaveDelivery(QueueHostDelivery):
    def __init__(self, participants, producer_streams):
        self.participants = participants
        self.prelude_complete = Event()
        super().__init__((STEPS,) * participants + (1, 1), producer_streams)

    def accept_reordered(self, packet):
        super().accept_reordered(packet)
        if len(packet.targets) == self.participants and packet.targets[0][1] == 0:
            self.prelude_complete.set()

    def await_packets(self, mailbox):
        try:
            super().await_packets(mailbox)
        finally:
            self.prelude_complete.set()

    def wait_prelude(self):
        self.prelude_complete.wait()
        if self.failure is not None:
            raise RuntimeError("Could not publish the incumbent prelude") from self.failure
        if not all(self.tokens[:self.participants]):
            raise RuntimeError("Incomplete incumbent prelude")


def capture_lane(stream, calls):
    pool = torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for call in calls:
            call()
    stream.synchronize()
    stages = []
    for call in calls:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, pool=pool):
            outputs = call()
        stages.append(Launch(graph, outputs))
    return stages


def schedule_order(schedule, chunks):
    prefill = tuple(f"append_{request}_{i}" for request in range(2) for i in range(chunks))
    decode = tuple(f"decode_{step}" for step in range(1, STEPS))
    if schedule == "drain_decode_first":
        return decode + prefill
    if schedule == "ready_first":
        return decode[:1] + prefill[:chunks] + decode[1:2] + prefill[chunks:] + decode[2:]
    if schedule == "overlap":
        # Start the first append before submitting high-priority decode work.
        return prefill[:chunks] + decode + prefill[chunks:]
    if chunks == 2:
        return tuple(name for stages in zip(prefill, decode, strict=True) for name in stages)
    return prefill[:1] + decode[:2] + prefill[1:] + decode[2:]


def replay_wave(schedule, append, decode, prefill_stream, decode_stream, participants, delay_ms, *, profile_label=None):
    names = schedule_order(schedule, len(append) // 2)
    append_names = tuple(f"append_{request}_{i}" for request in range(2) for i in range(len(append) // 2))
    job = dict(zip(append_names, append, strict=True))
    job.update({f"decode_{step}": stage for step, stage in enumerate(decode)})
    times = {name: torch.cuda.Event(enable_timing=True) for name in ("decode_0", *names)}
    arrivals = (0.0, delay_ms / 1000)
    join = torch.cuda.current_stream()

    def submit(name):
        if name.startswith("decode_"):
            return decode_stream, int(name.removeprefix("decode_"))
        return prefill_stream, None

    with WaveDelivery(participants, (prefill_stream, decode_stream)) as delivery:
        def launch(name, wait=None):
            stream, step = submit(name)
            stage = job[name]
            with torch.cuda.stream(stream):
                if wait is not None:
                    stream.wait_event(wait)
                if profile_label is None:
                    stage.graph.replay()
                else:
                    with torch.cuda.nvtx.range(f"{profile_label}/{name}"):
                        stage.graph.replay()
                times[name].record()
                if step is not None:
                    delivery.publish([(i, step, stage.outputs[2 * i + 1]) for i in range(participants)])
                elif stage.outputs:
                    index = int(name.split("_")[1])
                    delivery.publish([(participants + index, 0, stage.outputs[1])])

        decode_stream.wait_stream(join)
        launch("decode_0")
        delivery.wait_prelude()
        start = torch.cuda.Event(enable_timing=True)
        start.record(join)
        start.synchronize()
        begin = perf_counter()
        prefill_stream.wait_event(start)
        decode_stream.wait_event(start)
        last = start
        release_b_submit_ms = None
        for name in names:
            if name == "append_1_0":
                remaining = begin + arrivals[1] - perf_counter()
                if remaining > 0:
                    sleep(remaining)
                release_b_submit_ms = (perf_counter() - begin) * 1000
            launch(name, last if schedule != "overlap" else None)
            last = times[name]
        join.wait_event(times[append_names[-1]])
        join.wait_event(times[f"decode_{STEPS - 1}"])
        complete = torch.cuda.Event(enable_timing=True)
        complete.record(join)
        complete.synchronize()
        tokens, stamps = delivery.finish()

    gpu_ready = {name: start.elapsed_time(times[name]) for name in names}
    native_end = start.elapsed_time(complete)
    max_gaps = [max(b - a for a, b in zip(series, series[1:])) * 1000 for series in stamps[:participants]]
    ttft = [(stamps[participants + j][0] - begin - arrivals[j]) * 1000 for j in (0, 1)]
    measured_tokens = participants * (STEPS - 1) + 2
    host_end = (max(series[-1] for series in stamps) - begin) * 1000
    return tokens, {
        "gpu_ready_ms": gpu_ready, "wave_gpu_ms": native_end, "incumbent_max_gap_ms": max_gaps,
        "second_turn_enqueue_ms": release_b_submit_ms,
        "turn_cpu_ttft_ms": ttft, "output_tokens_per_s": measured_tokens / (host_end / 1000), "cpu_delivery_ms": [[(t - begin) * 1000 for t in series] for series in stamps],
        "wave_cpu_delivery_ms": host_end,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=int, default=2048)
    parser.add_argument("--chunks", type=int, nargs="+", default=(512, 512))
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--incumbent-prefixes", type=int, nargs="+", required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--panel-cols", type=int, choices=(128, 256, 512, 1024, 2048), default=256)
    parser.add_argument("--scratch-mib", type=float, required=True)
    parser.add_argument("--native-cap-mib", type=int)
    parser.add_argument("--second-arrival-ms", type=float, default=8)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--schedule", choices=SCHEDULES, required=True)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    count = len(args.incumbent_prefixes)
    if (len(args.chunks) not in (1, 2) or not 2 <= count <= 8
            or min(args.prefix, args.repeats, *args.chunks, *args.incumbent_prefixes) < 1
            or args.second_arrival_ms < 0 or args.policy == "future_tokens" and len(args.chunks) != 2):
        parser.error("Use one or two positive chunks and two to eight positive incumbent prefixes")
    end = args.prefix + sum(args.chunks)
    fixtures_size = 2 * end + sum(args.incumbent_prefixes)
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < fixtures_size:
        parser.error("Provide disjoint wave fixtures")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + fixtures_size)
    cfg = model.config
    if max(end, max(args.incumbent_prefixes) + STEPS) > cfg.max_position_embeddings:
        parser.error("The wave must fit the model context")
    layers, heads = cfg.num_hidden_layers, cfg.num_key_value_heads
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    panel = min(args.panel_cols, cfg.hidden_size)
    elements = int(args.scratch_mib * 2**19)

    def allocate(capacity):
        return torch.empty((layers, 2, 1, heads, capacity, dim), dtype=model.dtype, device=model.device)

    backing = [allocate(end + 2) for _ in range(2)]
    incumbents = [allocate(length + STEPS + 2) for length in args.incumbent_prefixes]
    fields = [SuffixBank(bank, args.prefix, end - args.prefix, 0) for bank in backing]
    incumbent_fields = [SuffixBank(bank, length, STEPS, 0)
                        for bank, length in zip(incumbents, args.incumbent_prefixes, strict=True)]
    chunks = []
    for bank in backing:
        for start, size in zip(accumulate((args.prefix, *args.chunks)), args.chunks):
            future = end - start - size if args.policy == "future_tokens" else 0
            plan, fallback, page = plan_suffix(size, layers, heads, dim, cfg.intermediate_size,
                                               cfg.num_experts_per_tok, panel, elements, future_tokens=future)
            chunks.append(Chunk(SuffixBank(bank, start, size, page, future_tokens=future), plan, fallback))
    first = chunks[0]
    path = SuffixExperts(model, first.bank, first.plan, first.fallback, args.block_m, panel, elements)
    group = LayerwiseDecoder(model, args.block_m)
    fixtures = []
    for offset in args.offsets:
        prefix = [snapshot_prefix(model, prompt_batch(tokens, offset + req * end, args.prefix, 1)) for req in range(2)]
        prompts = [prompt_batch(tokens, offset + (i // len(args.chunks)) * end + chunk.bank.prefix,
                                chunk.bank.suffix, 1).cpu() for i, chunk in enumerate(chunks)]
        inc = [incumbent_fixture(model, prompt_batch(tokens, start, length, 1))
               for start, length in zip(accumulate((offset + 2 * end, *args.incumbent_prefixes)),
                                        args.incumbent_prefixes)]
        fixtures.append((prefix, prompts, inc))
    inputs = [prompt.to(model.device) for prompt in fixtures[0][1]]
    seed = torch.empty((STEPS + 1, count, 1, 1), device=model.device, dtype=torch.int64)
    mode = "external_same_scratch" if args.policy == "external" else "borrow"

    def restore(address):
        prefix, prompts, inc = fixtures[address]
        for bank, saved in zip(fields, prefix, strict=True):
            restore_prefix(bank, saved)
        for slot, (bank, (saved, token)) in enumerate(zip(incumbent_fields, inc, strict=True)):
            restore_prefix(bank, saved)
            seed[0, slot].copy_(token)
        for prompt, saved in zip(inputs, prompts, strict=True):
            prompt.copy_(saved)

    def append_call(index, workspace):
        chunk, prompt = chunks[index], inputs[index]
        bank = chunk.bank
        path.bank, path.plan, path.fallback = bank, chunk.plan, chunk.fallback
        path.policy = mode if workspace else None
        cache = bank.start() if workspace else bind_cache(bank.backing, bank.prefix)
        if chunk.end != end:
            model.model(prompt, past_key_values=cache, use_cache=True)
            return ()
        state, logits = prefill(model, prompt, cache=cache)
        return logits, state.token

    def decode_call(step, grouped):
        path.policy = None
        states = [Cohort(seed[step, slot], bind_cache(bank, length + step))
                  for slot, (bank, length) in enumerate(zip(incumbents, args.incumbent_prefixes, strict=True))]
        if grouped:
            logits = group.advance_many(states, "direct_slots")
        else:
            decoded = [prefill(model, state.token, cache=state.cache) for state in states]
            states, logits = zip(*decoded, strict=True)
        for slot, state in enumerate(states):
            seed[step + 1, slot].copy_(state.token)
        return tuple(value for pair in zip(logits, (state.token for state in states), strict=True) for value in pair)

    def signature(append_outputs, decode_outputs):
        steps = [digest(output) for sequence in (append_outputs, decode_outputs) for output in sequence]
        return (*steps, *(digest((bank,)) for bank in (*backing, *incumbents)))

    references = []
    for address in (0, 1):
        restore(address)
        a = [append_call(index, False) for index in range(len(chunks))]
        d = [decode_call(step, False) for step in range(STEPS)]
        references.append(signature(a, d))
        del a, d
    restore(0)
    common = torch.cuda.memory_allocated()
    path.setup(mode)
    prefill_stream, decode_stream = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
    native_cap = None if args.native_cap_mib is None else args.native_cap_mib * 2**20
    total = torch.cuda.mem_get_info()[1]

    def apply_cap():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if native_cap is not None:
            if not 0 < native_cap <= total or torch.cuda.get_allocator_backend() != "native":
                raise ValueError("Choose a valid native CUDA reservation cap")
            if torch.cuda.memory_reserved() > native_cap:
                raise torch.OutOfMemoryError("Resident turn wave exceeds the native CUDA reservation cap")
            torch.cuda.set_per_process_memory_fraction(native_cap / total)

    if native_cap is not None:
        print("wave_cap_stage graph_construction", flush=True)
    apply_cap()
    torch.cuda.reset_peak_memory_stats()
    a = capture_lane(prefill_stream, [lambda i=i: append_call(i, True) for i in range(len(chunks))])
    d = capture_lane(decode_stream, [lambda step=step: decode_call(step, True) for step in range(STEPS)])
    construction = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
    if native_cap is not None:
        assert construction[1] <= native_cap
        torch.cuda.set_per_process_memory_fraction(1.0)
    all_timing = []
    replay_peak = (0, 0)
    for address in (0, 1, 0):
        if native_cap is not None:
            print("wave_cap_stage verification_outside_cap", flush=True)
        restore(address)
        ids, _ = replay_wave(args.schedule, a, d, prefill_stream, decode_stream, count, args.second_arrival_ms)
        actual = signature((stage.outputs for stage in a), (stage.outputs for stage in d))
        mismatches = [i for i, (x, y) in enumerate(zip(actual, references[address], strict=True)) if x != y]
        if mismatches:
            raise AssertionError(f"Wave input {address} differs at stage or KV signatures {mismatches}")
        expected_inc = seed[1:, :, 0, 0].T.cpu().tolist()
        expected_turns = [stage.outputs[-1].view(-1).cpu().tolist() for stage in a if stage.outputs]
        assert ids == expected_inc + expected_turns
        for _ in range(args.repeats):
            if native_cap is not None:
                print("wave_cap_stage fixture_restore_outside_cap", flush=True)
            restore(address)
            if native_cap is not None:
                print("wave_cap_stage timed_replay", flush=True)
            apply_cap()
            torch.cuda.reset_peak_memory_stats()
            new_ids, timing = replay_wave(args.schedule, a, d, prefill_stream, decode_stream, count,
                                          args.second_arrival_ms)
            assert new_ids == ids
            all_timing.append({"address": address, **timing})
            replay_peak = tuple(max(x, y) for x, y in zip(replay_peak,
                                (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()), strict=True))
            if native_cap is not None:
                assert replay_peak[1] <= native_cap
                torch.cuda.set_per_process_memory_fraction(1.0)
    if args.nsight:
        restore(1)
        if native_cap is not None:
            print("wave_cap_stage nsight_replay", flush=True)
        apply_cap()
        label = f"kv-turn-wave/{cfg.model_type}/{args.schedule}/{args.policy}/{args.offsets[1]}"
        with capture_range(True):
            replay_wave(args.schedule, a, d, prefill_stream, decode_stream, count,
                        args.second_arrival_ms, profile_label=label)
    def two_fixture_median(value):
        return sum(median(value(run) for run in all_timing if run["address"] == group) for group in (0, 1)) / 2

    write_csv(args.output, [{
        "model": cfg.model_type, "schedule": args.schedule, "policy": args.policy,
        "prefix": args.prefix, "chunks": "|".join(map(str, args.chunks)),
        "incumbent_prefixes": "|".join(map(str, args.incumbent_prefixes)), "decode_steps": STEPS,
        "offsets": "|".join(map(str, args.offsets)), "second_arrival_ms": args.second_arrival_ms,
        "block_m": args.block_m, "panel_cols": panel, "native_cap_bytes": native_cap,
        "external_scratch_bytes": path.external.nbytes, "common_bytes": common,
        "graph_peak_allocated_bytes": construction[0], "graph_peak_reserved_bytes": construction[1],
        "replay_peak_allocated_bytes": replay_peak[0], "replay_peak_reserved_bytes": replay_peak[1],
        "wave_cpu_delivery_ms": two_fixture_median(lambda r: r["wave_cpu_delivery_ms"]),
        "first_turn_cpu_ttft_ms": two_fixture_median(lambda r: r["turn_cpu_ttft_ms"][0]),
        "second_turn_cpu_ttft_ms": two_fixture_median(lambda r: r["turn_cpu_ttft_ms"][1]),
        "incumbent_worst_gap_ms": two_fixture_median(lambda r: max(r["incumbent_max_gap_ms"])),
        "output_tokens_per_s": two_fixture_median(lambda r: r["output_tokens_per_s"]),
        "exact_waves": 3, "profiled": args.nsight, "raw_timings": json.dumps(all_timing),
    }])


if __name__ == "__main__":
    main()
