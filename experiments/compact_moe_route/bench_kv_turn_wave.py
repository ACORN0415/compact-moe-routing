"""Serve two cached continuations alongside independent resident decode requests."""

import argparse
from dataclasses import dataclass
from itertools import accumulate, zip_longest
import json
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter, sleep

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache
from experiments.compact_moe_route.bench_kv_suffix_reuse import (
    SuffixBank, SuffixExperts, TAIL_SENTINEL, plan_suffix, restore_prefix, snapshot_prefix,
)
from experiments.compact_moe_route.bench_kv_turn_chunk_reuse import Chunk, incumbent_fixture
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.kv_commit import COMMIT_MODES, commit_prompt_kv
from experiments.compact_moe_route.queue_host_delivery import QueueHostDelivery
from experiments.compact_moe_route.workspace_output import workspace_sizes


STEPS = 5
SCHEDULES = ("drain_decode_first", "ready_first", "boundary", "overlap", "paired_overlap")
PEER = ("peer_final", "peer_external")
POLICIES = ("external", "chunk_local", "future_tokens", *PEER)


@dataclass(frozen=True)
class Launch:
    graph: torch.cuda.CUDAGraph
    outputs: tuple


class PeerSuffixBank(SuffixBank):
    """Lend only the other admitted request's still-unwritten suffix on the prefill lane."""

    def __init__(self, owner, prefix, suffix, peer, peer_prefix, peer_tail, page_elements):
        super().__init__(owner, prefix, suffix, 0)
        if (owner.untyped_storage().data_ptr() == peer.untyped_storage().data_ptr()
                or owner.shape[:-2] != peer.shape[:-2] or owner.shape[-1] != peer.shape[-1]
                or owner.device != peer.device or owner.dtype != peer.dtype or not peer.is_contiguous()
                or min(peer_prefix, peer_tail) < 1 or peer_prefix + peer_tail > peer.shape[-2]
                or not 0 <= page_elements <= peer_tail * self.head_dim):
            raise ValueError("Peer scratch requires a disjoint reserved suffix with the same KV geometry")
        start = peer_prefix * self.head_dim
        self.pages = peer.view(-1, peer.shape[-2] * self.head_dim)[:, start:start + page_elements]
        self.page_elements, self.page_stride = page_elements, self.pages.stride(0)
        self.ids = torch.arange(self.pages.shape[0] if page_elements else 0, device=owner.device, dtype=torch.int32)

    def future(self, index, count):
        if (self.visible != index + 1 or torch.cuda.current_stream(self.backing.device) != self.stream
                or not 0 <= count <= self.ids.numel()):
            raise ValueError("The peer suffix can only be borrowed by its captured prefill lane")
        return self.ids[:count]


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


def schedule_order(schedule, counts, request_order):
    first, second = [tuple(f"append_{request}_{i}" for i in range(counts[request])) for request in request_order]
    decode = tuple(f"decode_{step}" for step in range(1, STEPS))
    if schedule == "drain_decode_first":
        return decode + first + second
    if schedule == "ready_first":
        return decode[:1] + first + decode[1:2] + second + decode[2:]
    if schedule == "overlap":
        return first + decode + second
    if schedule == "paired_overlap":
        return tuple(name for pair in zip_longest(first + second, decode) for name in pair if name is not None)
    return (first[0], decode[0], *first[1:], decode[1], second[0], decode[2], *second[1:], decode[3])


def replay_dependencies(schedule, names, *, prefill_barriers=None, decode_barriers=None):
    if schedule == "overlap":
        return {}
    if schedule != "paired_overlap":
        return dict(zip(names[1:], names[:-1], strict=True))
    append = [name for name in names if name.startswith("append_")]
    decode = [name for name in names if name.startswith("decode_")]
    # Stage 1 starts without a barrier. Each later barrier waits for the
    # opposite lane's preceding stage. Intra-lane dependencies are stream FIFO.
    prefill_pairs = tuple(zip(append[1:], decode))
    decode_pairs = tuple(zip(decode[1:], append))
    selected = {}
    for pairs, barriers in ((prefill_pairs, prefill_barriers), (decode_pairs, decode_barriers)):
        indices = range(2, len(pairs) + 2) if barriers is None else barriers
        for stage in indices:
            if not 2 <= stage <= len(pairs) + 1:
                raise ValueError(f"Stage {stage} has no preceding stage on the opposite lane")
            name, other = pairs[stage - 2]
            selected[name] = other
    return selected


def replay_wave(schedule, append, decode, prefill_stream, decode_stream, participants, delay_ms,
                counts, request_order, *, profile_label=None, verify_peer=None, prefill_barriers=None,
                decode_barriers=None):
    names = schedule_order(schedule, counts, request_order)
    dependencies = replay_dependencies(schedule, names, prefill_barriers=prefill_barriers,
                                       decode_barriers=decode_barriers)
    append_names = tuple(f"append_{request}_{i}" for request, chunks in enumerate(counts) for i in range(chunks))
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
        release_b_submit_ms = None
        for name in names:
            if name == "append_1_0":
                if verify_peer is not None:
                    times[f"append_0_{counts[0] - 1}"].synchronize()
                    verify_peer()
                remaining = begin + arrivals[1] - perf_counter()
                if remaining > 0:
                    sleep(remaining)
                release_b_submit_ms = (perf_counter() - begin) * 1000
            launch(name, times.get(dependencies.get(name)))
        final_append = f"append_{request_order[1]}_{counts[request_order[1]] - 1}"
        join.wait_event(times[final_append])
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
    parser.add_argument("--peer-chunks", type=int, nargs="+", help="Allow a shorter or longer second continuation")
    parser.add_argument("--append-order", choices=("first_then_second", "second_then_first"),
                        default="first_then_second")
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--incumbent-prefixes", type=int, nargs="+", required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--panel-cols", type=int, choices=(128, 256, 512, 1024, 2048), default=256)
    parser.add_argument("--scratch-mib", type=float, required=True)
    parser.add_argument("--native-cap-mib", type=int)
    parser.add_argument("--second-arrival-ms", type=float, default=8)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--intermediate-commit", choices=COMMIT_MODES, default="full")
    parser.add_argument("--stable-tiled-route", action="store_true")
    parser.add_argument("--schedule", choices=SCHEDULES, required=True)
    parser.add_argument("--prefill-barriers", type=int, nargs="*",
                        help="One-based prefill stages that wait for the previous decode stage")
    parser.add_argument("--decode-barriers", type=int, nargs="*",
                        help="One-based decode stages after the prelude that wait for the previous prefill stage")
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    count = len(args.incumbent_prefixes)
    sizes = (args.chunks, args.peer_chunks or args.chunks)
    counts = tuple(map(len, sizes))
    request_order = (0, 1) if args.append_order == "first_then_second" else (1, 0)
    barrier_options = {"prefill_barriers": args.prefill_barriers, "decode_barriers": args.decode_barriers}
    if args.schedule != "paired_overlap" and any(value is not None for value in barrier_options.values()):
        parser.error("Selective stage barriers use the paired_overlap launch order")
    if (any(n not in (1, 2) for n in counts) or not 2 <= count <= 8
            or min(args.prefix, args.repeats, *sizes[0], *sizes[1], *args.incumbent_prefixes) < 1
            or args.second_arrival_ms < 0 or (args.policy == "future_tokens"
                                             or args.intermediate_commit != "full") and max(counts) != 2):
        parser.error("Use one or two positive chunks and two to eight positive incumbent prefixes")
    if (args.policy in PEER or request_order == (1, 0)) and args.second_arrival_ms != 0:
        parser.error("The two continuations must already be admitted")
    if args.policy in PEER and (request_order != (0, 1) or counts[0] != 2):
        parser.error("A peer loan requires two first-turn chunks before the peer writes")
    try:
        dependencies = replay_dependencies(args.schedule, schedule_order(args.schedule, counts, request_order),
                                           **barrier_options)
    except ValueError as error:
        parser.error(str(error))
    ends = tuple(args.prefix + sum(chunks) for chunks in sizes)
    fixtures_size = sum(ends) + sum(args.incumbent_prefixes)
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < fixtures_size:
        parser.error("Provide disjoint wave fixtures")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + fixtures_size)
    cfg = model.config
    if max(*ends, max(args.incumbent_prefixes) + STEPS) > cfg.max_position_embeddings:
        parser.error("The wave must fit the model context")
    layers, heads = cfg.num_hidden_layers, cfg.num_key_value_heads
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    panel = min(args.panel_cols, cfg.hidden_size)
    elements = int(args.scratch_mib * 2**19)

    def allocate(capacity):
        return torch.empty((layers, 2, 1, heads, capacity, dim), dtype=model.dtype, device=model.device)

    backing = [allocate(end + 2) for end in ends]
    incumbents = [allocate(length + STEPS + 2) for length in args.incumbent_prefixes]
    fields = [SuffixBank(bank, args.prefix, end - args.prefix, 0) for bank, end in zip(backing, ends, strict=True)]
    incumbent_fields = [SuffixBank(bank, length, STEPS, 0)
                        for bank, length in zip(incumbents, args.incumbent_prefixes, strict=True)]
    chunks, owners = [], []
    peer_window = None
    peer_tail = sum(sizes[1])
    use_lookahead = args.policy in ("future_tokens", *PEER)
    for owner, (bank, sizes_for_request, end) in enumerate(zip(backing, sizes, ends, strict=True)):
        for start, size in zip(accumulate((args.prefix, *sizes_for_request)), sizes_for_request):
            peer_loan = args.policy in PEER and owner == 0 and start + size == end
            future = peer_tail if peer_loan else end - start - size if use_lookahead else 0
            shape = (size, layers, heads, dim, cfg.intermediate_size, cfg.num_experts_per_tok, panel, elements)
            plan, fallback, page = plan_suffix(*shape, future_tokens=future)
            if peer_loan:
                own_plan, own_fallback, own_page = plan_suffix(*shape)
                if not (all(a.tokens >= b.tokens for a, b in zip(plan, own_plan, strict=True))
                        and any(a.tokens > b.tokens for a, b in zip(plan, own_plan, strict=True))):
                    peer_loan = False
                    future = 0
                    plan, fallback, page = own_plan, own_fallback, own_page
            if peer_loan and args.policy == "peer_final":
                allocation = PeerSuffixBank(bank, start, size, backing[1], args.prefix, peer_tail, page)
            else:
                allocation = SuffixBank(bank, start, size, page if not peer_loan else 0,
                                        future_tokens=future if not peer_loan else 0)
            if peer_loan:
                peer_window = len(chunks)
            chunks.append(Chunk(allocation, plan, fallback))
            owners.append(owner)
    first = chunks[0]
    if args.policy == "peer_external" and peer_window is not None:
        elements = max(elements, max(sum(workspace_sizes(window.tokens, cfg.num_experts_per_tok,
                                                            cfg.intermediate_size, panel))
                                     for window in chunks[peer_window].plan))
    path = SuffixExperts(model, first.bank, first.plan, first.fallback, args.block_m, panel, elements)
    path.stable_tiled_route = args.stable_tiled_route
    group = LayerwiseDecoder(model, args.block_m)
    fixtures = []
    for offset in args.offsets:
        starts = (offset, offset + ends[0])
        prefix = [snapshot_prefix(model, prompt_batch(tokens, start, args.prefix, 1)) for start in starts]
        prompts = [prompt_batch(tokens, starts[owner] + chunk.bank.prefix, chunk.bank.suffix, 1).cpu()
                   for owner, chunk in zip(owners, chunks, strict=True)]
        inc = [incumbent_fixture(model, prompt_batch(tokens, start, length, 1))
               for start, length in zip(accumulate((offset + sum(ends), *args.incumbent_prefixes)),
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
        if workspace and args.policy == "peer_external" and index == peer_window:
            path.policy = "external_same_chunks"
        cache = bank.start() if workspace else bind_cache(bank.backing, bank.prefix)
        if chunk.end != ends[owners[index]]:
            commit_prompt_kv(model, prompt, cache, args.intermediate_commit if workspace else "full")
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

    def committed_prefix(index):
        owner, chunk = owners[index], chunks[index]
        assert (chunk.bank.backing[..., ends[owner]:, :] == TAIL_SENTINEL).all().item()
        return digest((chunk.bank.backing[..., :chunk.end, :],))

    intermediate = {index for index, chunk in enumerate(chunks) if chunk.end != ends[owners[index]]}
    references, prefix_references = [], []
    for address in (0, 1):
        restore(address)
        a, prefixes = [], {}
        for index in range(len(chunks)):
            a.append(append_call(index, False))
            if index in intermediate:
                prefixes[index] = committed_prefix(index)
        d = [decode_call(step, False) for step in range(STEPS)]
        references.append(signature(a, d))
        prefix_references.append(prefixes)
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
    append_indices = [i for req in request_order for i, owner in enumerate(owners) if req == owner]
    staged = capture_lane(prefill_stream, [lambda i=i: append_call(i, True) for i in append_indices])
    a = [stage for _, stage in sorted(zip(append_indices, staged, strict=True))]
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
        if intermediate:
            restore(address)
            for index in append_indices:
                prefill_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(prefill_stream):
                    a[index].graph.replay()
                prefill_stream.synchronize()
                if index in intermediate:
                    assert committed_prefix(index) == prefix_references[address][index]
        restore(address)
        peer_prefix = digest((backing[1][..., :args.prefix, :],))

        def verify_peer():
            storage = backing[1]
            assert digest((storage[..., :args.prefix, :],)) == peer_prefix
            assert (storage[..., ends[1]:, :] == TAIL_SENTINEL).all().item()
            aperture = storage.view(-1, storage.shape[-2] * dim)[:, args.prefix * dim:ends[1] * dim]
            if args.policy == "peer_final" and peer_window is not None:
                stage = chunks[peer_window]
                page = stage.bank.pages.shape[1]
                pages = max(window.pages for window in stage.plan)
                assert torch.isnan(aperture[:pages, page:]).all().item()
                assert torch.isnan(aperture[pages:]).all().item()
                if pages:
                    assert not torch.isnan(aperture[:pages, :page]).all().item()
            else:
                assert torch.isnan(aperture).all().item()

        ids, _ = replay_wave(args.schedule, a, d, prefill_stream, decode_stream, count, args.second_arrival_ms,
                             counts, request_order, verify_peer=verify_peer if request_order == (0, 1) else None,
                             **barrier_options)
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
                                          args.second_arrival_ms, counts, request_order, **barrier_options)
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
                        args.second_arrival_ms, counts, request_order, profile_label=label, **barrier_options)
    def two_fixture_median(value):
        return sum(median(value(run) for run in all_timing if run["address"] == group) for group in (0, 1)) / 2

    final_chunk = chunks[counts[0] - 1]
    final_plan = ([final_chunk.fallback] * layers if args.policy == "external" else final_chunk.plan)
    write_csv(args.output, [{
        "model": cfg.model_type, "append_order": args.append_order, "peer_loan_active": peer_window is not None, "schedule": args.schedule, "policy": args.policy,
        "intermediate_commit": args.intermediate_commit, "exact_intermediate_prefix_checks": 3 * len(intermediate),
        "stable_tiled_route": args.stable_tiled_route,
        "prefix": args.prefix, "chunks": "|".join(map(str, sizes[0])), "peer_chunks": "|".join(map(str, sizes[1])),
        "stage_dependencies": json.dumps(dependencies),
        "peer_suffix_bytes": layers * 2 * heads * peer_tail * dim * backing[1].element_size(),
        "first_turn_final_windows": "|".join(str(window.tokens) for window in final_plan),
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
