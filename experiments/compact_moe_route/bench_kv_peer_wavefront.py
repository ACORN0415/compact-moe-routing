"""Run a peer's early layers while its later unwritten KV is on loan."""

import argparse
import json
from math import lcm
from pathlib import Path
from statistics import median

import torch

from experiments.compact_moe_route.bench_decode_workspace import decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step, prefill_digest
from experiments.compact_moe_route.bench_kv_suffix_reuse import (
    SuffixBank, SuffixExperts, TAIL_SENTINEL, Window, plan_suffix, restore_prefix, snapshot_prefix,
)
from experiments.compact_moe_route.bench_kv_turn_wave import capture_lane
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder, StepInputs
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.workspace_output import workspace_sizes


class LaterPeerPages(SuffixBank):
    """Use future columns of the peer's still-blocked layers."""

    def __init__(self, owner, prefix, length, peer, peer_prefix, peer_append, cut, page_elements):
        super().__init__(owner, prefix, length, 0)
        if (owner.untyped_storage().data_ptr() == peer.untyped_storage().data_ptr()
                or owner.shape[:-2] != peer.shape[:-2] or owner.shape[-1] != peer.shape[-1]
                or owner.dtype != peer.dtype or owner.device != peer.device or not peer.is_contiguous()
                or not 0 < cut < peer.shape[0] or min(peer_prefix, peer_append) < 1
                or peer_prefix + peer_append > peer.shape[-2]
                or not 0 < page_elements <= peer_append * self.head_dim):
            raise ValueError("Expected a disjoint peer suffix after the layer cut")
        start = peer_prefix * self.head_dim
        stride = peer.shape[-2] * self.head_dim
        self.pages = peer[cut:].view(-1, stride)[:, start:start + page_elements]
        self.page_elements, self.page_stride = page_elements, stride
        self.ids = torch.arange(self.pages.shape[0], device=peer.device, dtype=torch.int32)

    def future(self, index, count):
        self.check_loan(index)
        if not 0 <= count <= self.ids.numel():
            raise ValueError("The plan would extend beyond the peer suffix")
        return self.ids[:count]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, required=True)
    parser.add_argument("--prefixes", type=int, nargs=2, default=(2560, 2048))
    parser.add_argument("--suffixes", type=int, nargs=2, default=(512, 256))
    parser.add_argument("--cut", type=int, required=True)
    parser.add_argument("--panel-placement", choices=("peer", "external"), default="peer")
    parser.add_argument("--activation-placement", choices=("peer", "external"), default="peer")
    parser.add_argument("--shared-serial-pool", action="store_true")
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--scratch-mib", type=float, required=True)
    parser.add_argument("--policy", choices=("own", "peer", "external"), required=True)
    parser.add_argument("--order", choices=("unfenced", "split", "serial"), required=True)
    parser.add_argument("--native-cap-mib", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(*args.prefixes, *args.suffixes, args.repeats) < 1 or args.policy == "peer" and args.order == "unfenced":
        parser.error("Peer loans require a fence before the donor begins its remaining layers")
    if args.scratch_mib < 0 or (args.policy == "own" and args.scratch_mib == 0):
        parser.error("Scratch must be nonnegative and must support the own-KV fallback")
    external_parts = (args.activation_placement == "external", args.panel_placement == "external")
    if any(external_parts) and (args.policy != "peer" or all(external_parts)):
        parser.error("An operand placement applies to a peer loan of at least one operand")
    if args.shared_serial_pool and args.order != "serial":
        parser.error("One shared graph pool requires a single sequential replay stream")
    lengths = tuple(p + n for p, n in zip(args.prefixes, args.suffixes, strict=True))
    spans = sum(lengths)
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < spans:
        parser.error("Provide disjoint two-request fixtures")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + spans)
    cfg = model.config
    layers, heads = cfg.num_hidden_layers, cfg.num_key_value_heads
    if max(lengths) + 4 > cfg.max_position_embeddings or not 0 < args.cut < layers:
        parser.error("Use a proper layer cut and requests that fit the context")
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    panel = min(256, cfg.hidden_size)
    scratch = int(args.scratch_mib * 2**19)
    storage = [torch.empty((layers, 2, 1, heads, length + 4, dim), device=model.device, dtype=model.dtype)
               for length in lengths]
    regular = [SuffixBank(bank, prefix, suffix, 0) for bank, prefix, suffix in
               zip(storage, args.prefixes, args.suffixes, strict=True)]
    prefix_a, prefix_b = args.prefixes
    append_a, append_b = args.suffixes
    fallback = None
    if args.policy == "own":
        plan, fallback, page = plan_suffix(append_a, layers, heads, dim, cfg.intermediate_size,
                                           cfg.num_experts_per_tok, panel, scratch)
        bank = SuffixBank(storage[0], prefix_a, append_a, page)
    elif args.policy == "external":
        bank = regular[0]
        plan = [Window(append_a)] * layers
    else:
        alignment = lcm(cfg.intermediate_size, panel)
        page = append_b * dim // alignment * alignment
        a, b = workspace_sizes(append_a, cfg.num_experts_per_tok, cfg.intermediate_size, panel)
        if not page:
            parser.error("The peer's suffix cannot hold aligned FC1 and FC2 rows")
        if scratch < sum(size for size, ext in zip((a, b), external_parts, strict=True) if ext):
            parser.error("The external scratch must hold the complete external operand")
        activation_pages, panel_pages = (
            0 if ext else (size + page - 1) // page for size, ext in zip((a, b), external_parts, strict=True)
        )
        window = Window(append_a, activation_pages, panel_pages)
        if window.pages > (layers - args.cut) * 2 * heads:
            parser.error("The remaining peer layers cannot hold the planned operands")
        plan = [window] * layers
        bank = LaterPeerPages(storage[0], prefix_a, append_a, storage[1], prefix_b, append_b, args.cut, page)
    path = SuffixExperts(model, bank, plan, fallback, args.block_m, panel, scratch)
    decoder = LayerwiseDecoder(model, args.block_m)
    fixtures, prompts = [], []
    for offset in args.offsets:
        starts = (offset, offset + lengths[0])
        fixtures.append([snapshot_prefix(model, prompt_batch(tokens, start, prefix, 1))
                         for start, prefix in zip(starts, args.prefixes, strict=True)])
        prompts.append([prompt_batch(tokens, start + prefix, suffix, 1)
                        for start, prefix, suffix in zip(starts, args.prefixes, args.suffixes, strict=True)])
    inputs = [t.clone() for t in prompts[0]]
    hidden = torch.empty((1, append_b, cfg.hidden_size), dtype=model.dtype, device=model.device)
    early_context = None

    def restore(address):
        for target, fixture in zip(regular, fixtures[address], strict=True):
            restore_prefix(target, fixture)
        for target, fixture in zip(inputs, prompts[address], strict=True):
            target.copy_(fixture)

    def execute_a():
        path.policy = "external_same_chunks" if args.policy == "external" else "borrow"
        state, logits = prefill(model, inputs[0], cache=bank.start())
        return logits, state.token

    def b_layers(state, start, stop):
        for layer, block, weights in decoder.layers[start:stop]:
            residual, routed = decoder.route(layer, block, state)
            result = decode_expert(*routed, weights, args.block_m, "mixed", False)
            decoder.finish_layer(layer, state, residual, result)

    def b_early():
        nonlocal early_context
        cohort = Cohort(inputs[1], bind_cache(storage[1], prefix_b))
        state = decoder.inputs(cohort)
        b_layers(state, 0, args.cut)
        hidden.copy_(state.hidden)
        early_context = (state.position, state.mask, state.rotary)
        return ()

    def b_late():
        cohort = Cohort(inputs[1], bind_cache(storage[1], prefix_b))
        state = StepInputs(hidden, *early_context, cohort.cache)
        b_layers(state, args.cut, layers)
        logits = decoder.output(state, cohort, last_only=True)
        return logits, cohort.token

    def verify_outputs(outputs):
        path.policy = None
        result = []
        for current, length, (logits, token) in zip(storage, lengths, outputs, strict=True):
            assert (current[..., length:, :] == TAIL_SENTINEL).all().item()
            state = Cohort(token, bind_cache(current, length))
            result.append(prefill_digest(state, logits))
            result.extend(decode_step(model, state) for _ in range(4))
            result.append(prefill_digest(state, logits))
        return result

    references = []
    for address in (0, 1):
        restore(address)
        path.policy = None
        outputs = []
        for prompt, current, prefix in zip(inputs, storage, args.prefixes, strict=True):
            state, logits = prefill(model, prompt, cache=bind_cache(current, prefix))
            outputs.append((logits, state.token))
        peer_front = digest((storage[1][:args.cut, ..., :lengths[1], :],))
        references.append((verify_outputs(outputs), peer_front))
        del outputs
    restore(0)
    mode = "external_same_chunks" if args.policy == "external" else "borrow"
    stream_a = torch.cuda.Stream()
    stream_b = stream_a if args.shared_serial_pool else torch.cuda.Stream()
    native_cap = None if args.native_cap_mib is None else args.native_cap_mib * 2**20
    total = torch.cuda.mem_get_info()[1]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if native_cap is not None:
        if not 0 < native_cap <= total or torch.cuda.get_allocator_backend() != "native":
            raise ValueError("Use a valid native CUDA cap")
        print("wavefront_cap_begin graph_construction", flush=True)
        if torch.cuda.memory_reserved() > native_cap:
            raise torch.OutOfMemoryError("The resident requests exceed the specified cap")
        torch.cuda.set_per_process_memory_fraction(native_cap / total)
    torch.cuda.reset_peak_memory_stats()
    path.setup(mode)
    if args.shared_serial_pool:
        a_graph, early_graph, late_graph = capture_lane(stream_a, (execute_a, b_early, b_late))
    else:
        a_graph, = capture_lane(stream_a, (execute_a,))
        early_graph, late_graph = capture_lane(stream_b, (b_early, b_late))
    peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    if native_cap is not None:
        assert peak[1] <= native_cap
        torch.cuda.set_per_process_memory_fraction(1.0)
        print("wavefront_cap_end", flush=True)

    def replay(verify_midpoint=None, profile=False):
        start, ready_a, ready_b_front, start_b_tail, ready_b = (torch.cuda.Event(enable_timing=True) for _ in range(5))
        stream = torch.cuda.current_stream()
        start.record()

        def launch(graph, stage, event):
            if profile:
                label = f"kv-peer-wavefront/{cfg.model_type}/{args.policy}/{args.order}/{args.cut}/{args.offsets[1]}/{stage}"
                with torch.cuda.nvtx.range(label):
                    graph.replay()
            else:
                graph.replay()
            event.record()

        with torch.cuda.stream(stream_a):
            stream_a.wait_event(start)
            launch(a_graph.graph, "borrower", ready_a)
        with torch.cuda.stream(stream_b):
            stream_b.wait_event(start)
            if args.order == "serial":
                stream_b.wait_event(ready_a)
            launch(early_graph.graph, "peer_early", ready_b_front)
            if args.order == "split":
                stream_b.wait_event(ready_a)
            if verify_midpoint is not None:
                ready_a.synchronize()
                ready_b_front.synchronize()
                verify_midpoint()
            start_b_tail.record()
            launch(late_graph.graph, "peer_late", ready_b)
        stream.wait_event(ready_a)
        stream.wait_event(ready_b)
        stream.synchronize()
        elapsed = [start.elapsed_time(event) for event in (ready_a, ready_b_front, ready_b)]
        return [*elapsed, ready_b_front.elapsed_time(start_b_tail)]

    timings = ([], [])
    replay_reserved = replay_allocated = 0
    for address in (0, 1, 0):
        reference, peer_front = references[address]
        restore(address)

        def verify_midpoint():
            expected = fixtures[address][1]
            for layer, (key, value) in enumerate(expected):
                current = storage[1][layer, ..., :prefix_b, :]
                assert digest(tuple(current)) == digest((key, value))
            assert digest((storage[1][:args.cut, ..., :lengths[1], :],)) == peer_front
            assert (storage[1][..., lengths[1]:, :] == TAIL_SENTINEL).all().item()
            raw = storage[1][args.cut:].view(-1, (lengths[1] + 4) * dim)[:, prefix_b * dim:lengths[1] * dim]
            if args.policy == "peer":
                used = max(window.pages for window in plan)
                assert torch.isnan(raw[used:]).all().item()
                assert torch.isnan(raw[:used, page:]).all().item()
                assert not torch.isnan(raw[:used, :page]).all().item()
            else:
                assert torch.isnan(raw).all().item()

        replay(verify_midpoint)
        assert verify_outputs((a_graph.outputs, late_graph.outputs)) == reference
        # The diagnostic host waits must not mask races in the actual schedule.
        restore(address)
        replay()
        assert verify_outputs((a_graph.outputs, late_graph.outputs)) == reference
        restore(address)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if native_cap is not None:
            print("wavefront_cap_begin timed_replay", flush=True)
            if torch.cuda.memory_reserved() > native_cap:
                raise torch.OutOfMemoryError("The resident wavefront exceeds the replay cap")
            torch.cuda.set_per_process_memory_fraction(native_cap / total)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            timings[address].append(replay())
        replay_reserved = max(replay_reserved, torch.cuda.max_memory_reserved())
        replay_allocated = max(replay_allocated, torch.cuda.max_memory_allocated())
        if native_cap is not None:
            assert replay_reserved <= native_cap
            torch.cuda.set_per_process_memory_fraction(1.0)
            print("wavefront_cap_end", flush=True)
        assert verify_outputs((a_graph.outputs, late_graph.outputs)) == reference
    if args.nsight:
        restore(1)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if native_cap is not None:
            print("wavefront_cap_begin profile_replay", flush=True)
            if torch.cuda.memory_reserved() > native_cap:
                raise torch.OutOfMemoryError("The resident wavefront exceeds the profile cap")
            torch.cuda.set_per_process_memory_fraction(native_cap / total)
        torch.cuda.reset_peak_memory_stats()
        with capture_range(True):
            replay(profile=True)
        if native_cap is not None:
            assert torch.cuda.max_memory_reserved() <= native_cap
            torch.cuda.set_per_process_memory_fraction(1.0)
            print("wavefront_cap_end", flush=True)
        assert verify_outputs((a_graph.outputs, late_graph.outputs)) == references[1][0]
    write_csv(args.output, [{
        "model": cfg.model_type, "policy": args.policy, "order": args.order, "cut": args.cut,
        "panel_placement": args.panel_placement if args.policy == "peer" else None,
        "activation_placement": args.activation_placement if args.policy == "peer" else None,
        "shared_serial_pool": args.shared_serial_pool,
        "borrowed_fc1_pages": max(window.fc1_pages for window in plan) if args.policy == "peer" else 0,
        "borrowed_fc2_pages": max(window.fc2_pages for window in plan) if args.policy == "peer" else 0,
        "prefixes": "|".join(map(str, args.prefixes)), "suffixes": "|".join(map(str, args.suffixes)),
        "offsets": "|".join(map(str, args.offsets)), "native_cap_bytes": native_cap,
        "borrower_external_scratch_bytes": path.external.nbytes, "graph_peak_allocated_bytes": peak[0],
        "graph_peak_reserved_bytes": peak[1], "replay_peak_reserved_bytes": replay_reserved,
        "replay_peak_allocated_bytes": replay_allocated,
        "same_shape_exact": 3, "midpoint_exact": 3, "timed_reference_exact": 3,
        "profiled": args.nsight, "raw_gpu_ms": json.dumps(timings),
        "borrower_plan_windows": "|".join(str(window.tokens) for window in plan),
        **{field: sum(median(run[i] for run in row) for row in timings) / 2
           for i, field in enumerate(("borrower_ready_ms", "peer_front_ready_ms", "peer_ready_ms", "peer_fence_wait_ms"))},
        "both_ready_ms": sum(median(max(run[0], run[2]) for run in row) for row in timings) / 2,
    }])


if __name__ == "__main__":
    main()
