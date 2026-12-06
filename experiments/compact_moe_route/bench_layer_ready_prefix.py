"""Measure layer-wise publication of an in-flight shared prompt prefix."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_prefix_hidden_kv import capture
from experiments.compact_moe_route.bench_serving_hard_cap import digest
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill


@dataclass
class RequestGraphs:
    prompt: torch.Tensor
    stream: torch.cuda.Stream
    lower: torch.cuda.CUDAGraph
    upper: torch.cuda.CUDAGraph
    head: torch.cuda.CUDAGraph
    bridge: torch.Tensor
    token: torch.Tensor
    logits: torch.Tensor

    def outputs(self, backing, length):
        return Cohort(self.token, bind_cache(backing, length)), self.logits


def capture_request(decoder, backing, prompt, initial_length, cut, stream, pool, split_attention=False):
    model = decoder.model
    body = decoder.body
    length = prompt.shape[-1]
    bridge = torch.empty((1, length, model.config.hidden_size), device=model.device, dtype=model.dtype)
    token = torch.empty((1, 1), device=model.device, dtype=torch.int64)
    logits = torch.empty((1, 1, model.config.vocab_size), device=model.device, dtype=model.dtype)

    def attention_kwargs(state):
        return dict(attention_mask=state.mask, past_key_values=state.cache, position_ids=state.position,
                    position_embeddings=state.rotary, use_cache=True)

    def attention_half(layer, hidden, state):
        attention, _ = layer.self_attn(hidden_states=layer.input_layernorm(hidden), **attention_kwargs(state))
        if decoder.granite:
            attention = attention * layer.residual_multiplier
        return hidden + attention

    def expert_half(layer, hidden):
        normalized = layer.post_attention_layernorm(hidden)
        if decoder.granite:
            return hidden + layer.block_sparse_moe(normalized) * layer.residual_multiplier
        return hidden + layer.mlp(normalized)

    def span(first, end, *, enter_after_attention=False, exit_after_attention=False):
        cohort = Cohort(prompt, bind_cache(backing, initial_length))
        state = decoder.inputs(cohort)
        hidden = state.hidden if first == 0 and not enter_after_attention else bridge
        if enter_after_attention:
            hidden = expert_half(body.layers[first], hidden)
            first += 1
        kwargs = attention_kwargs(state)
        for layer in body.layers[first:end]:
            hidden = layer(hidden, **kwargs)
        if exit_after_attention:
            hidden = attention_half(body.layers[end], hidden, state)
        bridge.copy_(hidden)

    def head():
        normalized = body.norm(bridge)
        last = model.lm_head(normalized[:, -1:, :])
        if decoder.granite:
            last = last / model.config.logits_scaling
        logits.copy_(last)
        token.copy_(last.argmax(dim=-1))

    lower = capture(lambda: span(0, cut, exit_after_attention=split_attention), stream, pool=pool)
    upper = capture(lambda: span(cut, len(body.layers), enter_after_attention=split_attention), stream, pool=pool)
    head_graph = capture(head, stream, pool=pool)
    return RequestGraphs(prompt, stream, lower, upper, head_graph, bridge, token, logits)


def run_wave(producer, follower, early, events):
    start, arrival, prefix_ready, follower_begin, follower_lower, producer_done, follower_done = events
    start.record()
    wall_start = perf_counter()
    a, b = producer.stream, follower.stream
    with torch.cuda.stream(a):
        a.wait_event(start)
        producer.lower.replay()
        arrival.record()
        producer.upper.replay()
        prefix_ready.record()
        if a == b:
            producer.head.replay()
            producer_done.record()
    with torch.cuda.stream(b):
        b.wait_event(arrival if early else prefix_ready)
        follower_begin.record()
        follower.lower.replay()
        follower_lower.record()
        b.wait_event(prefix_ready)
        follower.upper.replay()
        follower.head.replay()
        follower_done.record()
    if a != b:
        with torch.cuda.stream(a):
            producer.head.replay()
            producer_done.record()
    producer_done.synchronize()
    follower_done.synchronize()
    a_ms = start.elapsed_time(producer_done)
    b_ms = start.elapsed_time(follower_done)
    return {
        "producer_ttft_ms": a_ms,
        "follower_ttft_ms": arrival.elapsed_time(follower_done),
        "joint_gpu_ms": max(a_ms, b_ms),
        "joint_wall_ms": (perf_counter() - wall_start) * 1000,
        "follower_begin_minus_prefix_ready_ms": prefix_ready.elapsed_time(follower_begin),
        "follower_lower_minus_prefix_ready_ms": prefix_ready.elapsed_time(follower_lower),
        "producer_lower_ms": start.elapsed_time(arrival),
        "producer_upper_ms": arrival.elapsed_time(prefix_ready),
    }


def shared_prefix_digest(backing, length):
    # Copy one key or value view at a time to bound any staging allocation.
    return digest(tensor[..., :length, :] for pair in backing for tensor in pair)


def independent_reference(model, prompts, backing, prefix, steps):
    results = []
    for prompt in prompts:
        a, a_logits = prefill(model, prompt[:, :prefix], cache=bind_cache(backing, 0))
        a_first = prefill_digest(a, a_logits)
        prefix_digest = shared_prefix_digest(backing, prefix)
        b, b_logits = prefill(model, prompt[:, prefix:], cache=bind_cache(backing, prefix))
        b_first = prefill_digest(b, b_logits)
        b_steps = [prefill_digest(b, advance(model, b)) for _ in range(steps)]
        assert shared_prefix_digest(backing, prefix) == prefix_digest
        results.append((a_first, b_first, prefix_digest, b_steps))
    return results


def make_buffers(model, prefix, suffix, steps):
    config = model.config
    width = model.model.layers[0].self_attn.head_dim
    capacity = prefix + suffix + steps + 4
    shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, capacity, width)
    return torch.empty(shape, device=model.device, dtype=model.dtype)


def benchmark(model, prompts, offsets, prefix, cut, follower_cut, repeats, steps, budget, profile,
              producer_priority, serial_pool, split_attention):
    suffix = prompts[0].shape[-1] - prefix
    backing = make_buffers(model, prefix, suffix, steps)
    full = prefix + suffix
    references = independent_reference(model, prompts, backing, prefix, steps)
    decoder = LayerwiseDecoder(model, 16)
    prompt_a, prompt_b = prompts[0][:, :prefix].clone(), prompts[0][:, prefix:].clone()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    a_stream = torch.cuda.Stream(priority=producer_priority)
    b_stream = a_stream if serial_pool else torch.cuda.Stream()
    a_pool = torch.cuda.graph_pool_handle()
    b_pool = a_pool if serial_pool else torch.cuda.graph_pool_handle()

    if budget is not None:
        total = torch.cuda.get_device_properties(model.device).total_memory
        torch.cuda.set_per_process_memory_fraction(budget / total, model.device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    producer = capture_request(decoder, backing, prompt_a, 0, cut, a_stream, a_pool)
    follower = capture_request(decoder, backing, prompt_b, prefix, follower_cut, b_stream, b_pool,
                               split_attention=split_attention)
    bridges = sorted((producer.bridge, follower.bridge), key=torch.Tensor.data_ptr)
    assert bridges[0].data_ptr() + bridges[0].nbytes <= bridges[1].data_ptr()
    construction_allocated = torch.cuda.max_memory_allocated()
    construction_reserved = torch.cuda.max_memory_reserved()

    def restore(address):
        backing.fill_(-123)
        prompt_a.copy_(prompts[address][:, :prefix])
        prompt_b.copy_(prompts[address][:, prefix:])

    for early in ((False,) if serial_pool else (False, True)):
        for address in (0, 1, 0):
            restore(address)
            producer.bridge.fill_(-47)
            follower.bridge.fill_(93)
            run_wave(producer, follower, early, events)
            a, a_logits = producer.outputs(backing, prefix)
            b, b_logits = follower.outputs(backing, full)
            a_first, b_first, prefix_digest, b_steps = references[address]
            assert prefill_digest(a, a_logits) == a_first
            assert prefill_digest(b, b_logits) == b_first
            assert bool((backing[..., full:, :] == -123).all())
            assert [prefill_digest(b, advance(model, b)) for _ in range(steps)] == b_steps
            assert shared_prefix_digest(backing, prefix) == prefix_digest
            assert bool((backing[..., full + steps:, :] == -123).all())

    torch.cuda.empty_cache()
    rng = Random(18497 + cut)
    modes = ["serial_pool", "serial_pool_repeat"] if serial_pool else ["barrier", "barrier_repeat", "layer_ready"]
    rows = []
    with capture_range(profile):
        for repeat in range(repeats):
            for address in (repeat % 2, 1 - repeat % 2):
                rng.shuffle(modes)
                for position, mode in enumerate(modes):
                    restore(address)
                    torch.cuda.reset_peak_memory_stats()
                    label = f"prefix-wave/{model.config.model_type}/{prefix}/{suffix}/{cut}/{address}/{mode}"
                    with torch.cuda.nvtx.range(label):
                        timing = run_wave(producer, follower, mode == "layer_ready", events)
                    replay_allocated = torch.cuda.max_memory_allocated()
                    replay_reserved = torch.cuda.max_memory_reserved()
                    if budget is not None and max(construction_reserved, replay_reserved) > budget:
                        raise AssertionError("Graph construction or replay exceeded the inclusive reservation cap")
                    rows.append(dict(model=model.config.model_type, layers=len(decoder.body.layers),
                                     prefix=prefix, suffix=suffix, cut=cut, follower_cut=follower_cut,
                                     producer_priority=producer_priority, graph_pool_count=1 if serial_pool else 2,
                                     split_attention=split_attention,
                                     offset=offsets[address], repeat=repeat, position=position, mode=mode, continuation_steps=steps,
                                     cap_bytes=budget, backing_bytes=backing.nbytes, resident_bytes=resident,
                                     construction_allocated_bytes=construction_allocated,
                                     construction_reserved_bytes=construction_reserved,
                                     replay_allocated_bytes=replay_allocated, replay_reserved_bytes=replay_reserved,
                                     last_logits_kv_and_continuations_exact=True, **timing))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--suffix", type=int, required=True)
    parser.add_argument("--cut", type=int, required=True)
    parser.add_argument("--follower-cut", type=int, help="Limit follower layers run before the full-prefix fence")
    parser.add_argument("--split-attention", action="store_true",
                        help="Stop the follower's early Graph after attention and before the next MoE block")
    parser.add_argument("--producer-priority", type=int, choices=(-1, 0), default=0)
    parser.add_argument("--serial-pool", action="store_true", help="Replay both requests in capture order on one stream")
    parser.add_argument("--offsets", type=int, nargs=2, default=(196608, 245760))
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--continuation-steps", type=int, default=2)
    parser.add_argument("--cap-mib", type=int)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    span = args.prefix + args.suffix
    follower_cut = args.cut if args.follower_cut is None else args.follower_cut
    valid_cut = (0 <= follower_cut < args.cut if args.split_attention else 0 < follower_cut <= args.cut)
    if not valid_cut or (args.serial_pool and (args.nsight or args.producer_priority != 0)):
        parser.error("The follower must fit the published prefix band; profile only two-stream waves")
    if (min(args.prefix, args.suffix, args.repeats) < 1 or args.continuation_steps < 0
            or min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < span):
        parser.error("Use positive sizes and disjoint prompt windows")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if (not 0 < args.cut < model.config.num_hidden_layers
            or span + args.continuation_steps > model.config.max_position_embeddings):
        parser.error("Use a real layer split and a supported context length")
    budget = None if args.cap_mib is None else args.cap_mib * 2**20
    if budget is not None and (torch.cuda.get_allocator_backend() != "native"
                               or not 0 < budget <= torch.cuda.get_device_properties(model.device).total_memory):
        parser.error("Use the native allocator and a supported reservation ceiling")
    ExpertPath(model, False)
    prompts = [prompt_batch(corpus, offset, span, 1) for offset in args.offsets]
    rows = benchmark(model, prompts, args.offsets, args.prefix, args.cut, follower_cut, args.repeats,
                     args.continuation_steps, budget, args.nsight, args.producer_priority, args.serial_pool,
                     args.split_attention)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
