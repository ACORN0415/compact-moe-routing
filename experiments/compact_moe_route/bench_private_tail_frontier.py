"""Observe the natural readiness of a real penultimate prefill beside two decode steps."""

import argparse
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from random import Random

import torch

from experiments.compact_moe_route.bench_decode_workspace import decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_kv_suffix_reuse import snapshot_prefix
from experiments.compact_moe_route.bench_kv_turn_wave import capture_lane
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill
from experiments.compact_moe_route.decode_slots import decode_slots


SCENARIOS = {
    "conversation": (512, 829, (2732, 1451, 2110, 1397, 1943, 1397, 1211, 1258), 4),
    "toolagent": (2560, 817, (1208, 2317, 1585, 1212, 2043, 1902), 5),
}
SENTINEL = -77.5


@dataclass
class DecodeFrame:
    cohorts: list
    inputs: list


def grouped_layers(decoder, frames, begin, end):
    for layer, block, weights in decoder.layers[begin:end]:
        residuals, routed = zip(*(decoder.route(layer, block, state) for state in frames), strict=True)
        packed = tuple(torch.cat(tensors, dim=0) for tensors in zip(*routed, strict=True))
        expert_output = decode_slots(*packed, weights, decoder.block_m, method="direct_slots")
        for state, residual, expert in zip(frames, residuals, expert_output.split(1), strict=True):
            decoder.finish_layer(layer, state, residual, expert)
        del residuals, routed, packed, expert_output, residual, expert


def expert_layer(decoder, state, index, last_only=False):
    layer, block, weights = decoder.layers[index]
    residual, routed = decoder.route(layer, block, state)
    if last_only:
        residual = residual[:, -1:]
        routed = tuple(value[-1:].contiguous() for value in routed)
    output = decode_expert(*routed, weights, decoder.block_m, "mixed", False)
    decoder.finish_layer(layer, state, residual, output)


def measure_frontier(prefill_lane, decode_lane, prefill_stream, decode_stream, order):
    host = torch.cuda.current_stream()
    origin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    events = {name: torch.cuda.Event(enable_timing=True) for name in ("a_ready", "a_done", "b_release", "b1", "b2")}

    def submit(lane, stream, names):
        with torch.cuda.stream(stream):
            stream.wait_event(origin)
            for (stage, label) in zip(lane, names, strict=True):
                stage.graph.replay()
                events[label].record()

    origin.record()
    if order == "prefill_first":
        submit(prefill_lane, prefill_stream, ("a_ready", "a_done"))
        submit(decode_lane, decode_stream, ("b_release", "b1", "b2"))
    else:
        submit(decode_lane, decode_stream, ("b_release", "b1", "b2"))
        submit(prefill_lane, prefill_stream, ("a_ready", "a_done"))
    host.wait_event(events["a_done"])
    host.wait_event(events["b2"])
    end.record()
    end.synchronize()
    timed = {label: origin.elapsed_time(event) for label, event in events.items()}
    aperture = max(0., timed["b1"] - max(timed["a_ready"], timed["b_release"]))
    return dict(**{f"{key}_ms": value for key, value in timed.items()}, makespan_ms=origin.elapsed_time(end),
                opportunity_before_b2_ms=aperture)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--offsets", type=int, nargs=2, default=(151552, 224256))
    parser.add_argument("--blocks", type=int, default=12)
    args = parser.parse_args()
    prefix, suffix, lengths, cut = SCENARIOS[args.scenario]
    span = prefix + suffix + sum(lengths)
    if min(args.offsets) < 0 or abs(args.offsets[0]-args.offsets[1]) < span or args.blocks < 1:
        parser.error("Use disjoint wave fixtures and a positive number of paired blocks")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets)+span)
    if model.config.model_type != "olmoe":
        parser.error("Use OLMoE for the published wave shapes")
    ExpertPath(model, False)
    decoder = LayerwiseDecoder(model, 16)
    last = model.config.num_hidden_layers - 1

    def new_bank(tokens):
        return torch.empty((last+1, 2, 1, model.config.num_key_value_heads, tokens, 128),
                           dtype=model.dtype, device=model.device)

    arrival_bank = new_bank(prefix+suffix+1)
    incumbent_banks = [new_bank(length + 3) for length in lengths]
    prompt = torch.empty((1, suffix), device=model.device, dtype=torch.int64)
    seeds = torch.zeros((3, len(lengths), 1, 1), device=model.device, dtype=torch.int64)

    def image(offset):
        full = prompt_batch(corpus, offset, prefix+suffix, 1)
        original = snapshot_prefix(model, full[:, :prefix])
        inc = []
        for start, length in zip(accumulate((offset+prefix+suffix, *lengths)), lengths):
            query = prompt_batch(corpus, start, length, 1)
            state, _ = prefill(model, query)
            kv = tuple((layer.keys.cpu(), layer.values.cpu()) for layer in state.cache.layers)
            inc.append((kv, state.token.cpu()))
        return original, full[:, prefix:].clone(), inc

    images = [image(offset) for offset in args.offsets]

    def preload(bank, saved):
        bank.fill_(SENTINEL)
        for pair, (keys, values) in zip(bank, saved, strict=True):
            pair[0, ..., :keys.shape[-2], :].copy_(keys)
            pair[1, ..., :values.shape[-2], :].copy_(values)

    def restore(address):
        saved, suffix_ids, incumbents = images[address]
        preload(arrival_bank, saved)
        prompt.copy_(suffix_ids)
        for index, (bank, (kv, token)) in enumerate(zip(incumbent_banks, incumbents, strict=True)):
            preload(bank, kv)
            seeds[0, index].copy_(token)

    def signature_after_reference():
        arrival, output = prefill(model, prompt, cache=bind_cache(arrival_bank, prefix))
        states = [Cohort(seed.clone(), bind_cache(bank, length))
                  for seed, bank, length in zip(seeds[0], incumbent_banks, lengths, strict=True)]
        decode = [[prefill_digest(state, advance(model, state)) for state in states] for _ in range(2)]
        return prefill_digest(arrival, output), decode

    references = []
    for address in range(2):
        restore(address)
        references.append(signature_after_reference())
    restore(0)
    a_stream, b_stream = torch.cuda.Stream(), torch.cuda.Stream(priority=-1)
    a_state = {}
    b_state = {}

    def a_front():
        cohort = Cohort(prompt, bind_cache(arrival_bank, prefix))
        frames = decoder.inputs(cohort)
        for index in range(last-1):
            expert_layer(decoder, frames, index)
        layer, block, _ = decoder.layers[last-1]
        residual, routed = decoder.route(layer, block, frames)
        a_state.update(cohort=cohort, frames=frames, residual=residual, routed=routed)
        return ()

    def a_tail():
        frames = a_state["frames"]
        layer, _, weights = decoder.layers[last-1]
        expert = decode_expert(*a_state["routed"], weights, decoder.block_m, "mixed", False)
        decoder.finish_layer(layer, frames, a_state["residual"], expert)
        expert_layer(decoder, frames, last, last_only=True)
        cohort = a_state["cohort"]
        output = decoder.output(frames, cohort, last_only=True)
        return cohort, output

    def b_front(step, stop):
        cohorts = [Cohort(seed, bind_cache(bank, length+step))
                   for seed, bank, length in zip(seeds[step], incumbent_banks, lengths, strict=True)]
        frames = [decoder.inputs(cohort) for cohort in cohorts]
        b_state[step] = DecodeFrame(cohorts, frames)
        grouped_layers(decoder, frames, 0, stop)
        return ()

    def b_end(step, start):
        current = b_state[step]
        grouped_layers(decoder, current.inputs, start, last+1)
        logits = [decoder.output(frame, cohort, last_only=True)
                  for frame, cohort in zip(current.inputs, current.cohorts, strict=True)]
        for slot, cohort in enumerate(current.cohorts):
            seeds[step+1, slot].copy_(cohort.token)
        return tuple(zip(current.cohorts, logits, strict=True))

    def b_next():
        b_front(1, 0)
        return b_end(1, 0)

    a_graphs = capture_lane(a_stream, (a_front, a_tail))
    b_graphs = capture_lane(b_stream, (lambda: b_front(0, cut), lambda: b_end(0, cut), b_next))
    graph_reserved = torch.cuda.memory_reserved()
    # B1 cache views overlap B2's last write only beyond the sequence lengths
    # captured in B1; that view still hashes just the committed first step.
    for address in (0, 1, 0):
        restore(address)
        measure_frontier(a_graphs, b_graphs, a_stream, b_stream, "decode_first")
        candidate = prefill_digest(*a_graphs[-1].outputs)
        steps = [[prefill_digest(*pair) for pair in result.outputs] for result in b_graphs[1:]]
        assert (candidate, steps) == references[address], address
        assert bool((arrival_bank[..., prefix+suffix:, :] == SENTINEL).all())
        for bank, length in zip(incumbent_banks, lengths, strict=True):
            assert bool((bank[..., length+2:, :] == SENTINEL).all())

    results = []
    order = ["prefill_first", "decode_first"]
    rng = Random(1099)
    for block in range(args.blocks):
        for address in (block%2, 1-block%2):
            rng.shuffle(order)
            for position, policy in enumerate(order):
                restore(address)
                times = measure_frontier(a_graphs, b_graphs, a_stream, b_stream, policy)
                results.append(dict(scenario=args.scenario, cut_layers=cut, prefix_tokens=prefix,
                                    suffix_tokens=suffix, decode_incumbents=len(lengths), offset=args.offsets[address],
                                    repeat=block, position=position, order=policy, exact=True,
                                    graph_reserved_bytes=graph_reserved, **times))
    write_csv(args.output, results)


if __name__ == "__main__":
    main()
