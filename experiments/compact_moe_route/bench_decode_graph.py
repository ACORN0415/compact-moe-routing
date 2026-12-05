"""Measure fixed-shape cached decoding with one CUDA Graph per execution shape."""

import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
from transformers.cache_utils import StaticCache

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_decode_workspace import (
    DecodeExperts, cache_bytes, decode_loop, load_inputs, prefill, prompt_batch,
)
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv


OFFSETS = {"capture": 71680, "validation": 75776, "unseen": 79872}
CAPTURE_FIELDS = ("capture_warm_and_build_ms", "capture_build_ms", "capture_baseline_allocated_bytes",
                  "capture_baseline_reserved_bytes", "capture_peak_allocated_bytes",
                  "capture_peak_reserved_bytes", "graph_pool_reserved_bytes")


def snapshot_prompt(model, path, prompt):
    path.choice = None
    first, cache = prefill(model, prompt)
    return first.cpu(), tuple((layer.keys.cpu(), layer.values.cpu()) for layer in cache.layers)


class StaticStep:
    def __init__(self, model, snapshot, steps):
        first, layers = snapshot
        keys, values = layers[0]
        batch, heads, self.prompt_tokens, head_dim = keys.shape
        assert keys.shape == values.shape
        self.model = model
        self.cache = StaticCache(config=model.config, max_cache_len=self.prompt_tokens + steps)
        self.cache.early_initialization(batch, heads, head_dim, keys.dtype, model.device)
        self.token = torch.empty_like(first, device=model.device)
        self.positions = torch.arange(self.prompt_tokens + steps, device=model.device)
        self.restore(snapshot)

    def restore(self, snapshot):
        first, layers = snapshot
        self.token.copy_(first)
        for dst, (keys, values) in zip(self.cache.layers, layers, strict=True):
            dst.keys[:, :, :self.prompt_tokens].copy_(keys)
            dst.values[:, :, :self.prompt_tokens].copy_(values)
            dst.keys[:, :, self.prompt_tokens:].zero_()
            dst.values[:, :, self.prompt_tokens:].zero_()
            dst.cumulative_length.fill_(self.prompt_tokens)

    def run(self):
        position = self.cache.layers[0].cumulative_length.clone()
        mask = (self.positions <= position).view(1, 1, 1, -1)
        logits = self.model(self.token, past_key_values=self.cache, use_cache=True, logits_to_keep=1,
                            position_ids=position.view(1, 1), attention_mask=mask).logits
        self.token.copy_(logits.argmax(dim=-1))
        return logits

    def check_length(self, steps):
        expected = self.prompt_tokens + steps
        assert all(int(layer.cumulative_length.cpu()) == expected for layer in self.cache.layers)


def static_loop(state, step, steps, *, events=None, verify=False):
    generated = torch.empty((state.token.shape[0], steps), device=state.token.device, dtype=state.token.dtype)
    all_logits = []
    for i in range(steps):
        if events is not None:
            events[i].record()
        logits = step()
        generated[:, i:i + 1].copy_(state.token)
        if verify:
            all_logits.append(logits.cpu())
        last_logits = logits if i == steps - 1 else None
        del logits
    if events is not None:
        events[-1].record()
    return generated, torch.cat(all_logits, dim=1) if verify else last_logits


def compare_trace(actual, expected):
    torch.testing.assert_close(actual[0].cpu(), expected[0].cpu(), atol=0, rtol=0)
    assert_bitwise_equal(actual[1].cpu(), expected[1].cpu())


def verify_graph_reuse(model, path, capture_prompt, snapshots, references, block_m, steps, methods):
    for method in methods:
        path.choice = (block_m, "mixed", method == "donate", None if method in ("preserve", "donate") else method)
        state = StaticStep(model, capture_prompt, steps)
        step, _ = capture_step(state, capture_prompt)
        for split in ("validation", "unseen", "validation"):
            state.restore(snapshots[split])
            actual = static_loop(state, step, steps, verify=True)
            compare_trace(actual, references[split])
            state.check_length(steps)
        del step, state


def capture_step(state, snapshot):
    start = perf_counter()
    for _ in range(3):
        state.restore(snapshot)
        state.run()
    state.restore(snapshot)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()
    baseline_reserved = torch.cuda.memory_reserved()
    graph = torch.cuda.CUDAGraph()
    begin_capture = perf_counter()
    with torch.cuda.graph(graph):
        static_logits = state.run()
    torch.cuda.synchronize()
    setup = {
        "capture_warm_and_build_ms": (perf_counter() - start) * 1000,
        "capture_build_ms": (perf_counter() - begin_capture) * 1000,
        "capture_baseline_allocated_bytes": baseline_allocated,
        "capture_baseline_reserved_bytes": baseline_reserved,
        "capture_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "capture_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "graph_pool_reserved_bytes": sum(segment["total_size"] for segment in torch.cuda.memory_snapshot(
            mempool_id=graph.pool(), include_traces=False,
        )),
    }

    def launch():
        graph.replay()
        return static_logits

    return launch, setup


def static_run(model, path, capture_prompt, snapshot, block_m, mode, steps, memory, *, verify=False):
    _, method = mode.split("_", 1)
    slots = None if method in ("preserve", "donate") else method
    path.choice = (block_m, "mixed", method == "donate", slots)
    state = StaticStep(model, capture_prompt, steps)
    setup = dict.fromkeys(CAPTURE_FIELDS)
    step = state.run
    if mode.startswith("graph"):
        step, setup = capture_step(state, capture_prompt)
    else:
        state.run()
    state.restore(snapshot)
    torch.cuda.synchronize()
    if verify:
        output = static_loop(state, step, steps, verify=True)
        state.check_length(steps)
        return tuple(t.cpu() for t in output), None
    if memory:
        torch.cuda.empty_cache()
    resident_reserved = torch.cuda.memory_reserved()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
    output, stats = measure(lambda: static_loop(state, step, steps, events=events), mode, False, False)
    event_times = sorted(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    state.check_length(steps)
    return tuple(t.cpu() for t in output), {
        **stats, **setup, "cache_bytes": cache_bytes(state.cache),
        "resident_reserved_bytes": resident_reserved,
        "reserved_after_replay_bytes": torch.cuda.memory_reserved(),
        "step_p50_cuda_ms": median(event_times),
        "step_p95_cuda_ms": event_times[(95 * steps + 99) // 100 - 1],
    }


def dynamic_run(model, path, sequence, block_m, steps, memory, *, verify=False):
    path.choice = None
    first, cache = prefill(model, sequence)
    initial_kv = cache_bytes(cache)
    path.choice = (block_m, "mixed", False)
    if verify:
        tokens, logits, _ = decode_loop(model, first, cache, steps, check_logits=True)
        return (tokens.cpu(), logits), None
    torch.cuda.synchronize()
    if memory:
        torch.cuda.empty_cache()
    resident_reserved = torch.cuda.memory_reserved()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
    (tokens, logits, _), stats = measure(lambda: decode_loop(model, first, cache, steps, events=events),
                                        "dynamic_preserve", False, False)
    event_times = sorted(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    return (tokens.cpu(), logits.cpu()), {
        **stats, **dict.fromkeys(CAPTURE_FIELDS), "cache_bytes": initial_kv,
        "resident_reserved_bytes": resident_reserved,
        "reserved_after_replay_bytes": torch.cuda.memory_reserved(),
        "step_p50_cuda_ms": median(event_times),
        "step_p95_cuda_ms": event_times[(95 * steps + 99) // 100 - 1],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", nargs="+", default=("1:512", "4:512", "8:256"))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--block-m", type=int, choices=(16, 32, 64), default=16)
    parser.add_argument("--seed", type=int, default=443)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--slot-methods", nargs="+", choices=("direct_slots", "expert_scan", "first_slot"), default=())
    args = parser.parse_args()
    profiles = [tuple(map(int, value.split(":"))) for value in args.profiles]
    if args.steps < 1 or args.repeats < 1 or any(b < 1 or p < 1 or b * p > 4096 for b, p in profiles):
        parser.error("Use positive steps, repeats, batch and prompt, with at most 4096 prompt tokens per batch")
    if args.slot_methods and any(b > 8 for b, _ in profiles):
        parser.error("Slot dispatch supports at most eight decode tokens")
    model, ids = load_inputs(args.model, args.corpus, max(OFFSETS.values()) + max(b * p for b, p in profiles))
    if any(p + args.steps > model.config.max_position_embeddings for _, p in profiles):
        parser.error("Prompt and steps exceed the checkpoint context")
    path = DecodeExperts(model)
    records = []
    rng = random.Random(args.seed)
    modes = ("dynamic_preserve", "static_preserve", "static_donate", "graph_preserve", "graph_donate")
    modes += tuple(f"{execution}_{method}" for method in args.slot_methods for execution in ("static", "graph"))
    for batch, prompt in profiles:
        capture_prompt = snapshot_prompt(model, path, prompt_batch(ids, OFFSETS["capture"], prompt, batch))
        snapshots = {}
        references = {}
        for split in ("validation", "unseen"):
            sequence = prompt_batch(ids, OFFSETS[split], prompt, batch)
            snapshot = snapshot_prompt(model, path, sequence)

            def run(mode, *, memory=False, verify=False):
                if mode == "dynamic_preserve":
                    return dynamic_run(model, path, sequence, args.block_m, args.steps, memory, verify=verify)
                return static_run(model, path, capture_prompt, snapshot, args.block_m, mode, args.steps, memory,
                                  verify=verify)

            static_expected, _ = run("static_preserve", verify=True)
            snapshots[split] = snapshot
            references[split] = static_expected
            dynamic_expected, _ = run("dynamic_preserve", verify=True)
            for mode in modes[2:]:
                actual, _ = run(mode, verify=True)
                compare_trace(actual, static_expected)
            dynamic_error = (static_expected[1].float() - dynamic_expected[1].float()).abs().max().item()
            dynamic_equal = torch.equal(static_expected[1].view(torch.int16), dynamic_expected[1].view(torch.int16))
            dynamic_tokens_equal = torch.equal(static_expected[0], dynamic_expected[0])
            for repeat in range(args.repeats + 1):
                order = list(modes)
                rng.shuffle(order)
                for mode in order:
                    memory = repeat == args.repeats
                    tokens, stats = run(mode, memory=memory)
                    reference = dynamic_expected if mode == "dynamic_preserve" else static_expected
                    compare_trace(tokens, (reference[0], reference[1][:, -1:].contiguous()))
                    records.append({"model": model.config.model_type, "split": split, "offset": OFFSETS[split],
                                    "batch": batch, "prompt": prompt, "steps": args.steps,
                                    "seed": args.seed, "repeat": repeat, "trial": "memory" if memory else "timing",
                                    "mode": mode, "block_m": args.block_m, "bitwise_same_cache": True,
                                    "dynamic_static_bitwise": dynamic_equal, "dynamic_static_tokens_equal": dynamic_tokens_equal,
                                    "dynamic_static_max_abs": dynamic_error, **stats,
                                    "tokens_per_s": batch * args.steps * 1000 / stats["wall_ms"]})
            del sequence
        verify_graph_reuse(model, path, capture_prompt, snapshots, references, args.block_m, args.steps,
                           ("preserve", "donate", *args.slot_methods))
        write_csv(args.output, records)
        print(f"{model.config.model_type}: batch {batch}, prompt {prompt}, checked changed prompts", flush=True)


if __name__ == "__main__":
    main()
