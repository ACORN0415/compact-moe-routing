"""Test private future KV slots as MoE scratch during full-model prefill."""

import argparse
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
import random
from statistics import median

import torch
from transformers.cache_utils import Cache

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_decode_workspace import cache_bytes, decode_expert, load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor, write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_overlap import CapacityKVLayer
from experiments.compact_moe_route.bench_serving_workspace import advance, prefill
from experiments.compact_moe_route.workspace_output import plan_workspace, run_output_workspace, workspace_sizes


OFFSETS = (188416, 196608)
MODES = ("layer_append", "arena_uniform", "arena_same_schedule", "arena_borrow")
LARGE_MODES = ("arena_big_same_schedule", "arena_big_borrow")
SPLIT_MODES = ("arena_split_same_schedule", "arena_split_borrow", "arena_unsplit_budget")
LAZY_MATCHED = "layer_big_same_schedule"


class KVArena:
    """Track live layers in one request's storage, owned by its first GPU stream."""

    def __init__(self, layers, capacity):
        self.layers = layers
        self.capacity = capacity
        self.storage = None
        self.owner = None
        self.visible_layers = 0

    def layer_storage(self, index, keys, values):
        if index != self.visible_layers:
            raise ValueError("First KV writes must proceed in layer order")
        if keys.shape != values.shape or keys.dtype != values.dtype or keys.device != values.device:
            raise ValueError("Arena expects equal key and value layouts")
        shape = (*keys.shape[:-2], self.capacity, keys.shape[-1])
        stream = torch.cuda.current_stream(keys.device)
        if self.storage is None:
            self.storage = keys.new_empty((self.layers, 2, *shape))
        if self.owner is None:
            self.owner = stream
        if (stream != self.owner or self.storage.shape != (self.layers, 2, *shape)
                or self.storage.dtype != keys.dtype or self.storage.device != keys.device):
            raise ValueError("All first KV writes must match the arena layout and stream")
        self.visible_layers += 1
        return self.storage[index, 0], self.storage[index, 1]

    def scratch_after(self, layer, size):
        if layer + 1 != self.visible_layers:
            raise ValueError("Scratch is only available immediately after the current layer's first KV write")
        if torch.cuda.current_stream(self.storage.device) != self.owner:
            raise ValueError("Only the prefill stream can borrow the arena suffix")
        return self.storage[self.visible_layers:].flatten()[:size]


class ArenaKVLayer(CapacityKVLayer):
    def __init__(self, arena, index):
        super().__init__(arena.capacity)
        self.arena = arena
        self.index = index

    def lazy_initialization(self, key_states, value_states):
        self.bind_storage(*self.arena.layer_storage(self.index, key_states, value_states))


class KVArenaExperts(ExpertPath):
    def __init__(self, model, block_m, tokens, low, high, panel, large_windows=(), split_workspace=0,
                 *, prefill_fc1_block_n=None, prefill_route_store="sorted"):
        self.layer_index = 0
        self.arena = None
        self.prefill_cache = None
        self.fixed_shapes = {}
        self.shared_workspace = None
        self.indexed_scratch = None
        self.indexed_scratch_lease = None
        self.mode = "arena_uniform"
        self.use_prefill = True
        self.block_m = block_m
        self.prefill_fc1_block_n = prefill_fc1_block_n
        self.prefill_route_store = prefill_route_store
        self.audit = None
        self.layer_count = len(model.model.layers)
        config = model.config
        name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[config.model_type]
        count, hidden, intermediate = getattr(model.model.layers[0], name).experts.down_proj.shape
        top_k = config.num_experts_per_tok
        self.expert_shape = hidden, intermediate, count, top_k
        self.workspace_budgets = low, high
        self.panel = min(hidden, panel)
        self.split_external_elements = split_workspace // 512 * 256
        self.set_prefill_shape(tokens, large_windows)
        super().__init__(model, False)

    def set_prefill_shape(self, tokens, large_windows):
        _, intermediate, _, top_k = self.expert_shape
        self.window_slabs = tuple((window, workspace_sizes(window, top_k, intermediate, self.panel))
                                  for window in large_windows)
        self.window_elements = tuple((window, sum(parts)) for window, parts in self.window_slabs)
        self.low, self.high = (
            plan_workspace(tokens, *self.expert_shape, self.panel, limit, reuse=False, donate_input=True)
            for limit in self.workspace_budgets
        )

    def make_forward(self, experts):
        index = self.layer_index
        self.layer_index += 1
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def execute(a, ids, probs):
            if not self.use_prefill:
                return decode_expert(a, ids, probs, weights, self.block_m, "mixed", False, "direct_slots")
            if self.mode in self.fixed_shapes:
                window, panel = self.fixed_shapes[self.mode]
                return self.run_windows(a, ids, probs, weights, window, panel, self.shared_workspace)
            scratch = self.shared_workspace
            schedule = self.low
            if self.mode in SPLIT_MODES:
                tail = self.arena.scratch_after(index, self.window_elements[0][1])
                window, parts = self.split_window(tail.numel(), allow_split=self.mode != "arena_unsplit_budget")
                if window:
                    if self.mode != "arena_split_same_schedule" and any(parts):
                        return self.run_windows(a, ids, probs, weights, window, self.panel, tail, parts)
                    return self.run_windows(a, ids, probs, weights, window, self.panel)
            if self.mode in (*LARGE_MODES, LAZY_MATCHED):
                if self.arena is None:
                    layer = self.prefill_cache.layers[index]
                    per_layer = layer.key_storage.numel() + layer.value_storage.numel()
                    available = (self.layer_count - index - 1) * per_layer
                    tail = None
                else:
                    tail = self.arena.scratch_after(index, self.window_elements[0][1])
                    available = tail.numel()
                window = next((size for size, elements in self.window_elements if elements <= available), None)
                if window is not None:
                    scratch = tail if self.mode == "arena_big_borrow" else self.shared_workspace
                    return self.run_windows(a, ids, probs, weights, window, self.panel, scratch)
            if self.mode in ("arena_same_schedule", "arena_borrow"):
                tail = self.arena.scratch_after(index, self.high.external_elements)
                if tail.numel() >= self.high.external_elements:
                    schedule = self.high
                if self.mode == "arena_borrow" and tail.numel() >= schedule.external_elements:
                    scratch = tail
            return run_output_workspace(a, ids, probs, weights, schedule, self.block_m, donate_input=True,
                                        external_scratch=scratch, fc1_block_n=self.prefill_fc1_block_n,
                                        route_store=self.prefill_route_store)

        def forward(a, ids, probs):
            if self.audit is None:
                return execute(a, ids, probs)
            entry = torch.cuda.memory_allocated(a.device)
            preceding = torch.cuda.max_memory_allocated(a.device)
            torch.cuda.reset_peak_memory_stats(a.device)
            result = execute(a, ids, probs)
            expert = torch.cuda.max_memory_allocated(a.device)
            torch.cuda.reset_peak_memory_stats(a.device)
            self.audit.append((index, entry, preceding, expert))
            return result

        return forward

    def split_window(self, available, *, allow_split=True):
        for window, (act, panel) in self.window_slabs:
            candidates = [(act + panel, (False, False))]
            if act + panel <= available:
                candidates.append((0, (True, True)))
            if allow_split and act <= available:
                candidates.append((panel, (True, False)))
            if allow_split and panel <= available:
                candidates.append((act, (False, True)))
            need, placement = min(candidates)
            if need <= self.split_external_elements:
                return window, placement
        return 0, (False, False)

    def run_windows(self, a, ids, probs, weights, window, panel, scratch=None, parts=(True, True)):
        for start in range(0, a.shape[0], window):
            stop = start + window
            full_route_donor(a[start:stop], ids[start:stop], probs[start:stop], weights,
                             panel, self.block_m, scratch=scratch, pack_workspace=True, scratch_parts=parts,
                             indexed_scratch=self.indexed_scratch if scratch is not None else None,
                             indexed_scratch_lease=self.indexed_scratch_lease if scratch is not None else None,
                             fc1_block_n=self.prefill_fc1_block_n, route_store=self.prefill_route_store)
        return a


def make_prefill_cache(path, mode, capacity, persistent=None):
    path.mode = mode
    if mode in ("layer_append", LAZY_MATCHED) or mode.startswith("fixed_lazy_"):
        path.arena = None
        cache = Cache(layers=[CapacityKVLayer(capacity) for _ in range(path.layer_count)])
        if persistent is not None:
            for layer, (keys, values) in zip(cache.layers, persistent, strict=True):
                layer.bind_storage(keys, values)
    else:
        path.arena = KVArena(path.layer_count, capacity)
        path.arena.storage = persistent
        cache = Cache(layers=[ArenaKVLayer(path.arena, index) for index in range(path.layer_count)])
    path.prefill_cache = cache
    return cache


def compare_cache(actual, expected):
    for a, b in zip(actual.layers, expected.layers, strict=True):
        assert_bitwise_equal(a.keys, b.keys)
        assert_bitwise_equal(a.values, b.values)


def select_catalog(reference, offsets, tokens, steps, block_m, model_type, cap):
    """Freeze a feasible uniform choice for each KV layout using development trials."""
    if cap < 1:
        raise ValueError("Peak cap must be positive")
    samples = defaultdict(dict)
    with reference.open(newline="") as file:
        for row in csv.DictReader(file):
            mode = row["mode"]
            if not (mode.startswith("fixed_") or mode in ("arena_uniform", "layer_append")):
                continue
            shape = int(row["tokens"]), int(row["steps_verified"]), int(row["block_m"])
            if row["model"] != model_type or shape != (tokens, steps, block_m):
                raise ValueError("Development catalog does not match held-out workload")
            if row["trial"] not in ("timing", "memory"):
                continue
            offset = int(row["offset"])
            if any(abs(offset - test) < tokens for test in offsets):
                raise ValueError("Evaluation prompts overlap the development catalog")
            key = offset, int(row["seed"]), int(row["repeat"]), row["trial"]
            if key in samples[mode] or row["bitwise_equal"] != "True":
                raise ValueError("Development trials need unique, exact GPU results")
            samples[mode][key] = int(row["peak_allocated_bytes"]), float(row["wall_ms"])
    baseline = samples.get("arena_uniform")
    if not baseline or samples.keys() <= {"arena_uniform", "layer_append"} or any(
        results.keys() != baseline.keys() for results in samples.values()
    ):
        raise ValueError("Development catalog must compare complete matched trials")
    selected = []
    for cache, default in (("arena", "arena_uniform"), ("lazy", "layer_append")):
        options = []
        for mode, results in samples.items():
            if mode == default or mode.startswith(f"fixed_{cache}_"):
                peak = max(value[0] for value in results.values())
                times = [value[1] for key, value in results.items() if key[-1] == "timing"]
                if peak <= cap and times:
                    options.append((median(times), peak, mode))
        if options:
            _, peak, mode = min(options)
            selected.append((mode, peak))
    return selected


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--panel-width", type=int, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), default=16)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=647)
    parser.add_argument("--large-windows", type=int, nargs="+")
    parser.add_argument("--lazy-control", action="store_true")
    parser.add_argument("--split-workspace-mib", type=float)
    parser.add_argument("--catalog-windows", type=int, nargs="+")
    parser.add_argument("--catalog-panels", type=int, nargs="+")
    parser.add_argument("--offsets", type=int, nargs=2, default=OFFSETS)
    parser.add_argument("--catalog-reference", type=Path)
    parser.add_argument("--peak-cap-bytes", type=int)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument("--audit", action="store_true")
    diagnostics.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if not 0 < args.low_mib < args.high_mib or min(args.tokens, args.steps, args.repeats) < 1:
        parser.error("Use positive lengths and an ordered low and high budget")
    large_windows = tuple(sorted(set(args.large_windows or ()), reverse=True))
    if large_windows and (large_windows[-1] < 1 or large_windows[0] > args.tokens):
        parser.error("Large windows must be positive and no longer than the prompt")
    modes = MODES + LARGE_MODES if large_windows else MODES
    if args.split_workspace_mib is not None:
        if not large_windows or args.split_workspace_mib <= 0:
            parser.error("Split placement requires large windows and a positive external scratch budget")
        modes += SPLIT_MODES
    if args.lazy_control:
        if not large_windows:
            parser.error("The matched lazy-KV control requires --large-windows")
        modes += (LAZY_MATCHED,)
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < args.tokens:
        parser.error("Use distinct disjoint prompt windows")
    if bool(args.catalog_windows) != bool(args.catalog_panels):
        parser.error("Specify both catalog window and panel choices")
    if bool(args.catalog_reference) != bool(args.peak_cap_bytes):
        parser.error("Catalog validation requires its development CSV and a positive measured peak cap")
    if args.catalog_reference and args.catalog_windows:
        parser.error("Run catalog development and validation separately")
    capacity = args.tokens + args.steps
    model, ids = load_inputs(args.model, args.corpus, max(args.offsets) + args.tokens)
    if capacity > model.config.max_position_embeddings:
        parser.error("Requested sequence exceeds the checkpoint context")
    path = KVArenaExperts(model, args.block_m, args.tokens, int(args.low_mib * 2**20),
                          int(args.high_mib * 2**20), args.panel_width, large_windows,
                          int((args.split_workspace_mib or 0) * 2**20))
    rows = []
    audits = []
    if args.catalog_windows:
        windows = sorted(set(args.catalog_windows))
        panels = sorted(set(args.catalog_panels))
        if windows[0] < 1 or windows[-1] > args.tokens or panels[0] < 1 or panels[-1] > path.low.shape[1]:
            parser.error("Catalog widths and windows must fit the model shape")
        path.fixed_shapes = {f"fixed_{cache}_{window}x{panel}": (window, panel)
                             for cache in ("arena", "lazy") for window in windows for panel in panels}
        modes += tuple(path.fixed_shapes)
    if args.catalog_reference:
        selected = select_catalog(args.catalog_reference, args.offsets, args.tokens, args.steps, args.block_m,
                                  model.config.model_type, args.peak_cap_bytes)
        for mode, _ in selected:
            if mode.startswith("fixed_"):
                path.fixed_shapes[mode] = tuple(map(int, mode.rsplit("_", 1)[-1].split("x")))
        modes = tuple(dict.fromkeys((*modes, *(mode for mode, _ in selected))))
    else:
        selected = ()
    rng = random.Random(args.seed)

    def sample(prompt, mode, *, verify=False, memory=False, audit=False, trace_label=None):
        layer_count = path.layer_count
        cache = make_prefill_cache(path, mode, capacity)

        def execute_prefill():
            path.use_prefill = True
            return prefill(model, prompt, cache=cache)

        path.audit = [] if audit else None
        (state, first), stats = measure(execute_prefill, trace_label or mode, trace_label is not None, memory)
        phase_rows, path.audit = path.audit, None
        path.prefill_cache = None
        logical_bytes = cache_bytes(state.cache)
        layer_elements = cache.layers[0].key_storage.numel() + cache.layers[0].value_storage.numel()
        future_elements = [(layer_count - index - 1) * layer_elements for index in range(layer_count)]
        high_layers = sum(size >= path.high.external_elements for size in future_elements
                          ) if mode in ("arena_same_schedule", "arena_borrow") else 0
        low_borrow_layers = sum(path.low.external_elements <= size < path.high.external_elements
                                for size in future_elements) if mode == "arena_borrow" else 0
        there = []
        borrowed_elements = 0
        if mode == "arena_borrow":
            if high_layers:
                borrowed_elements = path.high.external_elements
            elif low_borrow_layers:
                borrowed_elements = path.low.external_elements
        if mode in (*LARGE_MODES, LAZY_MATCHED):
            there = [next((window for window, elements in path.window_elements if elements <= size), 0)
                     for size in future_elements]
            if mode == "arena_big_borrow":
                borrowed_elements = dict(path.window_elements).get(max(there), 0)
        if mode in SPLIT_MODES:
            plans = [path.split_window(size, allow_split=mode != "arena_unsplit_budget")
                     for size in future_elements]
            there = [window for window, _ in plans]
            if mode != "arena_split_same_schedule":
                slabs = dict(path.window_slabs)
                borrowed_elements = max((sum(size for size, borrowed in zip(slabs[window], parts, strict=True)
                                             if borrowed) for window, parts in plans if window), default=0)
        hidden = path.low.shape[1]
        low_launches = sum(ceil(hidden / chunk.panel_cols) for chunk in path.low.chunks)
        high_launches = sum(ceil(hidden / chunk.panel_cols) for chunk in path.high.chunks)
        if mode in path.fixed_shapes:
            window, panel = path.fixed_shapes[mode]
            combines = layer_count * ceil(args.tokens / window) * ceil(hidden / panel)
        elif there:
            combines = sum(ceil(args.tokens / window) * ceil(hidden / path.panel) if window else low_launches
                           for window in there)
        else:
            combines = high_layers * high_launches + (layer_count - high_layers) * low_launches
        path.arena = None

        def execute_decode():
            path.use_prefill = False
            tokens = [state.token]
            trace = [first] if verify else []
            for _ in range(args.steps):
                logits = advance(model, state)
                tokens.append(state.token)
                if verify:
                    trace.append(logits)
            return torch.cat(tokens, dim=1), torch.cat(trace, dim=1) if verify else None

        tokens, logits = execute_decode() if verify else (None, None)
        if verify:
            assert all(layer.get_seq_length() == capacity for layer in state.cache.layers)
        return tokens, logits, state.cache, {
            **stats, **({"phases": phase_rows} if audit else {}),
            "large_windows_by_layer": "|".join(map(str, there)), "combine_launches": combines,
            "prefill_kv_bytes": logical_bytes,
            "capacity_bytes": sum(layer.key_storage.nbytes + layer.value_storage.nbytes for layer in cache.layers),
            "high_workspace_layers": high_layers, "low_workspace_borrow_layers": low_borrow_layers,
            "borrowed_workspace_bytes": borrowed_elements * 2,
        }

    for offset in args.offsets:
        prompt = prompt_batch(ids, offset, args.tokens, 1)
        expected_tokens, expected_logits, expected_cache, _ = sample(prompt, "layer_append", verify=True)
        launch_counts = {}
        for mode in modes:
            tokens, logits, cache, verification = sample(prompt, mode, verify=True)
            launch_counts[mode] = verification["combine_launches"]
            torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
            assert_bitwise_equal(logits, expected_logits)
            compare_cache(cache, expected_cache)
            del tokens, logits, cache
        del expected_tokens, expected_logits, expected_cache
        if args.audit:
            for mode in modes:
                _, _, cache, stats = sample(prompt, mode, memory=True, audit=True)
                for index, entry, preceding, expert in stats["phases"]:
                    audits.append({
                        "model": model.config.model_type, "offset": offset, "mode": mode, "layer": index,
                        "entry_allocated_bytes": entry, "preceding_phase_peak_bytes": preceding,
                        "expert_phase_peak_bytes": expert, "post_layers_peak_bytes": stats["peak_allocated_bytes"],
                        "prefill_resident_bytes": stats["resident_bytes"],
                    })
                del cache
        with capture_range(args.nsight):
            for repeat in range(args.repeats + int(not args.nsight)):
                order = list(modes)
                rng.shuffle(order)
                for mode in order:
                    memory = repeat == args.repeats
                    label = (f"kv-arena/{model.config.model_type}/{offset}/{args.tokens}/{args.seed}/"
                             f"{repeat}/{mode}/{launch_counts[mode]}/{path.layer_count}") if args.nsight else None
                    _, _, cache, stats = sample(prompt, mode, memory=memory, trace_label=label)
                    window, panel = path.fixed_shapes.get(mode, (None, None))
                    rows.append({
                        "model": model.config.model_type, "offset": offset, "seed": args.seed, "repeat": repeat,
                        "trial": "nsight" if args.nsight else ("memory" if memory else "timing"), "mode": mode, "tokens": args.tokens,
                        "steps_verified": args.steps, "bitwise_equal": True,
                        "block_m": args.block_m, "panel_width": args.panel_width,
                        "low_budget_bytes": int(args.low_mib * 2**20), "high_budget_bytes": int(args.high_mib * 2**20),
                        "low_external_bytes": path.low.external_elements * 2,
                        "high_external_bytes": path.high.external_elements * 2,
                        "low_chunks": len(path.low.chunks), "high_chunks": len(path.high.chunks),
                        "split_workspace_bytes": int((args.split_workspace_mib or 0) * 2**20),
                        "fixed_window_tokens": window, "fixed_panel_cols": panel,
                        "eligible_cap_bytes": args.peak_cap_bytes,
                        "selected_uniform_modes": "|".join(mode for mode, _ in selected),
                        "selected_uniform_dev_peaks": "|".join(str(peak) for _, peak in selected), **stats,
                    })
                    del cache
        print(f"{model.config.model_type} {offset}: logits, tokens and all KV layers exact", flush=True)
        if args.nsight:
            break
    write_csv(args.output, rows)
    if audits:
        write_csv(args.output.with_suffix(".layers.csv"), audits)


if __name__ == "__main__":
    main()
