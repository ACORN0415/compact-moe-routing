"""Borrow nonadjacent unwritten KV layer pages during full-model prefill."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from math import lcm, prod
from pathlib import Path
from statistics import median

import torch
import triton
from transformers.cache_utils import Cache

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step
from experiments.compact_moe_route.bench_kv_graph_indexed import (
    IndexedFutureArena, IndexedPrefillLayer, prefix_digest, replay_with_decode,
)
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor, write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_paged_expert_scratch import planned_route
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.workspace_output import run_output_workspace


WINDOWS = (2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 64, 32)
POLICIES = ("paged", "contiguous_lease", "matched_external", "transient_external")


class LayerPageExperts(KVArenaExperts):
    def __init__(self, *args, policy, page_elements, specialize_page_tables=False, **kwargs):
        self.policy = policy
        self.page_elements = page_elements
        self.specialize_page_tables = specialize_page_tables
        self.plans = {}
        super().__init__(*args, **kwargs)

    def choose(self, remaining):
        for window, (act, panel) in self.window_slabs:
            if remaining > 0 and act + panel <= self.page_elements:
                return window, act, panel, "external" if self.policy.endswith("_external") else "single"
            if self.policy == "contiguous_lease":
                if remaining >= 2 and max(act, panel) <= self.page_elements:
                    return window, act, panel, "separate"
            else:
                act_pages = triton.cdiv(act, self.page_elements)
                panel_pages = triton.cdiv(panel, self.page_elements)
                if act_pages + panel_pages <= remaining:
                    return window, act, panel, "paged" if self.policy == "paged" else "external"
        return 0, 0, 0, "fallback"

    def make_forward(self, experts):
        index = self.layer_index
        fallback = super().make_forward(experts)
        weights = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)

        def layer(a, ids, probs):
            if not self.use_prefill:
                return fallback(a, ids, probs)
            arena, page_elements = self.arena, self.page_elements
            page_stride = arena.storage.stride(0)
            pages = arena.table[arena.visible:]
            window, act, panel, placement = self.choose(pages.numel())
            self.plans[index] = f"{window}:{placement}"
            if placement == "fallback":
                return run_output_workspace(a, ids, probs, weights, self.low, self.block_m, donate_input=True,
                                            external_scratch=self.shared_workspace)
            for start in range(0, a.shape[0], window):
                stop = min(start + window, a.shape[0])
                x, routes, weights_per_token = a[start:stop], ids[start:stop], probs[start:stop]
                if placement == "paged":
                    n_act = triton.cdiv(act, page_elements)
                    n_panel = triton.cdiv(panel, page_elements)
                    planned_route(x, routes, weights_per_token, weights, x, arena.storage, arena.storage,
                                  self.panel, self.block_m, page_elements=page_elements,
                                  activation_pages=pages[:n_act], panel_pages=pages[n_act:n_act + n_panel],
                                  specialize_page_tables=self.specialize_page_tables, page_stride=page_stride)
                elif placement == "separate":
                    planned_route(x, routes, weights_per_token, weights, x, arena.storage, arena.storage,
                                  self.panel, self.block_m, page_elements=page_elements,
                                  activation_slot=pages[0], panel_slot=pages[1], page_stride=page_stride)
                else:
                    external = placement == "external"
                    scratch = self.shared_workspace if external else arena.storage[0]
                    indexed = None if external else (pages[0], arena.storage.shape[0], page_stride)
                    lease = None if external or page_stride == page_elements else (scratch.storage_offset(), page_elements)
                    full_route_donor(x, routes, weights_per_token, weights, self.panel, self.block_m,
                                     scratch=scratch, indexed_scratch=indexed,
                                     pack_workspace=external and scratch is None, indexed_scratch_lease=lease)
            return a

        return layer


class PageLifetime(IndexedFutureArena):
    def __init__(self, bank, table, stream):
        super().__init__(bank, stream)
        self.table = table


@dataclass
class PagedPrefill:
    bank: torch.Tensor
    destinations: torch.Tensor
    table: torch.Tensor
    memberships: tuple
    indices: tuple
    prompt: torch.Tensor
    stream: torch.cuda.Stream
    graph: torch.cuda.CUDAGraph | None = None
    first: torch.Tensor | None = None
    token: torch.Tensor | None = None

    def compute(self, model, path):
        arena = PageLifetime(self.bank, self.table, self.stream)
        cache = Cache(layers=[IndexedPrefillLayer(self.destinations, self.table[layer], None, arena, layer)
                              for layer in range(self.table.numel())])
        path.use_prefill, path.arena = True, arena
        return prefill(model, self.prompt, cache=cache)

    def replay(self, index, prompt, length, overflow_index=None):
        if prompt.shape != self.prompt.shape or length != self.prompt.shape[-1] or overflow_index is not None:
            raise ValueError("Use the captured prompt length and a preassigned KV page lease")
        return self.replay_lease(self.indices[index], self.memberships[index], prompt, length)

    def replay_lease(self, indices, pages, prompt, length):
        with torch.cuda.stream(self.stream):
            self.table.copy_(indices, non_blocking=True)
            self.prompt.copy_(prompt)
            self.graph.replay()
            first_page, *rest = pages
            cache = bind_cache(self.destinations[first_page:first_page + 1], length,
                               (self.destinations[page] for page in rest))
            return self.first.clone(), Cohort(self.token.clone(), cache)


@dataclass
class PooledPrefill(PagedPrefill):
    host_table: torch.Tensor | None = None

    def prefill(self, model, path, _policy):
        path.page_elements = self.bank.shape[1]
        return self.compute(model, path)

    def replay(self, index, prompt, length, overflow_index=None):
        pages = overflow_index
        if (prompt.shape != self.prompt.shape or length != self.prompt.shape[-1]
                or pages is None or len(pages) != self.table.numel()
                or min(pages) < 0 or max(pages) >= self.bank.shape[0]):
            raise ValueError("Use the captured prompt shape and its active layer-page lease")
        ordered = sorted(pages)
        quanta = self.bank.shape[1] // self.bank.stride(0)
        if any(following - current < quanta for current, following in zip(ordered, ordered[1:])):
            raise ValueError("Distinct KV layers must own disjoint extents")
        # The queue joins this lane before reusing its pinned page selector.
        self.host_table.numpy()[:] = pages
        return self.replay_lease(self.host_table, pages, prompt, length)


def capture(model, path, lane):
    main = torch.cuda.current_stream()
    lane.stream.wait_stream(main)
    with torch.cuda.stream(lane.stream):
        lane.table.copy_(lane.indices[0])
        for _ in range(3):
            state, first = lane.compute(model, path)
            shape, token_shape = first.shape, state.token.shape
            del state, first
    lane.stream.synchronize()
    lane.first = torch.empty(shape, dtype=model.dtype, device=model.device)
    lane.token = torch.empty(token_shape, dtype=torch.int64, device=model.device)
    lane.stream.wait_stream(main)
    lane.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(lane.graph, stream=lane.stream):
        state, first = lane.compute(model, path)
        lane.first.copy_(first)
        lane.token.copy_(state.token)


def finish(model, first, state, history, expected, steps):
    history.extend(decode_step(model, state) for _ in range(len(history), steps))
    return history == expected[1] and prefix_digest(state, first) == expected[2]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--window-limit", type=int, choices=WINDOWS, default=2048)
    parser.add_argument("--single-prefill-graph", action="store_true")
    parser.add_argument("--specialize-page-tables", action="store_true",
                        help="Use direct page selectors for one-page operands and two-page combine")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.tokens, args.steps, args.cap_mib, args.repeats) < 1 or args.offset < 0:
        parser.error("Use positive lengths, repetitions and memory cap")
    if args.nsight and args.repeats < 2:
        parser.error("Keep a separate unprofiled replay when collecting Nsight")
    if args.specialize_page_tables and args.policy != "paged":
        parser.error("The page table specialization applies to the paged expert path")
    free, total = torch.cuda.mem_get_info()
    cap = args.cap_mib * 2**20
    if torch.cuda.get_allocator_backend() != "native" or cap + 512 * 2**20 > free:
        parser.error("Use the native CUDA allocator and free GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    row = {"policy": args.policy, "offset": args.offset, "tokens": args.tokens, "steps": args.steps,
           "cap_mib": args.cap_mib, "window_limit": args.window_limit, "prefill_policy": args.policy,
           "requested_slots": 2, "prefill_graphs": 1 if args.single_prefill_graph else 2,
           "specialize_page_tables": args.specialize_page_tables,
           "survivor_decode": "overlap", "status": "starting"}
    stage = "model"
    try:
        model, ids = load_inputs(args.model, args.corpus, args.offset + 2 * args.tokens)
        config = model.config
        row["model"] = config.model_type
        prompts = [prompt_batch(ids, args.offset + order * args.tokens, args.tokens, 1) for order in range(2)]
        oracle = json.loads(args.oracle.read_text())
        identity = {"model": config.model_type, "offset": args.offset, "tokens": args.tokens,
                    "steps": args.steps, "block_m": args.block_m}
        if any(oracle[k] != v for k, v in identity.items()) or oracle["prompts"] != [digest((p,)) for p in prompts]:
            raise ValueError("The oracle must match both prompt windows and model geometry")
        expected = oracle["outputs"]
        stages = config.num_hidden_layers
        heads = config.num_key_value_heads
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        length = args.tokens + args.steps
        shape = (2, 1, heads, length, head_dim)
        alignment = lcm(256, config.intermediate_size)
        page_elements = triton.cdiv(prod(shape), alignment) * alignment
        stage = "kv_storage"
        backing = torch.empty((2 * stages, page_elements), dtype=model.dtype, device=model.device)
        destinations = backing[:, :prod(shape)].unflatten(1, shape)
        row.update({"kv_backing_bytes": backing.nbytes, "page_bytes": backing.stride(0) * backing.element_size(),
                    "largest_free_extent_pages": 1, "exclusive_pages_per_request": stages})
        windows = tuple(window for window in WINDOWS if window <= min(args.window_limit, args.tokens))
        path = LayerPageExperts(model, args.block_m, args.tokens, int(args.low_mib * 2**20),
                                int(args.high_mib * 2**20), 256, windows, policy=args.policy,
                                page_elements=page_elements, specialize_page_tables=args.specialize_page_tables)
        if args.policy == "matched_external":
            _, act, panel, _ = path.choose(stages - 1)
            path.shared_workspace = backing.new_empty(max(act + panel, path.low.external_elements))
        row["external_scratch_bytes"] = 0 if path.shared_workspace is None else path.shared_workspace.nbytes
        memberships = tuple(tuple(range(lane, 2 * stages, 2)) for lane in range(2))
        indices = tuple(torch.tensor(membership, device=model.device, dtype=torch.int32) for membership in memberships)
        lanes = [PagedPrefill(backing, destinations, indices[0].clone(), memberships, indices,
                             prompts[0].clone(), torch.cuda.Stream()) for _ in range(row["prefill_graphs"])]
        arrival_lane = lanes[-1]
        decode_stream = torch.cuda.Stream() if args.single_prefill_graph else lanes[0].stream
        row["page_table_bytes"] = sum(t.nbytes for t in (*indices, *(lane.table for lane in lanes)))
        stage = "capture"
        for lane in lanes:
            capture(model, path, lane)
        row["layer_windows"] = "|".join(path.plans[index] for index in range(stages))
        row["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        path.use_prefill = False
        stage = "verify"
        for pair in ((0, 1), (1, 0)):
            first_in, old = lanes[0].replay(pair[0], prompts[0], args.tokens)
            lanes[0].stream.synchronize()
            if prefix_digest(old, first_in) != expected[0][0]:
                raise AssertionError("Incumbent prefill differs from the eager reference")
            (new_in, new), outputs, _, _, _ = replay_with_decode(
                model, arrival_lane, pair[1], prompts[1], args.tokens, decode_stream, [(0, old)], order="overlap",
            )
            _, token, logits = outputs[0]
            new_prefix = prefix_digest(new, new_in) == expected[1][0]
            with torch.cuda.stream(decode_stream):
                old_exact = finish(model, first_in, old, [digest((token, logits))], expected[0], args.steps)
                new_exact = finish(model, new_in, new, [], expected[1], args.steps)
            decode_stream.synchronize()
            if not new_prefix or not old_exact or not new_exact:
                raise AssertionError("A lease replay changed valid KV, logits or tokens")
            del old, new, first_in, new_in, outputs, token, logits
        row["exact_swaps"] = 2
        row["live_kv_unchanged"] = True
        row["verify_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["verify_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        stage = "replay"
        times = []
        for repeat in range(args.repeats):
            _, old = lanes[0].replay(0, prompts[0], args.tokens)
            lanes[0].stream.synchronize()
            profile = repeat == 0 and args.nsight
            tag = f"kv-indexed-arrival/{row['model']}/overlap/0"
            with capture_range(profile), torch.cuda.nvtx.range(tag) if profile else nullcontext():
                _, _, elapsed, first, survivors = replay_with_decode(
                    model, arrival_lane, 1, prompts[1], args.tokens, decode_stream, [(0, old)], order="overlap",
                )
            if profile:
                row["profiled_group_ms"], row["profiled_prefill_ms"] = elapsed, first
            else:
                times.append((elapsed, first, survivors[0]))
            del old
        for key, index in (("arrival_group_ms", 0), ("arrival_prefill_ms", 1), ("incumbent_decode_ms", 2)):
            row[key] = median(row[index] for row in times)
        row["status"] = "ok"
    except torch.OutOfMemoryError:
        row["status"] = f"oom_{stage}"
    row.update(cuda_memory())
    write_csv(args.output, [row])
    print(row.get("model", args.model.name), args.policy, row["status"], flush=True)


if __name__ == "__main__":
    main()
