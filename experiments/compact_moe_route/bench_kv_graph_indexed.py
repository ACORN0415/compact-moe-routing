"""Replay a prefill graph into a device-selected request KV slot."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, DynamicLayer

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, decode_step, prefill_digest
from experiments.compact_moe_route.bench_kv_graph_mixed_service import pool_reserved
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill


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

    def __init__(self, storage, stream):
        self.storage, self.stream = storage, stream
        self.visible = 0

    def mark_written(self, index):
        if index != self.visible or torch.cuda.current_stream(self.storage.device) != self.stream:
            raise ValueError("Indexed KV writes must use the owning stream in layer order")
        self.visible += 1

    def scratch_after(self, layer, size):
        if layer + 1 != self.visible or torch.cuda.current_stream(self.storage.device) != self.stream:
            raise ValueError("Only the owning stream can borrow the selected request's future layers")
        return self.storage[0, self.visible:].view(-1)[:size]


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
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--mode", choices=("direct", "one_layer_staging"), required=True)
    parser.add_argument("--prefill-policy", choices=("arena_uniform", "arena_big_borrow", "arena_big_same_schedule"),
                        default="arena_uniform")
    parser.add_argument("--match-static-output-copies", action="store_true",
                        help="Copy logits and token inside the graph as in the static-slot control")
    parser.add_argument("--slots", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cut", type=int, default=4)
    parser.add_argument("--victim", type=int, default=0)
    parser.add_argument("--offset", type=int, default=237568)
    parser.add_argument("--nsight", action="store_true", help="Profile only the replacement prefill")
    args = parser.parse_args()
    if (min(args.slots, args.tokens, args.steps, args.cap_mib) < 1 or args.offset < 0
            or not 0 < args.cut < args.steps or not 0 <= args.victim < args.slots):
        parser.error("Use positive workload lengths, capacity, and a valid offset")
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("Use the native allocator for capacity experiments")
    cap = args.cap_mib * 2**20
    free, total = torch.cuda.mem_get_info()
    row = {"checkpoint": args.model.name, "mode": args.mode, "offset": args.offset, "cap_mib": args.cap_mib,
           "device_free_at_admission": free, "requested_slots": args.slots, "tokens": args.tokens,
           "steps": args.steps, "retired_slot": args.victim, "retired_after_steps": args.cut,
           "prefill_policy": args.prefill_policy, "packed_slots": True,
           "match_static_output_copies": args.match_static_output_copies, "status": "headroom"}
    if cap + 512 * 2**20 > free:
        write_csv(args.output, [row])
        return
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    stage = "load"
    try:
        length, cap_tokens = args.tokens, args.tokens + args.steps
        count = args.slots + 1
        model, ids = load_inputs(args.model, args.corpus, args.offset + count * length)
        row["model"] = model.config.model_type
        config = model.config
        if cap_tokens > config.max_position_embeddings:
            raise ValueError("Workload exceeds the checkpoint context")
        windows = tuple(w for w in (2048, 1536, 1024, 768, 512) if w <= length)
        if args.prefill_policy != "arena_uniform" and not windows:
            raise ValueError("The large expert policy requires at least 512 prefill tokens")
        path = KVArenaExperts(model, args.block_m, length, int(args.low_mib * 2**20),
                              int(args.high_mib * 2**20), 256, windows)
        prompts = [prompt_batch(ids, args.offset + i * length, length, 1) for i in range(count)]
        ref = json.loads(args.oracle.read_text())
        fingerprint = {"model": row["model"], "offset": args.offset, "tokens": length,
                       "steps": args.steps, "block_m": args.block_m}
        if (any(ref[k] != v for k, v in fingerprint.items()) or ref.get("blas_workspace_bytes") is not None
                or ref["prompts"][:count] != [digest((p,)) for p in prompts] or len(ref["outputs"]) < count):
            raise ValueError("Oracle must match all original and replacement prompts")
        expected = ref["outputs"][:count]
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        arena_shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, cap_tokens, head_dim)
        stage = "slot_storage"
        storage = torch.empty((args.slots, *arena_shape), device="cuda", dtype=model.dtype)
        staging = torch.empty(arena_shape[1:], device="cuda", dtype=model.dtype) if args.mode == "one_layer_staging" else None
        source = prompts[0].clone()
        slot = torch.zeros((), device="cuda", dtype=torch.int32)
        row["durable_kv_bytes"] = storage.nbytes
        row["attention_staging_bytes"] = staging.nbytes if staging is not None else 0
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        if args.prefill_policy == "arena_big_borrow":
            path.indexed_scratch = slot, args.slots, storage.stride(0)

        def indexed_prefill():
            arena = None if args.prefill_policy == "arena_uniform" else IndexedFutureArena(storage, stream)
            cache = Cache(layers=[IndexedPrefillLayer(storage[:, i], slot, staging, arena, i)
                                  for i in range(arena_shape[0])])
            path.use_prefill = True
            path.mode, path.arena = args.prefill_policy, arena
            return prefill(model, source, cache=cache)

        stage = "capture"
        with torch.cuda.stream(stream):
            for _ in range(3):
                warm, logits = indexed_prefill()
                output_shapes = logits.shape, warm.token.shape
                del warm, logits
        stream.synchronize()
        if args.match_static_output_copies:
            first = torch.empty(output_shapes[0], device=source.device, dtype=model.dtype)
            token = torch.empty(output_shapes[1], device=source.device, dtype=torch.int64)
            stream.wait_stream(torch.cuda.current_stream())
        torch.cuda.empty_cache()
        row["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph = torch.cuda.CUDAGraph()
        t0 = perf_counter()
        with torch.cuda.graph(graph, stream=stream):
            captured, logit = indexed_prefill()
            if args.match_static_output_copies:
                first.copy_(logit)
                token.copy_(captured.token)
            else:
                first, token = logit, captured.token
            del captured, logit
        row["capture_build_ms"] = 1000 * (perf_counter() - t0)
        row["graph_pool_bytes"] = pool_reserved(graph)
        row["graphs_captured"] = 1
        row["kv_relocation_bytes"] = 0

        def replay(index, prompt):
            with torch.cuda.stream(stream):
                destination = storage[index]
                slot.fill_(index)
                source.copy_(prompt)
                graph.replay()
                return first.clone(), Cohort(token.clone(), bind_cache(destination, length))

        stage = "prefill"
        with torch.cuda.stream(stream):
            storage.fill_(float("nan"))
        stream.synchronize()
        t0 = perf_counter()
        retained = [replay(i, p) for i, p in enumerate(prompts[:args.slots])]
        stream.synchronize()
        row["prefill_wall_ms"] = 1000 * (perf_counter() - t0)
        row["prefixes_exact"] = sum(prefill_digest(state, out) == expected[i][0]
                                     for i, (out, state) in enumerate(retained))
        stage = "first_decode"
        path.use_prefill = False
        initial = [[] for _ in retained]
        for _ in range(args.cut):
            for log, (_, state) in zip(initial, retained, strict=True):
                log.append(decode_step(model, state))
        row["initial_decode_exact"] = sum(log == expected[i][1][:args.cut] for i, log in enumerate(initial))
        stage = "replacement"
        survivors = tuple((first, state) for i, (first, state) in enumerate(retained) if i != args.victim)
        survivor_digests = tuple(prefill_digest(state, first) for first, state in survivors)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            storage[args.victim].fill_(float("nan"))
        stream.synchronize()
        label = f"kv-expert-scratch/{row['model']}/{args.mode}/{args.prefill_policy}"
        with capture_range(args.nsight), torch.cuda.nvtx.range(label) if args.nsight else nullcontext():
            t0 = perf_counter()
            retained[args.victim] = replay(args.victim, prompts[-1])
            stream.synchronize()
            row["replacement_wall_ms"] = 1000 * (perf_counter() - t0)
        row["live_kv_unchanged"] = survivor_digests == tuple(prefill_digest(s, logit) for logit, s in survivors)
        out, state = retained[args.victim]
        row["replacement_prefix_exact"] = prefill_digest(state, out) == expected[-1][0]
        stage = "continuations"
        exact = 0
        for slot_index, (out, state) in enumerate(retained):
            replaced = slot_index == args.victim
            target = expected[-1] if replaced else expected[slot_index]
            generated = [] if replaced else initial[slot_index]
            generated.extend(decode_step(model, state) for _ in range(args.steps - len(generated)))
            exact += generated == target[1] and prefill_digest(state, out) == target[2]
        row["continuations_exact"] = exact
        row["status"] = ("ok" if row["prefixes_exact"] == row["initial_decode_exact"] == exact == args.slots
                         and row["replacement_prefix_exact"] and row["live_kv_unchanged"] else "mismatch")
    except torch.OutOfMemoryError:
        row["status"] = f"oom_{stage}"
    row.update(cuda_memory())
    write_csv(args.output, [row])
    print(f"{row.get('model')}: {args.mode}, {row['status']}", flush=True)


if __name__ == "__main__":
    main()
