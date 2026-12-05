"""Retain several independent exact prefill results under a native CUDA allocator limit."""

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from itertools import accumulate, chain
import json
from statistics import median
from pathlib import Path
import time

import torch
from transformers import AutoConfig
from transformers.cache_utils import Cache

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts, select_catalog
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_overlap import CapacityKVLayer
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance
from experiments.compact_moe_route.graph_kv_mapping import GraphKVMapping


MEMORY_MODES = ("private_external", "private_borrow", "shared_external", "shared_pool", "staging_copy", "tuned_fixed",
                "lane_pool", "staging_vmm", "staging_copy_last")
STAGING = ("staging_copy", "staging_vmm", "staging_copy_last")
STREAM_MODES = ("serialized_streams", "overlap_streams", "front_then_overlap", "priority_overlap")


@dataclass
class Slot:
    graph: torch.cuda.CUDAGraph
    buffer: torch.Tensor
    first: torch.Tensor
    state: Cohort
    storage: torch.Tensor


def prefill_digest(state, logits):
    kv = (value for layer in state.cache.layers for value in (layer.keys, layer.values))
    return digest((state.token, logits, *kv))


def decode_step(model, state):
    logits = advance(model, state)
    return digest((state.token, logits))


def bind_cache(storage, length, overflow=()):
    capacity = storage.shape[-2]
    layers = []
    for pair in chain(storage, overflow):
        layer = CapacityKVLayer(capacity)
        layer.bind_storage(pair[0], pair[1])
        layer.keys = pair[0][..., :length, :]
        layer.values = pair[1][..., :length, :]
        layers.append(layer)
    return Cache(layers=layers)


def capture_slot(model, path, prompt, policy, capacity, storage, output_shapes, stream, pool):
    input_buffer = prompt.clone()
    first = torch.empty(output_shapes[0], device=prompt.device, dtype=model.dtype)
    token = torch.empty(output_shapes[1], device=prompt.device, dtype=torch.int64)
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        state, output = cached_prefill(model, path, input_buffer, policy, capacity, storage)
        first.copy_(output)
        token.copy_(state.token)
    return Slot(graph, input_buffer, first, Cohort(token, state.cache), storage)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--panel-width", type=int, required=True)
    parser.add_argument("--windows", type=int, nargs="+")
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--mode", choices=MEMORY_MODES, required=True)
    parser.add_argument("--offset", type=int, default=188416)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--prompt-lengths", type=int, nargs="+",
                        help="Generate reference digests for contiguous prompts of the listed lengths")
    parser.add_argument("--output-lengths", type=int, nargs="+",
                        help="Generate a variable number of tokens per reference, including the prefill token")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--catalog-reference", type=Path)
    parser.add_argument("--catalog-cap-bytes", type=int)
    parser.add_argument("--replay", choices=("single_stream", *STREAM_MODES))
    parser.add_argument("--profile-replay", action="store_true")
    parser.add_argument("--capture-streams", choices=("per_slot", "shared"), default="per_slot")
    parser.add_argument("--blas-workspace-bytes", type=int)
    parser.add_argument("--fast-slots", type=int)
    parser.add_argument("--fast-start", type=int, default=0)
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--slot-lanes", type=int, nargs="+")
    parser.add_argument("--staging-borrow", action="store_true")
    oracle_options = parser.add_mutually_exclusive_group(required=True)
    oracle_options.add_argument("--oracle", type=Path)
    oracle_options.add_argument("--oracle-mode", action="store_true")
    args = parser.parse_args()
    if min(args.slots, args.cap_mib, args.tokens, args.steps) < 1 or args.offset < 0:
        parser.error("Use positive cap and workload lengths with a valid offset")
    if args.prompt_lengths is not None and (
        not args.oracle_mode or len(args.prompt_lengths) != args.slots or min(args.prompt_lengths) < 1
    ):
        parser.error("Specify one positive prompt length per oracle slot")
    if args.output_lengths is not None and (
        not args.oracle_mode or len(args.output_lengths) != args.slots
        or min(args.output_lengths) < 2 or max(args.output_lengths) > args.steps + 1
    ):
        parser.error("Specify 2 through steps+1 output tokens for each oracle slot")
    if args.replay in STREAM_MODES and args.mode in (
        "shared_external", "shared_pool", *STAGING,
    ):
        parser.error("Per-slot streams require independent graph pools and workspace")
    if args.staging_borrow and args.mode not in STAGING:
        parser.error("The staging workspace option requires a staging mode")
    if args.profile_replay and args.replay is None:
        parser.error("Specify the replay schedule for the profiler")
    if args.blas_workspace_bytes is not None:
        if args.blas_workspace_bytes < 0:
            parser.error("Use a nonnegative BLAS workspace size")
        torch.backends.cuda.cublas_workspace_size(args.blas_workspace_bytes)
        torch.backends.cuda.cublaslt_workspace_size(args.blas_workspace_bytes)
    fast_slots = args.fast_slots or 0
    if not 0 <= fast_slots <= args.slots or (
        args.fast_slots is not None and args.mode not in ("private_borrow", "lane_pool")
    ):
        parser.error("Hybrid graph counts require a borrowing graph policy and must fit the requested slots")
    if not 0 <= args.fast_start < args.slots:
        parser.error("Fast graph placement must start within the requested slots")
    if (args.lanes is not None) != (args.mode == "lane_pool"):
        parser.error("Specify the lane count with lane_pool")
    if args.lanes is not None and (
        not 1 <= args.lanes <= args.slots or args.replay not in STREAM_MODES or args.capture_streams != "per_slot"
    ):
        parser.error("Graph lanes require stream replay and at most one lane per request")
    if args.lanes is not None:
        slot_lanes = args.slot_lanes or [i % args.lanes for i in range(args.slots)]
        if len(slot_lanes) != args.slots or set(slot_lanes) != set(range(args.lanes)):
            parser.error("Assign every slot to a valid lane and use every lane")
    elif args.slot_lanes is not None:
        parser.error("Slot lane assignment requires lane_pool")
    if (args.mode == "tuned_fixed" or fast_slots) and not args.oracle_mode and (
        not args.catalog_reference or not args.catalog_cap_bytes
    ):
        parser.error("A tuned fixed graph requires a development catalog and its eager cap")
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("Use the native PyTorch allocator for hard-cap experiments")
    free, total = torch.cuda.mem_get_info()
    cap = args.cap_mib * 2**20
    row = {
        "checkpoint": args.model.name, "model": None, "mode": args.mode, "offset": args.offset,
        "cap_bytes": cap, "device_free_at_admission": free, "device_total": total, "requested_slots": args.slots,
        "prompt_tokens": args.tokens, "decode_steps": args.steps, "status": "not_started", "graph_policy": None,
        "graphs_captured": 0, "prefills_enqueued": 0, "prefixes_retained_exact": 0,
        "continuations_exact": 0, "prefill_wall_ms": None, "prefill_gpu_ms": None,
        "decode_wall_ms": None, "decode_gpu_ms": None, "graph_pools": None, "graph_pool_reserved_bytes": None,
        "outside_kv_bytes": 0, "external_workspace_bytes": 0, "post_warmup_reserved_bytes": None,
        "peak_allocated_bytes": None, "peak_reserved_bytes": None, "peak_active_bytes": None,
        "allocator_retries": None, "allocator_ooms": None,
    }
    if args.replay is not None:
        row.update({"replay": args.replay, "profile_replay": args.profile_replay,
                    "capture_streams": args.capture_streams if args.replay in STREAM_MODES else "shared",
                    "first_prefill_ready_ms": None,
                    "prefill_ready_p50_ms": None, "last_prefill_ready_ms": None})
    if args.blas_workspace_bytes is not None:
        row["blas_workspace_bytes"] = args.blas_workspace_bytes
    if args.mode in STAGING:
        row["staging_borrow"] = args.staging_borrow
    if args.fast_slots is not None:
        row.update({"fast_slots": fast_slots, "fast_start": args.fast_start})
    if args.catalog_reference is not None and (args.fast_slots is not None or args.lanes is not None):
        row.update({"catalog_reference": args.catalog_reference.name, "catalog_cap_bytes": args.catalog_cap_bytes})
    if args.lanes is not None:
        row.update({"lanes": args.lanes, "slot_lanes": "|".join(map(str, slot_lanes)), "capture_streams": "per_lane"})
    if cap + 512 * 2**20 > free:
        row["status"] = "headroom"
        write_csv(args.output, [row])
        return
    stage = "load"
    owned = ExitStack()
    mapping = None
    try:
        lengths = args.prompt_lengths or [args.tokens] * args.slots
        length = max(lengths)
        capacity = length + args.steps
        if args.mode == "staging_vmm" and not args.oracle_mode:
            config = AutoConfig.from_pretrained(args.model, local_files_only=True)
            kv_shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, capacity,
                        getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)
            stage = "vmm_storage"
            mapping = GraphKVMapping(kv_shape, args.slots)
            row.update({"vmm_granularity_bytes": mapping.page_bytes, "vmm_physical_bytes": 0,
                        "vmm_target_physical_bytes": mapping.physical_bytes})
            if mapping.physical_bytes >= cap:
                raise torch.OutOfMemoryError("Requested VMM arenas exceed the experiment cap")
            owned.enter_context(mapping)
            row["vmm_physical_bytes"] = mapping.physical_bytes
            row["native_cap_bytes"] = cap - mapping.physical_bytes
        torch.cuda.set_per_process_memory_fraction(row.get("native_cap_bytes", cap) / total)
        stage = "load"
        *offsets, end = accumulate(lengths, initial=args.offset)
        model, ids = load_inputs(args.model, args.corpus, end)
        row["model"] = model.config.model_type
        if capacity > model.config.max_position_embeddings:
            raise ValueError("The prompt plus decode exceeds this checkpoint context")
        windows = (tuple(sorted(set(args.windows), reverse=True)) if args.windows else
                   tuple(w for w in (2048, 1024, 512) if w <= length))
        if not windows or windows[-1] < 1 or windows[0] > length:
            raise ValueError("Large windows must be positive and fit the prompt")
        if args.windows or args.fast_slots is not None or args.lanes is not None:
            row.update({"panel_width": args.panel_width, "windows": "|".join(map(str, windows))})
        path = KVArenaExperts(model, args.block_m, length, int(args.low_mib * 2**20),
                              int(args.high_mib * 2**20), args.panel_width, windows)
        borrow = args.mode in ("private_borrow", "lane_pool") or args.staging_borrow
        policy = "arena_big_borrow" if borrow else "arena_big_same_schedule"
        tuned = None
        if (args.mode == "tuned_fixed" or fast_slots) and not args.oracle_mode:
            selected = select_catalog(args.catalog_reference, offsets, length,
                                      args.steps, args.block_m, model.config.model_type, args.catalog_cap_bytes)
            tuned = next((mode for mode, _ in selected if mode.startswith("fixed_arena_")), "arena_uniform")
            if tuned.startswith("fixed_"):
                path.fixed_shapes[tuned] = tuple(map(int, tuned.rsplit("_", 1)[-1].split("x")))
            if args.mode == "tuned_fixed":
                policy = tuned
        slot_policies = [tuned if tuned and (i - args.fast_start) % args.slots < fast_slots else policy
                         for i in range(args.slots)]
        row["graph_policy"] = "|".join(dict.fromkeys(slot_policies))
        if args.fast_slots is not None or args.lanes is not None:
            row["slot_policies"] = "|".join(slot_policies)
        stage = "oracle"
        prompts = [prompt_batch(ids, offset, size, 1) for offset, size in zip(offsets, lengths, strict=True)]
        prompt_hashes = [digest((p,)) for p in prompts]
        assert len(set(prompt_hashes)) == args.slots
        if args.fast_slots is not None or args.lanes is not None:
            row["slot_prompts"] = "|".join(prompt_hashes)
        fingerprint = {"model": model.config.model_type, "offset": args.offset, "tokens": length,
                       "steps": args.steps, "block_m": args.block_m}
        if args.blas_workspace_bytes is not None:
            fingerprint["blas_workspace_bytes"] = args.blas_workspace_bytes
        if args.oracle_mode:
            if args.prompt_lengths is not None:
                fingerprint["prompt_lengths"] = lengths
            output_lengths = args.output_lengths or [args.steps + 1] * args.slots
            if args.output_lengths is not None:
                fingerprint["output_lengths"] = output_lengths
            expected = []
            preceding = length
            for p, size, output_length in zip(prompts, lengths, output_lengths, strict=True):
                if size != preceding:
                    path.set_prefill_shape(size, tuple(w for w in windows if w <= size))
                    preceding = size
                state, first = cached_prefill(model, path, p, "layer_append", capacity)
                prefix = prefill_digest(state, first)
                path.use_prefill = False
                steps = [decode_step(model, state) for _ in range(output_length - 1)]
                tail = prefill_digest(state, first)
                expected.append((prefix, steps, tail))
                del state, first
            args.output.write_text(json.dumps({**fingerprint, "prompts": prompt_hashes,
                                              "outputs": expected}, indent=2) + "\n")
            print(f"{model.config.model_type}: wrote exact reference for {args.slots} slots", flush=True)
            return
        reference = json.loads(args.oracle.read_text())
        if (any(reference[key] != value for key, value in fingerprint.items())
                or reference.get("blas_workspace_bytes") != args.blas_workspace_bytes
                or reference["prompts"][:args.slots] != prompt_hashes
                or len(reference["outputs"]) < args.slots):
            raise ValueError("Oracle must match the measured checkpoint and token windows")
        expected = reference["outputs"][:args.slots]
        stage = "warmup"
        if args.lanes is not None:
            capture_streams = [torch.cuda.Stream(priority=-1 if args.replay == "priority_overlap" and
                                                  i == slot_lanes[0] else 0) for i in range(args.lanes)]
            streams = [capture_streams[lane] for lane in slot_lanes]
            capture_assignments = slot_lanes
        else:
            streams = ([torch.cuda.Stream(priority=-1 if args.replay == "priority_overlap" and i == 0 else 0)
                        for i in range(args.slots)] if args.replay in STREAM_MODES else [])
            capture_streams = streams if streams and args.capture_streams == "per_slot" else [torch.cuda.Stream()]
            capture_assignments = [i if len(capture_streams) > 1 else 0 for i in range(args.slots)]
        for i, stream in enumerate(capture_streams):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                choices = dict.fromkeys(choice for j, choice in enumerate(slot_policies) if capture_assignments[j] == i)
                for choice in choices:
                    for _ in range(3 if i == 0 else 1):
                        backing = mapping.retained[0] if mapping is not None else None
                        state, first = cached_prefill(model, path, prompts[0], choice, capacity, backing)
                        shape = state.cache.layers[0].arena.storage.shape
                        output_shapes = first.shape, state.token.shape
                        del state, first
            stream.synchronize()
        torch.cuda.empty_cache()
        row["post_warmup_reserved_bytes"] = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()

        stage = "capture"
        if args.mode == "shared_external":
            path.shared_workspace = torch.empty(path.window_elements[0][1], device="cuda", dtype=model.dtype)
            row["external_workspace_bytes"] = path.shared_workspace.nbytes
        if args.lanes is not None or args.mode == "shared_pool":
            pools = [torch.cuda.graph_pool_handle() for _ in capture_streams]
        else:
            pools = [None] * len(capture_streams)
        slots = []
        count_graphs = 1 if args.mode in STAGING else args.slots
        for i, prompt in enumerate(prompts[:count_graphs]):
            stream_index = capture_assignments[i]
            stream = capture_streams[stream_index]
            # Pool reuse is valid because each lane replays in capture order on its own stream.
            stage = "slot_storage"
            if mapping is not None and (mapping.shape != shape or model.dtype != torch.float16):
                raise ValueError("VMM KV tensor must match the model's initialized FP16 arena")
            with (mapping.staging(i, stream) if mapping is not None else
                  nullcontext(torch.empty(shape, device="cuda", dtype=model.dtype))) as storage:
                if mapping is None:
                    row["outside_kv_bytes"] += storage.nbytes
                stage = "capture"
                slot = capture_slot(model, path, prompt, slot_policies[i], capacity, storage, output_shapes,
                                    stream, pools[stream_index])
            slots.append(slot)
            row["graphs_captured"] = len(slots)
        pool_ids = {slot.graph.pool() for slot in slots}
        row["graph_pools"] = len(pool_ids)
        row["graph_pool_reserved_bytes"] = sum(
            part["total_size"] for graph_pool in pool_ids
            for part in torch.cuda.memory_snapshot(mempool_id=graph_pool, include_traces=False)
        )

        if args.mode in STAGING:
            stage = "retain_storage"
            staging = slots[0]
            retained = []
            for i in range(len(prompts)):
                if args.mode == "staging_copy_last" and i == len(prompts) - 1:
                    state = Cohort(staging.state.token, bind_cache(staging.storage, length))
                    retained.append((staging.storage, staging.first, state))
                    continue
                storage = mapping.retained[i] if mapping is not None else torch.empty_like(staging.storage)
                row["outside_kv_bytes"] += storage.nbytes
                first = torch.empty_like(staging.first)
                token = torch.empty_like(staging.state.token)
                retained.append((storage, first, Cohort(token, bind_cache(storage, length))))
        else:
            retained = [(slot.storage, slot.first, slot.state) for slot in slots]
        ranges = sorted((s.data_ptr(), s.data_ptr() + s.nbytes) for s, _, _ in retained)
        assert all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:]))
        stage = "prefill"
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ready = [torch.cuda.Event(enable_timing=True) for _ in retained] if args.replay else []
        trace_label = f"kv-graph-prefill/{row['model']}/{args.mode}/{args.replay}/{args.slots}"
        staging_released = []
        if mapping is not None:
            mapping.reset_timing()

        def replay_graph(graph, index):
            label = f"kv-graph-slot/{index}"
            with torch.cuda.nvtx.range(label) if args.profile_replay else nullcontext():
                graph.replay()

        with capture_range(args.profile_replay):
            with torch.cuda.nvtx.range(trace_label) if args.profile_replay else nullcontext():
                t0 = time.perf_counter()
                begin.record()
                if args.mode in STAGING:
                    launch_stream = capture_streams[0]
                    launch_stream.wait_event(begin)
                    for i, (prompt, (storage, first, state)) in enumerate(zip(prompts, retained, strict=True)):
                        with (mapping.staging(i, launch_stream) if mapping is not None else nullcontext()):
                            with torch.cuda.stream(launch_stream):
                                staging.buffer.copy_(prompt)
                                replay_graph(staging.graph, i)
                                if storage is not staging.storage:
                                    if mapping is None:
                                        storage[..., :length, :].copy_(staging.storage[..., :length, :])
                                    first.copy_(staging.first)
                                    state.token.copy_(staging.state.token)
                                if ready:
                                    ready[i].record()
                        if mapping is not None:
                            staging_released.append((time.perf_counter() - t0) * 1000)
                        row["prefills_enqueued"] += 1
                    torch.cuda.current_stream().wait_stream(launch_stream)
                elif streams:
                    for i, (slot, execute_stream) in enumerate(zip(slots, streams, strict=True)):
                        with torch.cuda.stream(execute_stream):
                            execute_stream.wait_event(begin)
                            if args.replay == "serialized_streams" and i:
                                execute_stream.wait_event(ready[i - 1])
                            elif args.replay == "front_then_overlap" and i:
                                execute_stream.wait_event(ready[0])
                            replay_graph(slot.graph, i)
                            ready[i].record(execute_stream)
                        row["prefills_enqueued"] += 1
                    for event in ready:
                        torch.cuda.current_stream().wait_event(event)
                else:
                    for i, slot in enumerate(slots):
                        replay_graph(slot.graph, i)
                        if ready:
                            ready[i].record()
                        row["prefills_enqueued"] += 1
                end.record()
                end.synchronize()
                row["prefill_wall_ms"] = (time.perf_counter() - t0) * 1000
        row["prefill_gpu_ms"] = begin.elapsed_time(end)
        if mapping is not None:
            row.update({"vmm_map_cpu_ms": mapping.map_seconds * 1000, "vmm_unmap_cpu_ms": mapping.unmap_seconds * 1000,
                        "vmm_stream_wait_cpu_ms": mapping.wait_seconds * 1000,
                        "vmm_slot_released_wall_ms": "|".join(map(str, staging_released))})
        if ready:
            times = [begin.elapsed_time(event) for event in ready]
            row.update({"first_prefill_ready_ms": min(times), "prefill_ready_p50_ms": median(times),
                        "last_prefill_ready_ms": max(times)})
            if args.fast_slots is not None or args.lanes is not None:
                row["head_prefill_ready_ms"] = times[0]
                row["slot_prefill_ready_ms"] = "|".join(map(str, times))
        stage = "verify_prefix"
        for (_, first, state), (expect, _, _) in zip(retained, expected, strict=True):
            if prefill_digest(state, first) == expect:
                row["prefixes_retained_exact"] += 1
        stage = "decode"
        path.use_prefill = False
        decode_log = [[] for _ in retained]
        t0 = time.perf_counter()
        begin.record()
        for _ in range(args.steps):
            for index, (_, _, state) in enumerate(retained):
                logits = advance(model, state)
                decode_log[index].append((state.token, logits))
        end.record()
        end.synchronize()
        row["decode_wall_ms"] = (time.perf_counter() - t0) * 1000
        row["decode_gpu_ms"] = begin.elapsed_time(end)
        stage = "verify_decode"
        for (_, first, state), observed, (_, steps, tail) in zip(retained, decode_log, expected, strict=True):
            if [digest(pair) for pair in observed] == steps and prefill_digest(state, first) == tail:
                row["continuations_exact"] += 1
        row["status"] = "ok" if row["prefixes_retained_exact"] == row["continuations_exact"] == args.slots else "mismatch"
    except torch.OutOfMemoryError:
        row["status"] = f"oom_{stage}"
    finally:
        owned.close()
    row.update(cuda_memory())
    if mapping is not None and row["vmm_physical_bytes"]:
        row["combined_peak_reserved_bytes"] = row["peak_reserved_bytes"] + row["vmm_physical_bytes"]
    write_csv(args.output, [row])
    print(f"{row['model']}: {args.mode}, {args.slots} retained slots, {args.cap_mib} MiB: {row['status']}", flush=True)


if __name__ == "__main__":
    main()
