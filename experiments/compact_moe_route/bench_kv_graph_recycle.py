"""Admit a new captured prefill when a nonfinal live KV request retires."""

import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoConfig

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_arena_graph import cached_prefill
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArenaExperts
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, capture_slot, decode_step, prefill_digest
from experiments.compact_moe_route.bench_kv_graph_mixed_service import pool_reserved
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_workspace import Cohort
from experiments.compact_moe_route.graph_kv_mapping import GraphKVMapping


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--mode", choices=("copy", "copy_last", "pool", "remap"), required=True)
    parser.add_argument("--prefill-policy", choices=("arena_uniform", "arena_big_borrow", "arena_big_same_schedule"),
                        default="arena_big_borrow")
    parser.add_argument("--packed-slots", action="store_true", help="Allocate request slots as one contiguous tensor")
    parser.add_argument("--offset", type=int, default=237568)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cut", type=int, default=4)
    parser.add_argument("--slots", type=int, default=5)
    parser.add_argument("--victim", type=int, default=0)
    parser.add_argument("--nsight", action="store_true", help="Profile only the replacement prefill")
    args = parser.parse_args()
    if not (0 < args.cut < args.steps and 0 <= args.victim < args.slots and args.slots >= 2
            and args.tokens > 0 and args.cap_mib > 0 and args.offset >= 0 and 0 < args.low_mib < args.high_mib):
        parser.error("Use a valid retirement step, slot, memory cap and prompt length")
    if args.packed_slots and args.mode == "remap":
        parser.error("Packed native slots and driver-remapped storage are different allocations")
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("Use the native allocator for the capacity comparison")
    cap = args.cap_mib * 2**20
    free, total = torch.cuda.mem_get_info()
    row = {"mode": args.mode, "prefill_policy": args.prefill_policy, "packed_slots": args.packed_slots,
           "checkpoint": args.model.name,
           "offset": args.offset, "prompt_tokens": args.tokens,
           "slots": args.slots, "retired_slot": args.victim, "retired_after_steps": args.cut,
           "steps": args.steps, "cap_bytes": cap, "device_free_at_admission": free, "status": "headroom"}
    if cap + 512 * 2**20 > free:
        write_csv(args.output, [row])
        return
    reference = json.loads(args.oracle.read_text())
    length, capacity = args.tokens, args.tokens + args.steps
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    shape = (config.num_hidden_layers, 2, 1, config.num_key_value_heads, capacity,
             getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)
    row["model"] = config.model_type
    fingerprint = {"model": config.model_type, "offset": args.offset, "tokens": length,
                   "steps": args.steps, "block_m": args.block_m}
    if any(reference[k] != v for k, v in fingerprint.items()) or reference.get("blas_workspace_bytes") is not None:
        raise ValueError("Oracle must use this workload and the default BLAS workspace")
    offsets = tuple(args.offset + i * length for i in range(args.slots + 1))
    expected = reference["outputs"][:len(offsets)]
    if len(expected) != len(offsets):
        raise ValueError("Oracle must include the replacement prompt")
    row["vmm_physical_bytes"] = 0
    stage = "setup"
    with ExitStack() as owned:
        try:
            mapping = None
            if args.mode == "remap":
                mapping = GraphKVMapping(shape, args.slots)
                if mapping.physical_bytes >= cap:
                    raise torch.OutOfMemoryError("Requested VMM arenas exceed the experiment cap")
                owned.enter_context(mapping)
                row["vmm_physical_bytes"] = mapping.physical_bytes
            torch.cuda.set_per_process_memory_fraction((cap - row["vmm_physical_bytes"]) / total)
            torch.cuda.reset_peak_memory_stats()
            model, ids = load_inputs(args.model, args.corpus, offsets[-1] + length)
            if capacity > model.config.max_position_embeddings or model.dtype != torch.float16:
                raise ValueError("Expected an FP16 checkpoint with sufficient context")
            prompts = [prompt_batch(ids, offset, length, 1) for offset in offsets]
            if [digest((p,)) for p in prompts] != reference["prompts"][:len(offsets)]:
                raise ValueError("Oracle prompts do not match")
            stage = "arena"
            if mapping is not None:
                arenas = mapping.retained
            elif args.packed_slots:
                arenas = torch.empty((args.slots, *shape), device="cuda", dtype=model.dtype).unbind(0)
            else:
                arenas = tuple(torch.empty(shape, device="cuda", dtype=model.dtype) for _ in range(args.slots))
            staging = torch.empty_like(arenas[0]) if args.mode == "copy" else arenas[-1]
            windows = tuple(w for w in (2048, 1536, 1024, 768, 512) if w <= length)
            if not windows:
                raise ValueError("Use at least 512 prefill tokens")
            path = KVArenaExperts(model, args.block_m, length, int(args.low_mib * 2**20),
                                  int(args.high_mib * 2**20), 256, windows)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            policy = args.prefill_policy
            stage = "capture"
            with torch.cuda.stream(stream):
                for _ in range(3):
                    state, first = cached_prefill(model, path, prompts[0], policy, capacity, arenas[0])
                    output_shapes = first.shape, state.token.shape
                    del state, first
            stream.synchronize()
            torch.cuda.empty_cache()
            row["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            row["setup_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            capture_start = perf_counter()
            if args.mode == "pool":
                # All captures are independent and replay serially. Their durable KV, logits and tokens live outside the pool.
                pool = torch.cuda.graph_pool_handle()
                slots = tuple(capture_slot(model, path, prompt, policy, capacity, target, output_shapes, stream, pool)
                              for prompt, target in zip(prompts, arenas))
            else:
                with (mapping.staging(0, stream) if mapping is not None else nullcontext(staging)) as backing:
                    slots = (capture_slot(model, path, prompts[0], policy, capacity, backing, output_shapes, stream, None),)
            row["capture_build_ms"] = 1000 * (perf_counter() - capture_start)
            row["graphs_captured"] = len(slots)
            row["graph_pool_bytes"] = pool_reserved(slots[0].graph)
            retained = {}

            def admit(index, prompt, destination):
                slot = slots[index] if args.mode == "pool" else slots[0]
                with (mapping.staging(index, stream) if mapping is not None else nullcontext()):
                    with torch.cuda.stream(stream):
                        slot.buffer.copy_(prompt)
                        slot.graph.replay()
                        if args.mode in ("copy", "copy_last") and destination is not staging:
                            destination[..., :length, :].copy_(staging[..., :length, :])
                        first = slot.first.clone()
                        token = slot.state.token.clone()
                return first, Cohort(token, bind_cache(destination, length)), destination

            stage = "initial_prefill"
            tick = perf_counter()
            for i, (prompt, arena) in enumerate(zip(prompts, arenas)):
                retained[i] = admit(i, prompt, arena)
            stream.synchronize()
            row["prefill_wall_ms"] = (perf_counter() - tick) * 1000
            row["initial_prefixes_exact"] = sum(prefill_digest(state, first) == expected[i][0]
                                                for i, (first, state, _) in retained.items())
            stage = "initial_decode"
            log = {i: [] for i in retained}
            path.use_prefill = False
            for _ in range(args.cut):
                for i, (_, state, _) in retained.items():
                    log[i].append(decode_step(model, state))
            row["retired_steps_exact"] = log[args.victim] == expected[args.victim][1][:args.cut]
            _, _, target = retained.pop(args.victim)
            survivors = {i: prefill_digest(state, first) for i, (first, state, _) in retained.items()}
            new = args.slots
            staging_owner = args.slots - 1
            torch.cuda.synchronize()
            stream.wait_stream(torch.cuda.current_stream())
            if args.mode == "pool":
                with torch.cuda.stream(stream):
                    target.fill_(float("nan"))
                stream.synchronize()
            if mapping is not None:
                mapping.reset_timing()
            stage = "replace"
            moves = 0
            label = f"kv-expert-scratch/{row['model']}/{args.mode}/{args.prefill_policy}"
            with capture_range(args.nsight), torch.cuda.nvtx.range(label) if args.nsight else nullcontext():
                tick = perf_counter()
                if args.mode == "copy_last" and args.victim != staging_owner:
                    first, survivor, old = retained[staging_owner]
                    extent = length + args.cut
                    with torch.cuda.stream(stream):
                        target[..., :extent, :].copy_(old[..., :extent, :])
                    retained[staging_owner] = first, Cohort(survivor.token, bind_cache(target, extent)), target
                    moves = target[..., :extent, :].nbytes
                    target = staging
                retained[new] = admit(args.victim, prompts[new], target)
                stream.synchronize()
                row["replacement_wall_ms"] = (perf_counter() - tick) * 1000
            row["live_kv_unchanged"] = all(prefill_digest(retained[i][1], retained[i][0]) == expected_digest
                                          for i, expected_digest in survivors.items())
            if mapping is not None:
                row.update({"map_cpu_ms": 1000 * mapping.map_seconds, "unmap_cpu_ms": 1000 * mapping.unmap_seconds})
            row["kv_relocation_bytes"] = moves
            if args.mode == "copy":
                row["kv_relocation_bytes"] += target[..., :length, :].nbytes
            first, state, _ = retained[new]
            row["replacement_prefix_exact"] = prefill_digest(state, first) == expected[new][0]
            stage = "remaining_decode"
            for step in range(args.steps):
                for i, (_, state, _) in retained.items():
                    if i == new or step < args.steps - args.cut:
                        log.setdefault(i, []).append(decode_step(model, state))
            exact = sum(log[i] == expected[i][1] and prefill_digest(state, first) == expected[i][2]
                        for i, (first, state, _) in retained.items())
            row["live_continuations_exact"] = exact
            row["status"] = ("ok" if row["initial_prefixes_exact"] == exact == args.slots
                             and row["replacement_prefix_exact"] and row["retired_steps_exact"]
                             and row["live_kv_unchanged"] else "mismatch")
        except torch.OutOfMemoryError:
            row["status"] = f"oom_{stage}"
        row.update(cuda_memory())
        row["combined_peak_reserved_bytes"] = row["peak_reserved_bytes"] + row["vmm_physical_bytes"]
    write_csv(args.output, [row])
    print(f"{row['model']}: {args.mode}, retired slot {args.victim}, {row['status']}", flush=True)


if __name__ == "__main__":
    main()
