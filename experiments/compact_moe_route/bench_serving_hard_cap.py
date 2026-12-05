"""Run one frozen serving case in an isolated native CUDA allocator process."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import torch
from transformers.cache_utils import Cache

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_overlap import (
    INCUMBENTS, CapacityKVLayer, frozen_serving_path, request,
)
from experiments.compact_moe_route.bench_serving_workspace import BACKGROUND_PROMPT, PROMPT, start_incumbents


def digest(tensors):
    out = sha256()
    for tensor in tensors:
        cpu = tensor.detach().cpu().contiguous()
        out.update(str((cpu.shape, cpu.dtype)).encode("ascii"))
        out.update(cpu.numpy().tobytes())
    return out.hexdigest()


def cuda_memory():
    info = torch.cuda.memory_stats()
    return {
        "peak_allocated_bytes": info["allocated_bytes.all.peak"],
        "peak_active_bytes": info["active_bytes.all.peak"],
        "peak_reserved_bytes": info["reserved_bytes.all.peak"],
        "allocator_retries": info["num_alloc_retries"],
        "allocator_ooms": info["num_ooms"],
    }


def run_once(model, path, plans, prompts, args, *, verify, phase):
    prompt, incumbent_prompt = prompts
    streams = torch.cuda.Stream(), torch.cuda.Stream()
    decode_stream, _ = streams
    local = args.execution.endswith("_local")
    execution = args.execution.removesuffix("_local")

    def make_cache(capacity):
        if args.kv_storage == "append":
            return Cache(layers=[CapacityKVLayer(capacity) for _ in range(path.num_layers)])
        return None

    phase["stage"] = "verification_prepare" if verify and not args.oracle_mode else "prepare"
    cache = make_cache(BACKGROUND_PROMPT + 2 + args.steps)
    if local:
        decode_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(decode_stream):
            incumbent_prompt.record_stream(decode_stream)
            incumbents = start_incumbents(model, path, incumbent_prompt, 2, cache=cache)
    else:
        incumbents = start_incumbents(model, path, incumbent_prompt, 2, cache=cache)

    path.policy = ("uncapped",) * path.num_layers if args.oracle_mode else plans[args.policy]
    torch.cuda.synchronize()

    def call():
        return request(model, path, prompt, incumbents, streams, execution, args.steps,
                       verify=verify, stream_local=local, arrival_cache=make_cache(PROMPT + args.steps))

    phase["prepare_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    phase["startup_allocator_retries"] = torch.cuda.memory_stats()["num_alloc_retries"]
    phase["stage"] = "verification_request" if verify and not args.oracle_mode else "request"
    return measure(call, args.execution, False, False)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fallback-mib", type=float, required=True)
    parser.add_argument("--fallback-width", type=int, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--policy", choices=("best_uniform", "fastest_uniform", "layer_plan", "fallback"),
                        default="layer_plan")
    parser.add_argument("--execution", choices=("prefill_first", "streams_overlap", "streams_overlap_local"),
                        default="streams_overlap_local")
    parser.add_argument("--kv-storage", choices=("dynamic", "append"), default="dynamic")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cap-mib", type=int)
    mode.add_argument("--oracle-mode", action="store_true")
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--headroom-mib", type=int, default=512)
    args = parser.parse_args()
    if args.steps < 1 or args.offset < 0 or args.headroom_mib < 0:
        parser.error("Use a valid prompt offset, decode length, and headroom")
    if args.cap_mib is not None and (args.cap_mib < 1 or args.oracle is None):
        parser.error("Use a positive native reserve cap and an oracle from the same workload")
    if args.oracle_mode and args.execution != "prefill_first":
        parser.error("Generate the reference with --execution prefill_first")
    if torch.cuda.get_allocator_backend() != "native":
        raise RuntimeError("Use the native PyTorch CUDA allocator")

    # Query after device initialization and before any PyTorch model allocations.
    free, total = torch.cuda.mem_get_info()
    cap = args.cap_mib * 2**20 if args.cap_mib is not None else None
    allowed = free - args.headroom_mib * 2**20
    allocator_cap = min(allowed, total) if cap is None else cap
    row = {
        "checkpoint": args.model.name, "model": None, "offset": args.offset, "prompt": PROMPT,
        "background_prompt": BACKGROUND_PROMPT, "incumbents": INCUMBENTS, "steps": args.steps,
        "block_m": args.block_m, "policy": "reference" if args.oracle_mode else args.policy,
        "execution": args.execution, "kv_storage": args.kv_storage, "cap_bytes": cap,
        "admission_free_bytes": free, "device_total_bytes": total, "allocator_cap_bytes": allocator_cap,
        "status": "not_started", "completed": False, "tokens_equal": None, "logits_bitwise": None,
        "prompt_digest": None, "token_digest": None, "logit_digest": None, "wall_ms": None, "arrival_first_cuda_ms": None,
        "incumbent_first_cuda_ms": None, "resident_bytes": None,
        "load_peak_reserved_bytes": None, "prepare_peak_reserved_bytes": None,
        "peak_allocated_bytes": None, "peak_active_bytes": None,
        "peak_reserved_bytes": None, "allocator_retries": None, "request_allocator_retries": None,
        "allocator_ooms": None,
    }
    if allocator_cap <= 0 or allocator_cap > allowed:
        row["status"] = "insufficient_device_headroom"
        write_csv(args.output, [row])
        return

    oracle = None
    if args.oracle is not None:
        with args.oracle.open(newline="") as file:
            expected = list(csv.DictReader(file))
        if len(expected) != 1 or expected[0]["status"] != "oracle" or any(
            expected[0][key] != str(row[key]) for key in
            ("offset", "incumbents", "steps", "kv_storage", "block_m", "checkpoint")
        ):
            parser.error("Oracle must match the checkpoint, offset, batch, decode length, KV storage, and tile")
        oracle = expected[0]
    torch.cuda.set_per_process_memory_fraction(allocator_cap / total)
    phase = {"stage": "load", "prepare_peak_reserved_bytes": None, "startup_allocator_retries": None}
    try:
        model, ids = load_inputs(args.model, args.corpus, args.offset + PROMPT + BACKGROUND_PROMPT * INCUMBENTS)
        row["model"] = model.config.model_type
        if oracle is not None and oracle["model"] != row["model"]:
            raise ValueError("Oracle model type differs from the measured checkpoint")
        if PROMPT + args.steps > model.config.max_position_embeddings:
            raise ValueError("Decode span exceeds model context")
        row["load_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        path, plans = frozen_serving_path(model, args.manifest, args.fallback_mib, args.fallback_width, args.block_m)
        prompts = (prompt_batch(ids, args.offset, PROMPT, 1),
                   prompt_batch(ids, args.offset + PROMPT, BACKGROUND_PROMPT, INCUMBENTS))
        # Hash the CPU slice before the workload allocates device workspace.
        row["prompt_digest"] = digest((ids[args.offset:args.offset + PROMPT + BACKGROUND_PROMPT * INCUMBENTS],))
        if oracle is not None and row["prompt_digest"] != oracle["prompt_digest"]:
            raise ValueError("Oracle prompts differ from the measured token inputs")
        (tokens, logits, timing), stats = run_once(
            model, path, plans, prompts, args, verify=args.oracle_mode, phase=phase,
        )
        row["prepare_peak_reserved_bytes"] = phase["prepare_peak_reserved_bytes"]
        row.update({k: stats[k] for k in ("resident_bytes", "wall_ms")})
        row.update({k: timing[k] for k in ("arrival_first_cuda_ms", "incumbent_first_cuda_ms")})
        row.update(cuda_memory())
        row["request_allocator_retries"] = row["allocator_retries"] - phase["startup_allocator_retries"]
        row["completed"] = True
        row["token_digest"] = digest(tokens)
        del tokens
        if args.oracle_mode:
            row["logit_digest"] = digest(logits)
            row["status"] = "oracle"
        else:
            row["tokens_equal"] = row["token_digest"] == oracle["token_digest"]
            phase["stage"] = "verification_prepare"
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            (tokens, logits, _), _ = run_once(model, path, plans, prompts, args, verify=True, phase=phase)
            row["logit_digest"] = digest(logits)
            row["logits_bitwise"] = row["logit_digest"] == oracle["logit_digest"]
            row["tokens_equal"] &= digest(tokens) == oracle["token_digest"]
            row["status"] = "ok" if row["tokens_equal"] and row["logits_bitwise"] else "output_mismatch"
    except torch.OutOfMemoryError:
        row["status"] = f"oom_{phase['stage']}"
        if not row["completed"]:
            row["prepare_peak_reserved_bytes"] = phase["prepare_peak_reserved_bytes"]
            row.update(cuda_memory())
            if phase["startup_allocator_retries"] is not None:
                row["request_allocator_retries"] = row["allocator_retries"] - phase["startup_allocator_retries"]
    write_csv(args.output, [row])
    print(f"{row['model'] or row['checkpoint']} {args.execution} {args.offset}: {row['status']}", flush=True)


if __name__ == "__main__":
    main()
