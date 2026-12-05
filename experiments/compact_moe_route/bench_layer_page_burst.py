"""Compare two simultaneous arrivals with a resident decoding request."""

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from math import lcm, prod
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_indexed import prefix_digest
from experiments.compact_moe_route.bench_layer_pages import LayerPageExperts, PagedPrefill, WINDOWS, capture, finish
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_serving_hard_cap import cuda_memory, digest
from experiments.compact_moe_route.bench_serving_workspace import advance


POLICIES = ("paged", "contiguous_lease", "external_separate", "external_shared", "external_transient")


@dataclass
class Burst:
    states: list
    older_logits: torch.Tensor
    older_first_ms: float
    arrival_ms: tuple
    wall_ms: float


def replay_arrivals(lanes, memberships, prompts, incumbent, model, peer, order):
    main = torch.cuda.current_stream()
    start = torch.cuda.Event(enable_timing=True)
    decoded = torch.cuda.Event(enable_timing=True)
    first_events = [torch.cuda.Event(enable_timing=True) for _ in lanes]
    old_token = incumbent.token
    begin = perf_counter()
    start.record()
    peer.wait_event(start)
    if order == "lead":
        with torch.cuda.stream(peer):
            older_logits = advance(model, incumbent)
            decoded.record()
    states = []
    for lane, slot, prompt, ready in zip(lanes, memberships, prompts, first_events, strict=True):
        lane.stream.wait_event(decoded if order == "lead" else start)
        states.append(lane.replay(slot, prompt, prompt.shape[-1]))
        ready.record(lane.stream)
    if order == "overlap":
        with torch.cuda.stream(peer):
            older_logits = advance(model, incumbent)
            decoded.record()
    for ready in (*first_events, decoded):
        main.wait_event(ready)
    main.synchronize()
    del old_token
    return Burst(states, older_logits, start.elapsed_time(decoded),
                 tuple(start.elapsed_time(ready) for ready in first_events), 1000 * (perf_counter() - begin))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--order", choices=("overlap", "lead"), default="overlap")
    parser.add_argument("--serial-arrivals", action="store_true", help="Reuse one prefill Graph for both arrivals")
    parser.add_argument("--decode-priority", action="store_true", help="Give the incumbent CUDA stream high priority")
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--cap-mib", type=int, required=True)
    parser.add_argument("--low-mib", type=float, required=True)
    parser.add_argument("--high-mib", type=float, required=True)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--window-limit", choices=WINDOWS, default=2048, type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--nsight", action="store_true")
    args = parser.parse_args()
    if min(args.cap_mib, args.repeats) < 1 or args.offset < 0:
        parser.error("Use a positive cap and number of repetitions with a valid offset")
    if args.nsight and args.repeats < 2:
        parser.error("Keep a separate unprofiled replay when collecting Nsight")
    tokens, steps, requests = 2048, 8, 3
    free, total = torch.cuda.mem_get_info()
    cap = args.cap_mib * 2**20
    if torch.cuda.get_allocator_backend() != "native" or cap + 512 * 2**20 > free:
        parser.error("Use the native CUDA allocator and free GPU headroom")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    row = {"policy": args.policy, "order": args.order, "offset": args.offset, "tokens": tokens,
           "steps": steps, "cap_mib": args.cap_mib, "window_limit": args.window_limit,
           "block_m": args.block_m, "low_mib": args.low_mib, "panel_cols": 256,
           "decode_priority": args.decode_priority, "status": "starting"}
    stage = "model"
    try:
        model, token_ids = load_inputs(args.model, args.corpus, args.offset + requests * tokens)
        config = model.config
        row["model"] = config.model_type
        prompts = [prompt_batch(token_ids, args.offset + index * tokens, tokens, 1) for index in range(requests)]
        reference = json.loads(args.oracle.read_text())
        fingerprint = {"model": config.model_type, "offset": args.offset, "tokens": tokens, "steps": steps,
                       "block_m": args.block_m, "prompts": [digest((p,)) for p in prompts]}
        if any(reference[key] != value for key, value in fingerprint.items()):
            raise ValueError("The oracle must match all three prompts and model geometry")
        expected = reference["outputs"]
        heads = config.num_key_value_heads
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        shape = (2, 1, heads, tokens + steps, dim)
        layers = config.num_hidden_layers
        alignment = lcm(256, config.intermediate_size)
        page_elements = triton.cdiv(prod(shape), alignment) * alignment
        stage = "storage"
        backing = torch.empty((requests * layers, page_elements), dtype=model.dtype, device=model.device)
        destinations = backing[:, :prod(shape)].unflatten(1, shape)
        row.update({"kv_backing_bytes": backing.nbytes, "page_bytes": page_elements * backing.element_size()})
        if args.policy == "external_transient":
            policy = "transient_external"
        elif args.policy.startswith("external"):
            policy = "matched_external"
        else:
            policy = args.policy
        windows = tuple(window for window in WINDOWS if window <= args.window_limit)
        path = LayerPageExperts(model, args.block_m, tokens, int(args.low_mib * 2**20), int(args.high_mib * 2**20),
                                256, windows, policy=policy, page_elements=page_elements)
        memberships = tuple(tuple(range(i, requests * layers, requests)) for i in range(requests))
        indices = tuple(torch.tensor(membership, device=model.device, dtype=torch.int32) for membership in memberships)
        prefill_graphs = 1 if args.serial_arrivals or args.policy == "external_shared" else 2
        lanes = [PagedPrefill(backing, destinations, indices[0].clone(), memberships, indices,
                             prompts[0].clone(), torch.cuda.Stream()) for _ in range(prefill_graphs)]
        peer = torch.cuda.Stream(priority=-1 if args.decode_priority else 0)
        external = []
        if policy == "matched_external":
            _, act, panel, _ = path.choose(layers - 1)
            external = [backing.new_empty(max(act + panel, path.low.external_elements)) for _ in lanes]
        row.update({"external_scratch_bytes": sum(buffer.nbytes for buffer in external),
                    "prefill_graphs": prefill_graphs,
                    "page_table_bytes": sum(t.nbytes for t in (*indices, *(lane.table for lane in lanes)))})
        stage = "capture"
        for i, lane in enumerate(lanes):
            path.shared_workspace = external[i] if external else None
            capture(model, path, lane)
        row["layer_windows"] = "|".join(path.plans[layer].split(":", 1)[0] for layer in range(layers))
        row["layer_placements"] = "|".join(path.plans[layer].split(":", 1)[1] for layer in range(layers))
        arrival_lanes = lanes if prefill_graphs == 2 else [lanes[0], lanes[0]]
        path.use_prefill = False
        row["setup_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        stage = "verify"
        permutations = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        for permutation in permutations:
            older_first, incumbent = lanes[0].replay(permutation[0], prompts[0], tokens)
            lanes[0].stream.synchronize()
            if prefix_digest(incumbent, older_first) != expected[0][0]:
                raise AssertionError("The incumbent prefill differs from its eager oracle")
            burst = replay_arrivals(arrival_lanes, permutation[1:], prompts[1:], incumbent, model, peer, args.order)
            if any(prefix_digest(state, output) != expected[i][0]
                   for i, (output, state) in enumerate(burst.states, 1)):
                raise AssertionError("An admitted request differs from its eager oracle")
            with torch.cuda.stream(peer):
                history = [digest((incumbent.token, burst.older_logits))]
                exact = finish(model, older_first, incumbent, history, expected[0], steps)
                for i, (output, state) in enumerate(burst.states, 1):
                    exact &= finish(model, output, state, [], expected[i], steps)
            peer.synchronize()
            if not exact:
                raise AssertionError("Concurrent prefill changed a live request")
            del burst, incumbent, older_first, output, state, history
        row["exact_swaps"] = len(permutations)
        row["verify_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        row["before_replay_reserved_bytes"] = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        stage = "replay"
        measured = []
        for index in range(args.repeats):
            _, incumbent = lanes[0].replay(0, prompts[0], tokens)
            lanes[0].stream.synchronize()
            profile = args.nsight and index == 0
            label = f"kv-layer-page-burst/{row['model']}/{args.policy}/{args.order}/{args.offset}"
            with capture_range(profile), torch.cuda.nvtx.range(label) if profile else nullcontext():
                burst = replay_arrivals(arrival_lanes, (1, 2), prompts[1:], incumbent, model, peer, args.order)
            if profile:
                row["profiled_group_ms"] = burst.wall_ms
            else:
                measured.append((burst.wall_ms, burst.older_first_ms, *burst.arrival_ms))
            del burst, incumbent
        for label, samples in zip(("group_ms", "incumbent_decode_ms", "arrival_0_ms", "arrival_1_ms"), zip(*measured)):
            row[label] = median(samples)
            row[f"{label}_each"] = "|".join(map(str, samples))
        row["status"] = "ok"
    except torch.OutOfMemoryError:
        row["status"] = f"oom_{stage}"
    row.update(cuda_memory())
    write_csv(args.output, [row])
    print(row.get("model", args.model.name), args.policy, row["status"], flush=True)


if __name__ == "__main__":
    main()
