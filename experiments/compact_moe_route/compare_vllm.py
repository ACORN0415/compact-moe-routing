"""Compare the compact route with native vLLM preparation and FP16 experts."""

import argparse
import csv
import json
from pathlib import Path

import torch
import triton
import vllm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    MoEPermuteScratch,
    moe_prepare_scatter,
    moe_unpermute,
)

from bench import bytes_used, capture, time_graphs
from src.moe_forward import combine, moe_forward, prepare_route
from experiments.compact_moe_route.moe_forward_bench import separate


def peak_bytes(call):
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    call()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - resident


def check_native(ends, inverse, route, ids):
    wide_inverse = inverse.flatten().long()
    torch.testing.assert_close(wide_inverse.sort().values,
                               torch.arange(ids.numel(), device=ids.device), rtol=0, atol=0)
    torch.testing.assert_close(ends[1:].to(torch.int32), route.offsets, rtol=0, atol=0)
    ordered_experts = torch.empty_like(ids.flatten()).scatter_(0, wide_inverse, ids.flatten())
    torch.testing.assert_close(ordered_experts, ids.flatten().sort().values, rtol=0, atol=0)


def compare_combine(ids, probs, experts, hidden, seed):
    source = torch.randn(ids.numel(), hidden, device=ids.device, dtype=torch.float16)
    wide = prepare_route(ids, experts, index_layout="int32").inverse
    narrow = prepare_route(ids, experts, index_layout="mixed").inverse
    out = {name: source.new_empty((ids.shape[0], hidden)) for name in ("int32", "mixed", "vllm_unpermute")}
    calls = {
        "int32": lambda: combine(source, wide, probs, out=out["int32"]),
        "mixed": lambda: combine(source, narrow, probs, out=out["mixed"]),
        "vllm_unpermute": lambda: moe_unpermute(out["vllm_unpermute"], source, probs, wide),
    }
    graphs = {name: capture(call)[0] for name, call in calls.items()}
    source.neg_()
    for graph in graphs.values():
        graph.replay()
    torch.testing.assert_close(out["mixed"], out["int32"], atol=0, rtol=0)
    torch.testing.assert_close(out["vllm_unpermute"], out["int32"], atol=0.005, rtol=0.01)
    return time_graphs(graphs, seed)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--combine-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps({"vllm": vllm.__version__, "torch": torch.__version__,
                      "triton": triton.__version__, "gpu": torch.cuda.get_device_name()}), flush=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    trace = torch.load(args.trace, weights_only=True)
    experts, hidden, intermediate = (trace[key] for key in ("experts", "hidden", "intermediate"))
    if args.combine_only:
        run_combine(args, trace, experts, hidden)
        return
    w1 = torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=torch.float16) * hidden**-0.5
    w2 = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.float16) * intermediate**-0.5
    up, down = w1.transpose(-1, -2), w2.transpose(-1, -2)

    with args.output.open("w", newline="") as file:
        writer = None
        for case, layers in trace["batches"].items():
            if not case.startswith("validation/") or ("decode-" in case and not case.endswith("decode-0")):
                continue
            for layer in (0, len(layers) // 2, len(layers) - 1):
                rows = []
                cpu_ids, probs = layers[layer]
                ids, probs = cpu_ids.cuda().int(), probs.cuda().float().contiguous()
                a = torch.randn(ids.shape[0], hidden, device="cuda", dtype=w1.dtype)
                scratch = MoEPermuteScratch(experts, experts, ids.device)
                scratch.reserve(ids.numel())

                def route(layout):
                    return prepare_route(ids, experts, kernel_sort=True, index_layout=layout)

                def project(layout):
                    return moe_forward(a, up, down, ids, probs, route=route(layout), fused_swiglu=True)

                prepare = {"int32": lambda: route("int32"), "mixed": lambda: route("mixed"),
                           "vllm_scatter": lambda: moe_prepare_scatter(ids, None, scratch)}
                forward = {"int32": lambda: project("int32"), "mixed": lambda: project("mixed"),
                           "vllm_triton": lambda: fused_experts(a, w1, w2, probs, ids)}
                prep_graphs = {name: capture(fn) for name, fn in prepare.items()}
                forwards = {name: capture(fn) for name, fn in forward.items()}
                peaks = {name: peak_bytes(fn) for name, fn in forward.items()}

                ids.copy_((ids + 1) % experts)
                a.neg_()
                for graph, _ in (*prep_graphs.values(), *forwards.values()):
                    graph.replay()
                base_route = prep_graphs["int32"][1]
                check_native(*prep_graphs["vllm_scatter"][1], base_route, ids)
                expected = separate(a, up, down, ids, probs)
                baseline = forwards["int32"][1]
                for name, (_, output) in forwards.items():
                    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.007)
                    if name == "mixed":
                        torch.testing.assert_close(output, baseline, rtol=0, atol=0)

                for stage, graphs in (("prepare", prep_graphs), ("forward", forwards)):
                    times = time_graphs({name: pair[0] for name, pair in graphs.items()}, args.seed)
                    for name, gpu_us in times.items():
                        output = graphs[name][1]
                        rows.append(dict(case=case, layer=layer, seed=args.seed, tokens=ids.shape[0],
                                         stage=stage, method=name, gpu_us=gpu_us,
                                         metadata_bytes=bytes_used(output) if stage == "prepare" else "",
                                         peak_allocated_bytes=peaks[name] if stage == "forward" else ""))
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=rows[0])
                    writer.writeheader()
                writer.writerows(rows)
                file.flush()


def run_combine(args, trace, experts, hidden):
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "layer", "seed", "tokens", "method", "gpu_us"))
        for case, layers in trace["batches"].items():
            if not case.startswith("validation/") or ("decode-" in case and not case.endswith("decode-0")):
                continue
            for layer in (0, len(layers) // 2, len(layers) - 1):
                cpu_ids, probs = layers[layer]
                ids, probs = cpu_ids.cuda().int(), probs.cuda().float().contiguous()
                for name, elapsed in compare_combine(ids, probs, experts, hidden, args.seed).items():
                    writer.writerow((case, layer, args.seed, ids.shape[0], name, elapsed))
                file.flush()


if __name__ == "__main__":
    main()
