"""Check routing layouts and time MoE replay on captured Granite routing."""

import argparse
import csv
import random
import statistics
from pathlib import Path

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from moe_forward import combine, moe_forward, prepare_route


PILOT_LAYOUTS = ("int32", "uint16", "compact")
LAYOUTS = (*PILOT_LAYOUTS, "mixed")


def bytes_used(route):
    return sum(t.numel() * t.element_size() for t in route if t is not None)


def check_equal(reference, candidate):
    for expected, actual in zip(reference, candidate, strict=True):
        if expected is not None:
            torch.testing.assert_close(actual.to(expected.dtype), expected, rtol=0, atol=0)


def check_boundaries(experts):
    for tokens, top_k in ((0, 2), (1, 2), (128, 2), (129, 2), (256, 1), (257, 1),
                          (32768, 2), (32769, 2), (65536, 1), (65537, 1)):
        ids = torch.randint(experts, (tokens, top_k), device="cuda")
        for fused, kernel_sort in ((False, False), (True, False), (True, True)):
            reference = prepare_route(ids, experts, fused=fused, kernel_sort=kernel_sort,
                                      keep_assignments=True)
            for layout in LAYOUTS[1:]:
                check_equal(reference, prepare_route(ids, experts, fused=fused, kernel_sort=kernel_sort,
                                                     keep_assignments=True, index_layout=layout))
    # Check the consumers above the signed 16-bit boundary as well as allocation.
    source = torch.ones((65536, 32), device="cuda", dtype=torch.float16)
    wide = torch.tensor([0, 32768, 65535], device="cuda", dtype=torch.int32)
    source[wide.long()] = torch.arange(1, 4, device="cuda", dtype=source.dtype)[:, None]
    narrow = wide.to(torch.uint16)
    weight = torch.ones((1, 32, 32), device="cuda", dtype=source.dtype)
    offsets = torch.tensor([wide.numel()], device="cuda", dtype=torch.int32)
    probabilities = torch.ones((3, 1), device="cuda", dtype=torch.float32)
    torch.testing.assert_close(grouped_gemm_direct(source, weight, offsets, token_ids=narrow),
                               grouped_gemm_direct(source, weight, offsets, token_ids=wide), rtol=0, atol=0)
    torch.testing.assert_close(combine(source, narrow, probabilities),
                               combine(source, wide, probabilities), rtol=0, atol=0)
    torch.cuda.synchronize()


def capture(call):
    for _ in range(3):
        result = call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    return graph, result


def time_graphs(graphs, seed, *, batches=11, replays=40):
    results = {layout: [] for layout in graphs}
    rng = random.Random(seed)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(batches):
        methods = list(graphs)
        rng.shuffle(methods)
        for layout in methods:
            start.record()
            for _ in range(replays):
                graphs[layout].replay()
            end.record()
            end.synchronize()
            results[layout].append(start.elapsed_time(end) * 1000 / replays)
    return {layout: statistics.median(samples) for layout, samples in results.items()}


def study_case(cpu_ids, cpu_probs, experts, hidden, intermediate, seed, layouts, check_atomic):
    ids = cpu_ids.cuda()
    probabilities = cpu_probs.cuda().contiguous()
    tokens, top_k = ids.shape
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(tokens, hidden, generator=generator, device="cuda", dtype=torch.float16)
    up = torch.randn(experts, hidden, 2 * intermediate, generator=generator,
                     device="cuda", dtype=torch.float16) * hidden**-0.5
    down = torch.randn(experts, intermediate, hidden, generator=generator,
                       device="cuda", dtype=torch.float16) * intermediate**-0.5
    def prepare(layout, keep_assignments=False):
        return prepare_route(ids, experts, kernel_sort=True, index_layout=layout,
                             keep_assignments=keep_assignments)

    def run(route, atomic=False):
        return moe_forward(a, up, down, ids, probabilities, route=route, fused_swiglu=True,
                           fused_combine=atomic)

    prepared = {layout: prepare(layout) for layout in layouts}
    route_graphs = {layout: capture(lambda: prepare(layout)) for layout in layouts}
    forward_graphs = {layout: capture(lambda: run(prepared[layout])) for layout in layouts}
    total_graphs = {layout: capture(lambda: run(prepare(layout))) for layout in layouts}
    if check_atomic:
        reference = run(prepare("int32", True), atomic=True)
        for layout in layouts[1:]:
            torch.testing.assert_close(run(prepare(layout, True), atomic=True), reference,
                                       rtol=0.002, atol=0.002)

    ids.copy_((ids + 1) % experts)
    a.neg_()
    reference_route = prepare("int32")
    reference_output = run(reference_route)
    baseline_graph, baseline_output = total_graphs["int32"]
    baseline_graph.replay()
    torch.testing.assert_close(baseline_output, reference_output, rtol=0, atol=0)
    errors = {}
    for layout in layouts:
        graph, route = route_graphs[layout]
        graph.replay()
        check_equal(reference_route, route)
        graph, output = total_graphs[layout]
        graph.replay()
        difference = output.float() - baseline_output.float()
        max_abs = float(difference.abs().max())
        relative_l2 = float(difference.norm() / baseline_output.float().norm().clamp_min(1e-12))
        if layout == "mixed":
            torch.testing.assert_close(output, baseline_output, rtol=0, atol=0)
        if max_abs > 0.002 or relative_l2 > 0.002:
            raise AssertionError(f"{layout}: max abs {max_abs}, relative L2 {relative_l2}")
        errors[layout] = max_abs, relative_l2

    counts = torch.bincount(cpu_ids.flatten(), minlength=experts)
    count = ids.numel()
    total_us = time_graphs({key: value[0] for key, value in total_graphs.items()}, seed)
    prepared_us = time_graphs({key: value[0] for key, value in forward_graphs.items()}, seed)
    route_us = time_graphs({key: value[0] for key, value in route_graphs.items()}, seed)
    return [{
        "layout": layout, "tokens": tokens, "top_k": top_k, "route_bytes": bytes_used(prepared[layout]),
        "token_index_bytes": prepared[layout].tokens.element_size(),
        "inverse_index_bytes": prepared[layout].inverse.element_size(),
        "coo_int32_bytes": 12 * count,
        "expert_ell_int32_bytes": 4 * (experts * int(counts.max()) + count + experts),
        "nonempty_experts": int((counts > 0).sum()),
        "max_expert_count": int(counts.max()),
        "ell_padding_ratio": experts * int(counts.max()) / count,
        "max_abs": errors[layout][0], "relative_l2": errors[layout][1],
        "route_us": route_us[layout], "prepared_us": prepared_us[layout], "total_us": total_us[layout],
    } for layout in layouts]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--check-boundaries", action="store_true")
    parser.add_argument("--layouts", choices=LAYOUTS[1:], nargs="+", default=PILOT_LAYOUTS[1:])
    args = parser.parse_args()
    layouts = ("int32", *dict.fromkeys(args.layouts))
    torch.backends.cuda.matmul.allow_tf32 = False
    trace = torch.load(args.trace, weights_only=True)
    if args.check_boundaries:
        check_boundaries(trace["experts"])

    with args.output.open("w", newline="") as file:
        writer = None
        for case, layers in trace["batches"].items():
            if "decode-" in case and not case.endswith("decode-0"):
                continue
            indices = (0, len(layers) // 2, len(layers) - 1)
            for layer in indices:
                ids, probabilities = layers[layer]
                measured = study_case(ids, probabilities, trace["experts"], trace["hidden"],
                                      trace["intermediate"], args.seed, layouts,
                                      args.check_boundaries and layer == 0)
                rows = [{"case": case, "layer": layer, "seed": args.seed, **row} for row in measured]
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                    writer.writeheader()
                writer.writerows(rows)
                file.flush()


if __name__ == "__main__":
    main()
