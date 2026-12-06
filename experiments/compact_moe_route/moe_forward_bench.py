"""Compare complete routed experts on aligned and tail-heavy synthetic inputs."""

import argparse
import csv

import torch
from torch.nn import functional as F

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.grouped_gemm_bench import measure
from src.moe_forward import moe_forward, prepare_route


def separate(a, w1, w2, ids, probabilities, route=None, config=None):
    if route is None:
        route = prepare_route(ids, w1.shape[0], fused=False)
    first = grouped_gemm_direct(a.index_select(0, route.tokens), w1, route.offsets, config=config)
    gate, up = first.chunk(2, dim=-1)
    activated = F.silu(gate) * up
    del first, gate, up
    second = grouped_gemm_direct(activated, w2, route.offsets, config=config)
    del activated
    ordered = second.index_select(0, route.inverse).reshape(*ids.shape, a.shape[1])
    del second
    return (ordered.float() * probabilities[..., None]).sum(1).to(a.dtype)


def reference(a, w1, w2, ids, p):
    rows = []
    for token, (expert_row, weights) in enumerate(zip(ids.tolist(), p)):
        values = []
        for expert, weight in zip(expert_row, weights):
            first = (a[token].float() @ w1[expert].float()).to(a.dtype)
            gate, up = first.chunk(2)
            act = F.silu(gate) * up
            out = (act.float() @ w2[expert].float()).to(a.dtype)
            values.append(out.float() * weight)
        rows.append(torch.stack(values).sum(0).to(a.dtype))
    return torch.stack(rows)


def check_graph():
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn(7, 17, device="cuda", dtype=dtype) * 0.2
        w1 = torch.randn(5, 17, 62, device="cuda", dtype=dtype) * 0.2
        w2 = torch.randn(5, 31, 17, device="cuda", dtype=dtype) * 0.2
        ids = torch.randint(3, (7, 2), device="cuda")
        p = torch.ones((7, 2), device="cuda") / 2
        assert moe_forward(a[:0], w1, w2, ids[:0], p[:0]).shape == (0, 17)
        for scheduler, fused_swiglu in (("direct", False), ("mapped-down", False), ("direct", True)):
            moe_forward(a, w1, w2, ids, p, scheduler=scheduler, fused_swiglu=fused_swiglu)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = moe_forward(a, w1, w2, ids, p, scheduler=scheduler, fused_swiglu=fused_swiglu)
            for _ in range(2):
                ids.add_(1).remainder_(5)
                p[:, 0] = 0.75
                p[:, 1] = 0.25
                graph.replay()
                torch.testing.assert_close(actual, reference(a, w1, w2, ids, p), rtol=0.015, atol=0.002)
    print("Independent FP16/BF16 reference and graph replay with changing routes passed.", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epilogue", action="store_true", help="include fused gate/up epilogue trials")
    args = parser.parse_args()
    torch.manual_seed(23)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_graph()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    filename = "moe-forward-epilogue.csv" if args.epilogue else "moe-forward.csv"
    with open(filename, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "distribution",
                         "route_mode", "method", "median_us", "peak_allocated_bytes"))
        for e, t, h, f, k in ((8, 32, 128, 256, 2), (16, 256, 256, 512, 2),
                               (8, 1024, 512, 1024, 2), (8, 1024, 512, 1024, 4)):
            a = torch.randn(t, h, device="cuda", dtype=torch.float16)
            w1 = (torch.randn(e, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn(e, h, f, device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            p = torch.rand(t, k, device="cuda").softmax(1)
            for distribution in ("balanced", "skewed"):
                ids = torch.arange(t * k, device="cuda").reshape(t, k) % e
                if distribution == "skewed":
                    ids[:3 * t // 4] %= k
                precomputed = prepare_route(ids, e)
                for actual, expected_meta in zip(precomputed, prepare_route(ids, e, fused=False)):
                    torch.testing.assert_close(actual, expected_meta)
                expected = separate(a, w1, w2, ids, p, precomputed)
                for route_mode, route in (("prepared", precomputed), ("including-sort", None)):
                    methods = {
                        "separate-default": lambda: separate(a, w1, w2, ids, p, route),
                        "fused-64x128": lambda: moe_forward(a, w1, w2, ids, p, route=route),
                        "fused-32x64": lambda: moe_forward(
                            a, w1, w2, ids, p, route=route, config={"BLOCK_M": 32, "BLOCK_N": 64}),
                        "mapped-down-64x128": lambda: moe_forward(
                            a, w1, w2, ids, p, route=route, scheduler="mapped-down"),
                    }
                    if args.epilogue:
                        methods.update({
                            "epilogue-64x128": lambda: moe_forward(
                                a, w1, w2, ids, p, route=route, fused_swiglu=True),
                            "epilogue-32x64": lambda: moe_forward(
                                a, w1, w2, ids, p, route=route, fused_swiglu=True,
                                config={"BLOCK_M": 32, "BLOCK_N": 64}),
                        })
                    if route is None:
                        methods["fused-torch-routing"] = lambda: moe_forward(
                            a, w1, w2, ids, p, route=prepare_route(ids, e, fused=False))
                    for method in methods.values():
                        for _ in range(2):
                            torch.testing.assert_close(method(), expected, rtol=0.02, atol=0.007)
                    for name, time_us, peak in measure(methods):
                        record = (e, t, h, f, k, distribution, route_mode, name, round(time_us, 2), peak)
                        writer.writerow(record)
                        print(*record, flush=True)


if __name__ == "__main__":
    main()
