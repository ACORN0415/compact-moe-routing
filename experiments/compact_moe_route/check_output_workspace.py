"""Check budget transitions and alias safety on changed CUDA Graph inputs."""

import itertools

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.workspace_output import plan_workspace, run_output_workspace
from moe_forward import moe_forward


def check_planner():
    for tokens, cap in itertools.product((7, 36, 127), (24576, 32768, 65536)):
        hidden, intermediate, experts, top_k, cols = 64, 112, 11, 3, 40
        shape = (tokens, hidden, intermediate, experts, top_k)
        plan = plan_workspace(*shape, cols, cap, reuse=True)
        assert plan.allocated_bytes <= cap
        route_bytes = 2 * ((tokens * top_k * 2 + 511) // 512 * 512) + 512
        out_bytes = (tokens * hidden * 2 + 511) // 512 * 512
        external = (cap - route_bytes - out_bytes) // 512 * 256
        start = 0
        for chunk in plan.chunks:
            assert chunk.start == start
            feasible = []
            for size in range(1, tokens - start + 1):
                activation = (size * top_k * intermediate + 7) // 8 * 8
                panel = size * top_k * cols
                tail = (tokens - start - size) * hidden
                if any((a * activation + p * panel <= tail
                        and (not a) * activation + (not p) * panel <= external)
                       for a, p in itertools.product((False, True), repeat=2)):
                    feasible.append(size)
            assert chunk.stop - start == max(feasible)
            start = chunk.stop
        assert start == tokens
    print("Exhaustive placement and maximal next-chunk checks passed")


@torch.inference_mode()
def check_cuda():
    torch.manual_seed(11)
    for tokens, hidden, intermediate, experts, top_k, budget in (
        (39, 80, 48, 7, 3, 17000), (257, 256, 128, 16, 8, 360000),
    ):
        opts = {"device": "cuda", "dtype": torch.float16}
        a = torch.randn(tokens, hidden, **opts) * 0.1
        up = torch.randn(experts, hidden, 2 * intermediate, **opts) * 0.1
        down = torch.randn(experts, intermediate, hidden, **opts) * 0.1
        ids = torch.rand(tokens, experts, device="cuda").topk(top_k).indices
        probs = torch.rand(tokens, top_k, **opts)
        plan = plan_workspace(tokens, hidden, intermediate, experts, top_k, 37, budget, reuse=True)
        def run():
            return run_output_workspace(a, ids, probs, (up, down), plan, 16)

        graph, out = capture(run)
        ids.copy_(torch.rand(tokens, experts, device="cuda").topk(top_k).indices)
        a.neg_()
        probs.copy_(torch.rand_like(probs))
        graph.replay()
        expected = moe_forward(a, up, down, ids, probs, fused_swiglu=True,
                               config={"BLOCK_M": 16}, route_kernel_sort=True)
        assert_bitwise_equal(out, expected)
        torch.cuda.empty_cache()
        assert peak_bytes(run) <= budget
    print("Bitwise changed-input graph replay, partial panels and measured-cap checks passed")


if __name__ == "__main__":
    check_planner()
    check_cuda()
