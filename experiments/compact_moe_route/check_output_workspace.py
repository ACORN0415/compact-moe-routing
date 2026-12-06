"""Check budget transitions and alias safety on changed CUDA Graph inputs."""

import itertools
from math import ceil

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.workspace_output import Chunk, Schedule, panel_layout, plan_workspace, run_output_workspace
from src.moe_forward import moe_forward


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


def check_variable_panels():
    tokens, hidden, intermediate, experts, top_k = 35, 64, 57, 7, 3
    widths = (13, 26, 52, 64)
    route_bytes = 3 * 512
    output_bytes = ceil(tokens * hidden * 2 / 512) * 512
    for scratch_bytes, penalty in itertools.product((512, 4096, 8192), (0, 4, 16)):
        cap = output_bytes + route_bytes + scratch_bytes
        expected = [(0, 0)] * (tokens + 1)
        for start in range(tokens - 1, -1, -1):
            candidates = []
            for stop, width in itertools.product(range(start + 1, tokens + 1), widths):
                count = (stop - start) * top_k
                a = ceil(count * intermediate / 8) * 8
                p = count * width
                tail = (tokens - stop) * hidden
                if any(a * a_tail + p * p_tail <= tail
                       and a * (not a_tail) + p * (not p_tail) <= scratch_bytes // 2
                       for a_tail, p_tail in itertools.product((False, True), repeat=2)):
                    cost, chunks = expected[stop]
                    candidates.append((cost + penalty + ceil(hidden / width), chunks + 1))
            expected[start] = min(candidates)
        plan = plan_workspace(tokens, hidden, intermediate, experts, top_k, widths[0], cap,
                              reuse=True, chunk_penalty=penalty)
        assert plan.allocated_bytes <= cap
        assert (sum(penalty + ceil(hidden / chunk.panel_cols) for chunk in plan.chunks),
                len(plan.chunks)) == expected[0]
        replay = plan_workspace(*plan.shape, widths[0], cap, reuse=False, fixed_schedule=plan)
        assert [(c.start, c.stop, c.panel_cols) for c in replay.chunks] == [
            (c.start, c.stop, c.panel_cols) for c in plan.chunks
        ]
        assert all(not (c.activation_in_output or c.panel_in_output) for c in replay.chunks)
    print("Variable panel objective matches exhaustive boundary and width enumeration")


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
        for options in ({}, {"widen": True}, {"chunk_penalty": 4}):
            plan = plan_workspace(tokens, hidden, intermediate, experts, top_k, 37, budget,
                                  reuse=True, **options)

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

        donor = torch.empty_like(a)
        donation = plan_workspace(tokens, hidden, intermediate, experts, top_k, 37, budget,
                                  reuse=False, donate_input=True)
        preserve = plan_workspace(*donation.shape, 37, budget, reuse=False, fixed_schedule=donation)
        assert preserve.allocated_bytes - donation.allocated_bytes == ceil(a.nbytes / 512) * 512

        def run_donation():
            return run_output_workspace(donor.copy_(a), ids, probs, (up, down), donation, 16,
                                        donate_input=True)

        graph, out = capture(run_donation)
        a.neg_()
        ids.copy_(torch.rand(tokens, experts, device="cuda").topk(top_k).indices)
        probs.copy_(torch.rand_like(probs))
        snapshot = a.clone()
        graph.replay()
        assert out.data_ptr() == donor.data_ptr()
        assert_bitwise_equal(a, snapshot)
        expected = run_output_workspace(a, ids, probs, (up, down), preserve, 16)
        assert_bitwise_equal(out, expected)
        assert_bitwise_equal(a, snapshot)
        torch.cuda.empty_cache()
        assert peak_bytes(run_donation) <= budget
    print("Bitwise changed-input graph replay, partial panels and measured-cap checks passed")


@torch.inference_mode()
def check_split_panel():
    tokens, hidden, intermediate, experts, top_k = 128, 464, 64, 8, 8
    chunks = (Chunk(0, 32, True, True, 64), Chunk(32, 64, True, False, 64),
              Chunk(64, 96, False, False, 64), Chunk(96, 128, False, False, 64))
    schedule = Schedule((tokens, hidden, intermediate, experts, top_k), chunks, 64, 32768, 188928)
    width = panel_layout(chunks[0], schedule, 64, "split_width")
    assert tuple(part[2] for part in width) == (64, 128)
    assert hidden % sum(part[2] for part in width) == 80
    opts = {"device": "cuda", "dtype": torch.float16}
    a = torch.randn(tokens, hidden, **opts) * 0.1
    up = torch.randn(experts, hidden, 2 * intermediate, **opts) * 0.1
    down = torch.randn(experts, intermediate, hidden, **opts) * 0.1
    ids = torch.rand(tokens, experts, device="cuda").topk(top_k).indices
    probs = torch.rand(tokens, top_k, **opts)
    guard = torch.full((schedule.external_elements + 128,), 37.0, **opts)

    def split():
        return run_output_workspace(a, ids, probs, (up, down), schedule, 16, panel_mode="split_width",
                                    fc2_block_n=64, external_scratch=guard[:schedule.external_elements])

    graph, output = capture(split)
    original = a.clone(), ids.clone(), probs.clone()
    alternate = a.neg(), ids.flip(1), torch.rand_like(probs)
    for fixture in (original, alternate, original):
        for dest, src in zip((a, ids, probs), fixture, strict=True):
            dest.copy_(src)
        graph.replay()
        expected = run_output_workspace(a, ids, probs, (up, down), schedule, 16, fc2_block_n=64)
        assert_bitwise_equal(output, expected)
        assert (guard[schedule.external_elements:] == 37.0).all().item()
    print("Disjoint FC2 addresses, changed routes, short suffix and adjacent guards passed")


if __name__ == "__main__":
    check_planner()
    check_variable_panels()
    check_cuda()
    check_split_panel()
