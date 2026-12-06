import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor
from experiments.compact_moe_route.workspace_output import plan_workspace, run_output_workspace
from src.moe_forward import combine, moe_forward, prepare_route


@torch.inference_mode()
def main():
    torch.manual_seed(991)
    for rows, top_k in [(1, 8), (32, 8), (33, 8), (137, 3), (2051, 8), (8192, 8), (8193, 8)]:
        fp16 = {"device": "cuda", "dtype": torch.float16}
        experts, hidden, intermediate, panel = 16, 32, 64, 61
        ids = torch.randint(13, (rows, top_k), device="cuda")
        probs = torch.rand((rows, top_k), **fp16)
        a = torch.randn(rows, hidden, **fp16)
        up = torch.randn(experts, hidden, intermediate * 2, **fp16) * 0.125
        down = torch.randn(experts, intermediate, panel, **fp16) * 0.125
        base = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
        cfg = {"BLOCK_M": 16}
        mid = grouped_gemm_direct(a, up, base.offsets, token_ids=base.tokens, swiglu=True, config=cfg)
        source = grouped_gemm_direct(mid, down, base.offsets, config=cfg)
        expected = combine(source, base.inverse, probs)
        for fused in (False, True):
            route = prepare_route(ids, experts, kernel_sort=fused, index_layout="mixed", keep_assignments=True,
                                  fused=fused, _keep_inverse=False, _keep_tokens=False)
            torch.testing.assert_close(route.offsets, base.offsets, atol=0, rtol=0)
            assert route.tokens is route.inverse is None
            assert_bitwise_equal(mid, grouped_gemm_direct(a, up, route.offsets, token_ids=route.assignments,
                                                          swiglu=True, config=cfg, token_assignment_top_k=top_k))
            contiguous = grouped_gemm_direct(mid, down, route.offsets, config=cfg,
                                             output_assignment_rows=route.assignments)
            assert_bitwise_equal(source, contiguous.index_select(0, route.assignments.long()))
            assert_bitwise_equal(expected, combine(contiguous, None, probs))

        n = ids.numel()
        arena = torch.full((2, n*(intermediate+panel)), float("nan"), **fp16)
        mid_out = arena[0, :n*intermediate].view(n, intermediate)
        down_out = arena[0, n*intermediate:].view(n, panel)
        selector = torch.zeros((), device="cuda", dtype=torch.int32)
        stride = arena.stride(0)

        def run():
            r = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed", keep_assignments=True,
                              _keep_inverse=False, _keep_tokens=False)
            grouped_gemm_direct(a, up, r.offsets, out=mid_out, config=cfg, token_ids=r.assignments,
                                swiglu=True, token_assignment_top_k=top_k, _indexed_workspace=(selector, 2, 0, stride))
            grouped_gemm_direct(mid_out, down, r.offsets, out=down_out, config=cfg, output_assignment_rows=r.assignments,
                                _indexed_workspace=(selector, 2, stride, stride))
            return combine(down_out, None, probs, _indexed_workspace=(selector, 2, stride))

        assert_bitwise_equal(expected, run())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        for slot in (0, 1, 0):
            arena.fill_(float("nan"))
            selector.fill_(slot)
            graph.replay()
            assert_bitwise_equal(expected, output)
            assert torch.isnan(arena[1 - slot]).all().item()
        for slot in (-1, 2):
            arena.fill_(float("nan"))
            selector.fill_(slot)
            graph.replay()
            assert torch.isnan(arena).all().item()
        print(rows, top_k, route.assignments.dtype, "all output stages and slot replays exact", flush=True)

    # A malformed map must not write outside its selected slot or to a clamped sentinel row.
    n = 11
    a = torch.ones((n, 32), **fp16)
    weights = torch.ones((1, 32, 32), **fp16)
    offsets = torch.tensor([n], device="cuda", dtype=torch.int32)
    selector = torch.tensor(1, device="cuda", dtype=torch.int32)
    invalid = torch.arange(n, device="cuda", dtype=torch.int32)
    invalid[0], invalid[-1] = -1, n
    arena = torch.full((3, n, 32), float("nan"), **fp16)
    grouped_gemm_direct(a, weights, offsets, out=arena[0], output_assignment_rows=invalid,
                        _indexed_workspace=(selector, 3, 0, arena.stride(0)))
    assert torch.isnan(arena[0]).all().item() and torch.isnan(arena[2]).all().item()
    assert torch.isnan(arena[1, 0]).all().item() and torch.isnan(arena[1, -1]).all().item()
    assert (arena[1, 1:-1] == 32).all().item()
    print("malformed output map leaves neighboring slots and invalid rows untouched", flush=True)

    rows, hidden, intermediate, experts, top_k, width = 137, 32, 64, 16, 8, 13
    a = torch.randn(rows, hidden, **fp16)
    ids = torch.randint(experts, (rows, top_k), device="cuda")
    probs = torch.rand((rows, top_k), **fp16)
    weights = (torch.randn(experts, hidden, 2*intermediate, **fp16) * 0.125,
               torch.randn(experts, intermediate, hidden, **fp16) * 0.125)
    plan = plan_workspace(rows, hidden, intermediate, experts, top_k, width, 16*1024,
                          reuse=False, donate_input=True)
    assert len(plan.chunks) > 1
    ref = full_route_donor(a.clone(), ids, probs, weights, width, 16)
    for mode in ("token_order", "single_map"):
        assert_bitwise_equal(ref, full_route_donor(a.clone(), ids, probs, weights, width, 16, route_store=mode))
        fallback = run_output_workspace(a.clone(), ids, probs, weights, plan, 16, donate_input=True, route_store=mode)
        assert_bitwise_equal(ref, fallback)
        prepared = prepare_route(ids, experts, keep_assignments=True, _keep_inverse=False,
                                 _keep_tokens=(mode == "token_order"))
        try:
            moe_forward(a, *weights, ids, probs, route=prepared)
        except ValueError as err:
            assert "inverse map" in str(err)
        else:
            raise AssertionError("Legacy forward accepted incompatible metadata")
    print("ragged panels and multi-window fallback exact, legacy map contract checked", flush=True)


if __name__ == "__main__":
    main()
