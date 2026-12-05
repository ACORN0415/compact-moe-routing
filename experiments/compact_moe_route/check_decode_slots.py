"""Check assignment boundaries and changed-ID replay for the tiny decode path."""

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.decode_slots import decode_slots, project
from moe_forward import combine, prepare_route


@torch.inference_mode()
def main():
    torch.manual_seed(479)
    for batch, top_k in ((1, 8), (4, 8), (7, 5), (8, 8)):
        experts, hidden, intermediate, block_m = 72, 80, 96, 16
        opts = {"device": "cuda", "dtype": torch.float16}
        a = torch.randn(batch, hidden, **opts) * 0.1
        weights = (torch.randn(experts, hidden, 2 * intermediate, **opts) * 0.1,
                   torch.randn(experts, intermediate, hidden, **opts) * 0.1)
        # Every token uses the same experts, in different orders. The 64-slot
        # case places matches across both words, including bits 31, 32 and 63.
        ids = torch.rand(batch, top_k, device="cuda").argsort(dim=-1).contiguous()
        probs = torch.rand(batch, top_k, **opts)
        config = {"BLOCK_M": block_m}

        def reference():
            route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
            fc1 = grouped_gemm_direct(a, weights[0], route.offsets, config=config, token_ids=route.tokens,
                                      swiglu=True)
            fc2 = grouped_gemm_direct(fc1, weights[1], route.offsets, config=config)
            order = route.inverse.long()
            return fc1.index_select(0, order), fc2.index_select(0, order), combine(fc2, route.inverse, probs)

        graph_modes = {}
        for method in ("direct_slots", "expert_scan", "first_slot"):
            old_up, old_down, expected = reference()
            activation = project(a, weights[0], ids, block_m, swiglu=True, method=method)
            projected = project(activation, weights[1], ids, block_m, swiglu=False, method=method)
            assert_bitwise_equal(activation, old_up)
            assert_bitwise_equal(projected, old_down)

            def compute():
                return decode_slots(a, ids, probs, weights, block_m, method=method)

            assert_bitwise_equal(compute(), expected)
            graph_modes[method] = capture(compute)
        # Change to disjoint experts with empty experts between occupied ones.
        ids.copy_((torch.arange(batch * top_k, device="cuda").reshape(batch, top_k) * 5 + 1) % 71)
        a.neg_()
        probs.copy_(torch.rand_like(probs))
        _, _, expected = reference()
        for graph, output in graph_modes.values():
            graph.replay()
            assert_bitwise_equal(output, expected)
    print("FC1, FC2 and combine match with populated/empty experts and changed graph inputs")


if __name__ == "__main__":
    main()
