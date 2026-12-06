"""Check assignment boundaries and changed-ID replay for the tiny decode path."""

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.decode_slots import _dispatch_pair, decode_slot_pair, decode_slots, project
from src.moe_forward import _combine_kernel, combine, prepare_route


def check_residual_rounding():
    # Rounding the product before the add changes this FP16 result by one ULP.
    hidden, primary, secondary = 128, 65, 8
    scale = 0.21875
    opts = {"device": "cuda", "dtype": torch.float16}
    projection = torch.full((primary + secondary, hidden), 0.0570068359375, **opts)
    skips = torch.full_like(projection, -0.07257080078125)
    probabilities = torch.ones((primary + secondary, 1), device="cuda", dtype=torch.float32)
    output = torch.empty_like(projection)
    _combine_kernel[((output.numel() + 255) // 256,)](
        projection, None, probabilities[:primary], output, output.numel(), hidden, hidden, hidden, 1, 256,
        secondary_probs=probabilities[primary:], PRIMARY_ROWS=primary, residual=skips[:primary],
        secondary_residual=skips[primary:], RESIDUAL_SCALE=scale,
    )
    assert_bitwise_equal(output, skips + projection * scale)


@torch.inference_mode()
def main():
    torch.manual_seed(479)
    check_residual_rounding()
    for batch, top_k in ((1, 8), (4, 8), (7, 5), (8, 8)):
        experts, block_m = 72, 16
        hidden, intermediate = (81, 95) if top_k == 5 else (80, 96)
        opts = {"device": "cuda", "dtype": torch.float16}
        a = torch.randn(batch, hidden, **opts) * 0.1
        weights = (torch.randn(experts, hidden, 2 * intermediate, **opts) * 0.1,
                   torch.randn(experts, intermediate, hidden, **opts) * 0.1)
        # Every token uses the same experts, in different orders. The 64-slot
        # case places matches across both words, including bits 31, 32 and 63.
        ids = torch.rand(batch, top_k, device="cuda").argsort(dim=-1).contiguous()
        probs = torch.rand(batch, top_k, **opts)
        residual = torch.randn_like(a)
        scale = 0.22 if top_k == 8 else 1.0
        config = {"BLOCK_M": block_m}

        def reference():
            route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
            fc1 = grouped_gemm_direct(a, weights[0], route.offsets, config=config, token_ids=route.tokens,
                                      swiglu=True)
            fc2 = grouped_gemm_direct(fc1, weights[1], route.offsets, config=config)
            order = route.inverse.long()
            return fc1.index_select(0, order), fc2.index_select(0, order), combine(fc2, route.inverse, probs)

        graph_modes = {}
        methods = [("direct_slots", None), ("expert_scan", None), ("first_slot", None),
                   ("direct_slots+first_slot", None), ("expert_scan+direct_slots", None)]
        if batch > 1:
            methods.extend((("first_slot", batch // 2), ("first_slot", batch)))
        old_up, old_down, expected = reference()
        for method, cohort_rows in methods:
            slot_options = {"method": method, "cohort_rows": cohort_rows}
            up_method, down_method = _dispatch_pair(method)
            activation = project(a, weights[0], ids, block_m, swiglu=True, method=up_method,
                                 cohort_rows=cohort_rows)
            projected = project(activation, weights[1], ids, block_m, swiglu=False, method=down_method,
                                cohort_rows=cohort_rows)
            assert_bitwise_equal(activation, old_up)
            assert_bitwise_equal(projected, old_down)

            def compute():
                return decode_slots(a, ids, probs, weights, block_m, **slot_options)

            assert_bitwise_equal(compute(), expected)
            graph_modes[method, cohort_rows] = capture(compute)
        if batch > 1:
            cut = batch // 2
            first = tuple(t[:cut].clone() for t in (a, ids, probs))
            second = tuple(t[cut:].clone() for t in (a, ids, probs))
            for method in ("direct_slots", "expert_scan", "first_slot", "direct_slots+first_slot"):
                def compute_pair():
                    return decode_slot_pair(first, second, weights, block_m, method=method)

                assert_bitwise_equal(compute_pair(), expected)
                graph_modes[method, "pair"] = capture(compute_pair)
        def residual_single():
            return decode_slots(a, ids, probs, weights, block_m, method="direct_slots",
                                residual=residual, residual_scale=scale)

        assert_bitwise_equal(residual_single(), residual + expected * scale)
        residue_graphs = [capture(residual_single)]
        if batch > 1:
            first_skip, second_skip = residual[:cut].clone(), residual[cut:].clone()

            def residual_pair():
                return decode_slot_pair(first, second, weights, block_m, method="expert_scan",
                                        residuals=(first_skip, second_skip), residual_scale=scale)

            assert_bitwise_equal(residual_pair(), residual + expected * scale)
            residue_graphs.append(capture(residual_pair))
        # Change to disjoint experts with empty experts between occupied ones.
        ids.copy_((torch.arange(batch * top_k, device="cuda").reshape(batch, top_k) * 5 + 1) % 71)
        a.neg_()
        residual.neg_()
        probs.copy_(torch.rand_like(probs))
        if batch > 1:
            for original, left, right in zip((a, ids, probs), first, second, strict=True):
                left.copy_(original[:cut])
                right.copy_(original[cut:])
            first_skip.copy_(residual[:cut])
            second_skip.copy_(residual[cut:])
        _, _, expected = reference()
        for graph, output in graph_modes.values():
            graph.replay()
            assert_bitwise_equal(output, expected)
        for graph, output in residue_graphs:
            graph.replay()
            assert_bitwise_equal(output, residual + expected * scale)
    print("FC1, FC2, combine and residual match with populated/empty experts and changed graph inputs")


if __name__ == "__main__":
    main()
