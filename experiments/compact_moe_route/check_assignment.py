"""Check assignment-only routing boundaries and projection parity on CUDA."""

import torch

from experiments.compact_moe_route.assignment_order import (
    assignment_forward, direct_slot_forward, prepare_assignments,
)
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from moe_forward import moe_forward, prepare_route


@torch.inference_mode()
def main():
    torch.manual_seed(8)
    for count in (0, 1, 8, 31, 32, 33, 512, 513, 65536, 65537):
        ids = torch.randint(32, (count, 1), device="cuda")
        sorted_ids, permutation = torch.sort(ids.flatten(), stable=True)
        for bitmap in (False, True):
            route = prepare_assignments(ids, 32, bitmap=bitmap)
            torch.testing.assert_close(route.assignments.long(), permutation, rtol=0, atol=0)
            expected = torch.bincount(sorted_ids, minlength=32).cumsum(0)
            torch.testing.assert_close(route.offsets.long(), expected, rtol=0, atol=0)
            assert route.assignments.dtype == (torch.uint16 if count <= 65536 else torch.int32)

    for tokens, top_k, experts, hidden, intermediate in (
        (1, 8, 32, 128, 80), (4, 8, 32, 128, 77), (32, 3, 8, 256, 128), (129, 4, 32, 1024, 512), (64, 8, 32, 513, 67),
    ):
        # Sampling with replacement covers repeated expert selections within a token.
        ids = torch.randint(experts, (tokens, top_k), device="cuda")
        if tokens == 4:
            ids.zero_()  # More than one GEMM row tile belongs to the same expert.
        probabilities = torch.rand(tokens, top_k, device="cuda").softmax(1)
        for dtype in (torch.float16, torch.bfloat16):
            a = torch.randn(tokens, hidden, device="cuda", dtype=dtype)
            up = torch.randn(experts, hidden, 2 * intermediate, device="cuda", dtype=dtype) * hidden**-0.5
            down = torch.randn(experts, intermediate, hidden, device="cuda", dtype=dtype) * intermediate**-0.5
            route = prepare_route(ids, experts, index_layout="mixed", kernel_sort=True)
            reference = moe_forward(a, up, down, ids, probabilities, route=route, fused_swiglu=True)
            layouts = ((0, None), (0, 128))
            if hidden % 64 == 0:
                layouts += ((64, None), (64, 128))
            for tile, width in layouts:
                result = assignment_forward(a, up, down, ids, probabilities, feature_tile=tile, panel_width=width)
                assert_bitwise_equal(result, reference)
            if ids.numel() <= 512:
                assert_bitwise_equal(direct_slot_forward(a, up, down, ids, probabilities), reference)
            if ids.numel() <= 256:
                for tile in (16, 32, 64):
                    assert_bitwise_equal(direct_slot_forward(a, up, down, ids, probabilities, fused_down_tile=tile),
                                         reference)
                for tile_tokens in (2, 4, 8):
                    for planned in (False, True):
                        assert_bitwise_equal(
                            direct_slot_forward(a, up, down, ids, probabilities, fused_down_tile=16,
                                                cursor_tokens=tile_tokens, cursor_plan=planned), reference)
                assert_bitwise_equal(
                    direct_slot_forward(a, up, down, ids, probabilities, fused_down_tile=16,
                                        cursor_tokens=4, cursor_plan=True, same_rank_plan=True), reference)
                for schedule in ("leaders", "experts", "bitmap"):
                    assert_bitwise_equal(direct_slot_forward(a, up, down, ids, probabilities, schedule=schedule),
                                         reference)
    print("Assignment boundaries, duplicate experts, FP16/BF16 and odd projection sizes passed.")


if __name__ == "__main__":
    main()
