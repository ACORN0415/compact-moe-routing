"""Verify partial panels and residual row strides on repeated model-shaped expert calls."""

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.retired_norm_workspace import plan_retired_norm, run_retired_norm
from src.moe_forward import moe_forward


@torch.inference_mode()
def main():
    torch.manual_seed(774)
    shape = tokens, hidden, intermediate, experts, top_k = 36, 160, 24, 7, 2
    plan = plan_retired_norm(*shape, 16, 3584, "prefix", column_tile=64)
    assert [stripe.width for stripe in plan.stripes] == [64, 128, 160]
    opts = {"device": "cuda", "dtype": torch.float16}
    image = torch.randn((tokens, hidden), **opts) * 0.1
    up = torch.randn((experts, hidden, 2 * intermediate), **opts) * 0.1
    down = torch.randn((experts, intermediate, hidden), **opts) * 0.1
    a_backing = torch.full((tokens * hidden + 32,), 71, **opts)
    a = a_backing[:tokens * hidden].view_as(image)
    residual_backing = torch.full((tokens, hidden + 16), 43, **opts)
    residual = residual_backing[:, 8:8 + hidden]
    source_residual = torch.randn_like(image)
    ids = torch.rand(tokens, experts, device="cuda").topk(top_k).indices
    probabilities = torch.rand(tokens, top_k, **opts)
    original = image, ids.clone(), probabilities.clone(), source_residual
    alternate = -image, (ids + 1) % experts, torch.rand_like(probabilities), -source_residual
    scratch = torch.empty(plan.external_elements, **opts)
    maps = (torch.empty(plan.route_capacity, device=a.device, dtype=torch.uint16),
            torch.empty(experts, device=a.device, dtype=torch.int32),
            torch.empty(plan.route_capacity, device=a.device, dtype=torch.uint16))

    def restore(fixture):
        for target, values in zip((a, ids, probabilities, residual), fixture, strict=True):
            target.copy_(values)

    restore(original)
    graph, output = capture(lambda: run_retired_norm(a, ids, probabilities, (up, down), residual, plan,
                                                     16, 0.22, scratch, maps))
    for fixture in (original, alternate, original):
        restore(fixture)
        expected = residual + 0.22 * moe_forward(a, up, down, ids, probabilities, fused_swiglu=True,
                                                  route_kernel_sort=True, config={"BLOCK_M": 16})
        graph.replay()
        assert_bitwise_equal(output, expected)
        assert (a_backing[tokens * hidden:] == 71).all().item()
        assert (residual_backing[:, :8] == 43).all().item()
        assert (residual_backing[:, -8:] == 43).all().item()
    print("Retired norm prefix, tail panel, padded residual stride and guards passed")


if __name__ == "__main__":
    main()
