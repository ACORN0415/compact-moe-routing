"""Verify split output pointers, padded strides, partial tiles, and FP16 residual donation."""

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_kv_turn_wave import capture_lane
from experiments.compact_moe_route.bench_model_peak_budget import full_route_donor
from experiments.compact_moe_route.joint_virtual_experts import run_virtual_experts


@torch.inference_mode()
def main():
    rows, hidden, intermediate, panel, experts, top_k = (3, 2), 132, 64, 65, 4, 2
    sentinel = 241.0
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(8216)

    def random(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=gen) * 0.0625

    weights = random(experts, hidden, 2 * intermediate), random(experts, intermediate, hidden)
    inputs = tuple(torch.empty((n, hidden + 9), device="cuda", dtype=dtype) for n in rows)
    residuals = tuple(torch.empty((n, hidden + 11), device="cuda", dtype=dtype) for n in rows)
    id_buffers = tuple(torch.empty((n, top_k), device="cuda", dtype=torch.int32) for n in rows)
    prob_buffers = tuple(torch.empty((n, top_k), device="cuda", dtype=dtype) for n in rows)
    actual = tuple((a[:, :hidden], i, p) for a, i, p in zip(inputs, id_buffers, prob_buffers, strict=True))
    skip_views = tuple(r[:, :hidden] for r in residuals)
    scale = 0.625
    cases = []
    for _ in range(2):
        state = []
        for n in rows:
            ids = torch.randperm(experts, generator=gen, device="cuda").to(torch.int32)
            state.append((random(n, hidden), torch.stack([ids.roll(row)[:top_k] for row in range(n)]),
                          torch.rand((n, top_k), generator=gen, device="cuda", dtype=dtype), random(n, hidden)))
        cases.append(state)

    def restore(state):
        for a, ids, probs, skip, values in zip(inputs, id_buffers, prob_buffers, residuals, state, strict=True):
            a.fill_(sentinel)
            skip.fill_(sentinel)
            values_a, values_ids, values_probs, values_skip = values
            a[:, :hidden].copy_(values_a)
            skip[:, :hidden].copy_(values_skip)
            ids.copy_(values_ids)
            probs.copy_(values_probs)

    for donate in (False, True):
        restore(cases[0])

        def step():
            return run_virtual_experts(*actual, weights, panel, 16,
                                       residuals=skip_views if donate else None, scale=scale)

        stream = torch.cuda.Stream()
        launch, = capture_lane(stream, (step,))
        for address in (0, 1, 0):
            state = cases[address]
            torch.cuda.synchronize()
            restore(state)
            packed = tuple(torch.cat(parts) for parts in zip(*(row[:3] for row in state), strict=True))
            expected = full_route_donor(*packed, weights, panel, 16).split(rows)
            if donate:
                expected = tuple(entry[3] + value * scale for entry, value in zip(state, expected, strict=True))
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                launch.graph.replay()
            stream.synchronize()
            for observed, target in zip(skip_views if donate else (a[:, :hidden] for a in inputs), expected, strict=True):
                assert_bitwise_equal(observed, target)
            assert all((a[:, hidden:] == sentinel).all().item() for a in (*inputs, *residuals))
            if donate:
                for a, row in zip(inputs, state, strict=True):
                    assert_bitwise_equal(a[:, :hidden], row[0])
    print("Six virtual combine and FP16 residual CUDA Graph replays matched exactly")


if __name__ == "__main__":
    main()
