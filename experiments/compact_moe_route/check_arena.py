"""Verify wave address bounds and bitwise CUDA replay on changed inputs."""

import torch

from experiments.compact_moe_route.assignment_order import assignment_forward
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.output_arena import arena_forward, plan_waves, prepare_wave_geometry


def check_geometry():
    h, f, k = 513, 129, 7
    for n in range(1000):
        for panel in (None, 128):
            width = panel or h
            policies = ((False, False), (True, False)) if panel else ((False, False), (True, False), (True, True))
            for hybrid, phase in policies:
                waves = plan_waves(n, h, f, k, panel_width=panel, hybrid=hybrid, phase=phase)
                finished = 0
                for wave in waves:
                    assert wave.start == finished
                    finished += wave.count
                    activation = wave.count * k * f if wave.borrow_activation else 0
                    pending = wave.count * k * width if wave.borrow_pending else 0
                    activation_start = (wave.start if phase else finished) * h
                    assert activation_start + activation <= n * h
                    assert max(finished * h, activation_start + activation) + pending <= n * h
                assert finished == n


@torch.inference_mode()
def main():
    check_geometry()
    torch.manual_seed(19)
    for n, k, h, f in ((0, 4, 32, 24), (7, 3, 29, 19), (129, 4, 128, 64), (513, 4, 256, 128)):
        for dtype in (torch.float16, torch.bfloat16):
            a = torch.randn(n, h, device="cuda", dtype=dtype)
            up = torch.randn(8, h, 2 * f, device="cuda", dtype=dtype) * h**-0.5
            down = torch.randn(8, f, h, device="cuda", dtype=dtype) * f**-0.5
            ids = torch.randint(8, (n, k), device="cuda")
            probs = torch.rand(n, k, device="cuda").softmax(1)
            methods = (("borrow", None), ("external", None), ("fixed", None), ("hybrid", 64),
                       ("phase", None), ("phasepack", None))
            geometry = prepare_wave_geometry(ids, h, f, 13)
            graphs = [capture(lambda: arena_forward(a, up, down, ids, probs, tail=13,
                                                     layout=method, panel_width=width, geometry=geometry))
                      for method, width in methods]
            for _ in range(2):
                a.neg_()
                ids.add_(1).remainder_(8)
                expected = assignment_forward(a, up, down, ids, probs)
                for graph, out in graphs:
                    graph.replay()
                    assert_bitwise_equal(out, expected)
    print("Arena bounds, output reuse on changed CUDA Graph inputs, FP16/BF16 and odd sizes passed.")


if __name__ == "__main__":
    main()
