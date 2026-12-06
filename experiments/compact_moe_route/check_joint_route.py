"""Compare exact stable mixed-width route maps across two independent ID buffers."""

from itertools import product

import torch

from experiments.compact_moe_route.bench_kv_turn_wave import capture_lane
from experiments.compact_moe_route.joint_route import prepare_joint_route
from src.moe_forward import prepare_route


@torch.inference_mode()
def main():
    gen = torch.Generator(device="cuda").manual_seed(491)
    count = 0
    shapes = ((0, 0, 2, 7), (63, 65, 4, 1), (63, 66, 4, 7), (0, 765, 2, 7),
              (113, 147, 4, 1), (513, 255, 8, 32), (511, 259, 8, 64), (774, 652, 8, 127),
              (765, 0, 2, 1024), (509, 255, 2, 9), (32767, 32769, 1, 3), (32768, 32769, 1, 3))
    for (size_a, size_b, top_k, experts), tile in product(shapes, (128, 256, 512)):
        column_stride = 2 if (size_a, size_b, experts) == (509, 255, 9) else 1
        buffers = [torch.randint(experts, (n, top_k * column_stride), device="cuda", generator=gen)[:, ::column_stride]
                   for n in (size_a, size_b)]
        snapshots = [[torch.randint(experts, b.shape, device="cuda", generator=gen) for b in buffers]
                     for _ in range(2)]
        stream = torch.cuda.Stream()
        launch, = capture_lane(stream, (lambda: prepare_joint_route(*buffers, experts, block=tile),))
        for idx in (0, 1, 0):
            for target, source in zip(buffers, snapshots[idx], strict=True):
                target.copy_(source)
            expected = prepare_route(torch.cat(buffers), experts, kernel_sort=True, index_layout="mixed")
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                launch.graph.replay()
            stream.synchronize()
            for actual, reference in zip(launch.outputs[:3], expected[:3], strict=True):
                assert actual.dtype == reference.dtype and torch.equal(actual, reference)
            count += 1
    print(f"{count} stable routing map comparisons passed")


if __name__ == "__main__":
    main()
