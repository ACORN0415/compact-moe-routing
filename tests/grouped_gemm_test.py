"""Validate packed grouped GEMM on a CUDA device and under graph replay."""

import torch

from src.grouped_gemm import grouped_gemm


def reference(a, w, counts):
    return torch.cat([part.float() @ weight.float().T
                      for part, weight in zip(a.split(counts), w)]).half()


def check(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0.003, atol=0.01)


def main():
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    for counts, k, n in (
        ([0], 7, 13), ([1], 31, 13), ([0, 1, 15, 16, 17, 0], 65, 73),
        ([1, 0, 31, 32, 0], 128, 256), ([0, 0, 512, 1, 7], 127, 65),
        ([4] * 64, 256, 512),
    ):
        a = torch.randn((sum(counts), k), device="cuda", dtype=torch.float16)
        weights = torch.randn((len(counts), n, k), device="cuda", dtype=torch.float16)
        offsets = torch.tensor(counts, dtype=torch.int32).cumsum(0, dtype=torch.int32).cuda()
        check(grouped_gemm(a, weights, offsets), reference(a, weights, counts))
    print("6 packed correctness cases passed")

    a = torch.randn((67, 65), device="cuda", dtype=torch.float16)
    weights = torch.randn((4, 73, 65), device="cuda", dtype=torch.float16)
    initial, changed = [3, 0, 32, 32], [0, 48, 0, 19]
    offsets = torch.tensor([3, 3, 35, 67], device="cuda", dtype=torch.int32)
    grouped_gemm(a, weights, offsets)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = grouped_gemm(a, weights, offsets)
    graph.replay()
    check(output, reference(a, weights, initial))
    offsets.copy_(torch.tensor([0, 48, 48, 67], device="cuda", dtype=torch.int32))
    graph.replay()
    check(output, reference(a, weights, changed))
    print("CUDA Graph replay passed with changed GPU offsets")


if __name__ == "__main__":
    main()
