"""Benchmark packed output with GPU offsets and pre-known host lengths."""

import csv
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.claude_grouped_gemm.grouped_gemm import (
    grouped_gemm_direct,
    grouped_gemm_mapped,
)
from src.grouped_gemm import grouped_gemm
from src.grouped_gemm_persistent import grouped_gemm_persistent


def padded_bmm(a, w, counts):
    max_rows = max(counts)
    packed = torch.stack([F.pad(part, (0, 0, 0, max_rows - rows))
                          for part, rows in zip(a.split(counts), counts)])
    result = torch.bmm(packed, w.transpose(-1, -2))
    return torch.cat([result[i, :rows] for i, rows in enumerate(counts)])


def measure(methods):
    samples = {name: [] for name in methods}
    names = list(methods)
    for repeat in range(7):
        shift = repeat % len(names)
        for name in names[shift:] + names[:shift]:
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(12):
                methods[name]()
            torch.cuda.synchronize()
            samples[name].append((perf_counter() - start) * 1e6 / 12)
    for name, method in methods.items():
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        output = method()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del output
        yield name, median(samples[name]), peak


@torch.no_grad()
def main():
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print(torch.__version__, torch.cuda.get_device_name())
    with open("grouped-gemm.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("groups", "rows", "k", "n", "distribution", "method",
                         "median_us_per_call", "peak_allocated_bytes"))
        for groups, rows, k, n in (
            (8, 64, 128, 128), (32, 256, 256, 512), (32, 1024, 256, 512), (8, 4096, 1024, 1408)
        ):
            for skew in (False, True):
                counts = [rows // groups] * groups
                if skew:
                    heavy_rows = rows * 3 // 4
                    counts = [0] * groups
                    counts[0] = heavy_rows
                    for index in range(rows - heavy_rows):
                        counts[1 + index % (groups - 1)] += 1
                a = torch.randn((rows, k), device="cuda", dtype=torch.float16)
                w = torch.randn((groups, n, k), device="cuda", dtype=torch.float16)
                transposed_w = w.transpose(-1, -2)
                offs = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
                methods = {
                    "pytorch-grouped-mm": lambda: F.grouped_mm(a, transposed_w, offs=offs),
                    "eager-loop": lambda: torch.cat([x @ y.T for x, y in zip(a.split(counts), w)]),
                    "padded-bmm": lambda: padded_bmm(a, w, counts),
                    "triton-device-offsets": lambda: grouped_gemm(a, w, offs),
                    "triton-persistent-packed": lambda: grouped_gemm_persistent(a, transposed_w, offs),
                    "claude-direct": lambda: grouped_gemm_direct(a, transposed_w, offs),
                    "claude-map-build-and-gemm": lambda: grouped_gemm_mapped(a, transposed_w, offs),
                }
                expected = methods["eager-loop"]()
                for method in methods.values():
                    for _ in range(3):
                        torch.testing.assert_close(method(), expected, rtol=0.003, atol=0.01)
                for name, time_us, peak in measure(methods):
                    record = (groups, rows, k, n, "skewed" if skew else "balanced",
                              name, round(time_us, 2), peak)
                    writer.writerow(record)
                    print(*record, flush=True)


if __name__ == "__main__":
    main()
