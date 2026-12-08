"""Per-call cost of torch.mm on CUDA for small operands, by dtype."""
import time, torch
def wall(fn, n=2000):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6
for rows, k, n in ((8, 1024, 512), (128, 1024, 512), (8, 64, 64)):
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        a = torch.randn(rows, k, device="cuda", dtype=dt); b = torch.randn(k, n, device="cuda", dtype=dt)
        out = torch.empty(rows, n, device="cuda", dtype=dt)
        print(f"{rows}x{k}x{n} {str(dt):<15} mm {wall(lambda: torch.mm(a, b, out=out)):6.1f} us   add {wall(lambda: torch.add(a, a, out=a)):6.1f} us")
print(torch.backends.cuda.preferred_blas_library())
