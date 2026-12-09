"""How much of a 2D x 2D bfloat16 grouped_mm call on SM8x is the zero fill of its output?

bf16bf16_grouped_gemm_impl_sm80 calls out.zero_() on the whole (G, M, N) output before the
CUTLASS kernel when the inner dimension is the grouped one, because the kernel skips groups
without rows. This times, in shuffled rounds:

  fused     torch._grouped_mm(a.t(), dy, offs), the CUTLASS kernel
  fallback  the same call on a view with M - 4, which the kernel does not take (C++ per-group loop)
  zero      out.zero_() on a (G, M, N) bfloat16 tensor that already exists
  empty     torch.empty of that size, the allocation both paths make

and then runs the fused call under the profiler to read the device time of each kernel.
If the zero fill explains the gap, fused - zero is close to fallback, and the profiler
shows the fill (a device memset) taking that share.
"""
import argparse, csv, random, statistics, time, torch
from torch.profiler import profile, ProfilerActivity

def wall(fn, inner):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(inner): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / inner * 1e3

def main():
    p = argparse.ArgumentParser(); p.add_argument("output"); p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--configs", nargs="*", default=["8,4096,1024", "16,4096,1024", "40,4096,1024", "16,2048,768", "40,2048,768", "40,1024,512", "2,4096,1024"])
    p.add_argument("--rows", type=int, nargs="*", default=[64, 512, 2048, 8192])
    args = p.parse_args()
    torch.manual_seed(0)
    out_rows = []
    for G, M, N in (tuple(map(int, c.split(","))) for c in args.configs):
        for rows in args.rows:
            a = torch.randn(rows, M, device="cuda", dtype=torch.bfloat16); dy = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
            at, a4t = a.t(), a[:, : M - 4].t()
            counts = torch.full((G,), rows // G); counts[: rows % G] += 1
            offs = counts.cumsum(0).to(torch.int32).cuda()
            buf = torch.empty(G, M, N, device="cuda", dtype=torch.bfloat16)
            fns = dict(fused=lambda: torch._grouped_mm(at, dy, offs=offs), fallback=lambda: torch._grouped_mm(a4t, dy, offs=offs),
                       zero=lambda: buf.zero_(), empty=lambda: torch.empty(G, M, N, device="cuda", dtype=torch.bfloat16))
            for fn in fns.values(): fn()
            inner = max(2, min(50, int(20 / max(wall(fns["fused"], 2), 0.05))))
            t = {k: [] for k in fns}
            for _ in range(args.rounds):
                order = list(fns); random.shuffle(order)
                for k in order: t[k].append(wall(fns[k], inner))
            med = {k: statistics.median(v) for k, v in t.items()}
            # Device time per kernel of the fused call.
            reps = 20
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(reps): fns["fused"]()
                torch.cuda.synchronize()
            kern = {}
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.lower().startswith("memcpy"):
                    kern[e.name] = kern.get(e.name, 0.0) + e.device_time_total / reps / 1e3
            # zero_ shows as "Memset (Device)"
            fill = sum(v for k, v in kern.items() if "fill" in k.lower() or k.lower().startswith("memset")); gemm = sum(v for k, v in kern.items() if "gemm" in k.lower() and "prepare" not in k.lower())
            other = sum(kern.values()) - fill - gemm
            row = dict(groups=G, m=M, n=N, rows=rows, out_mib=G * M * N * 2 / 2**20, fused_ms=med["fused"], fallback_m4_ms=med["fallback"], zero_ms=med["zero"], empty_ms=med["empty"],
                       fused_over_fallback=med["fused"] / med["fallback"], fused_minus_zero_over_fallback=(med["fused"] - med["zero"]) / med["fallback"],
                       prof_fill_ms=fill, prof_gemm_ms=gemm, prof_other_ms=other, prof_kernels=" | ".join(f"{k[:60]}={v:.4f}" for k, v in sorted(kern.items(), key=lambda x: -x[1])))
            out_rows.append(row)
            print(f"G={G:<3} M={M:<5} N={N:<5} rows={rows:<5} out {row['out_mib']:6.0f} MiB  fused {med['fused']:.4f}  fallback {med['fallback']:.4f}  zero {med['zero']:.4f}  empty {med['empty']:.4f} ms"
                  f"  fused/fb x{row['fused_over_fallback']:.2f}  (fused-zero)/fb x{row['fused_minus_zero_over_fallback']:.2f}  profiler: fill {fill:.4f} gemm {gemm:.4f} other {other:.4f} ms", flush=True)
            del a, dy, at, a4t, buf
    with open(args.output, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0])); wr.writeheader(); wr.writerows(out_rows)

if __name__ == "__main__":
    main()
