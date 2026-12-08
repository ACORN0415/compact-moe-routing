"""Latency and transient memory of torch.sparse.sampled_addmm on CUDA by dtype.

Paired shuffled rounds; reports the median time per call and the peak
allocation above the inputs. "bf16_manual_fp32" is the FP32 call on inputs
converted outside the timed region, i.e. the floor of the current fallback.
"""
import argparse, csv, random, statistics, torch

def make(m, n, k, degree, dtype, index_dtype, seed, layout="contiguous"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    cols = torch.rand((m, n), device="cuda", generator=g).topk(degree, dim=1).indices.sort(dim=1).values
    crow = torch.arange(0, m * degree + 1, degree, device="cuda", dtype=index_dtype)
    vals = torch.randn(m * degree, device="cuda", generator=g).to(dtype)
    c = torch.sparse_csr_tensor(crow, cols.reshape(-1).to(index_dtype), vals, size=(m, n))
    a = torch.randn((m, k), device="cuda", generator=g).to(dtype)
    b = torch.randn((k, n), device="cuda", generator=g).to(dtype)
    if layout == "transposed":  # mat2 passed as keys.mT, the attention use
        b = b.mT.contiguous().mT
    return c, a, b

def timed(fn, inner):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(inner):
        out = fn()
    end.record(); torch.cuda.synchronize()
    return start.elapsed_time(end) / inner

def peak(fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn(); torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - base
    held = torch.cuda.memory_allocated() - base
    del out
    return extra, held

def main():
    p = argparse.ArgumentParser(); p.add_argument("output")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--layout", default="contiguous", choices=["contiguous", "transposed"])
    p.add_argument("--shapes", nargs="*", default=["512,512,64,32", "2048,2048,64,32", "2048,2048,128,64", "4096,4096,128,64", "8192,8192,128,64", "8192,8192,256,128", "4096,4096,768,64"])
    args = p.parse_args()
    rows = []
    for shape in args.shapes:
        m, n, k, degree = map(int, shape.split(","))
        cases = {}
        for name, dtype in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
            c, a, b = make(m, n, k, degree, dtype, torch.int32, 7, args.layout)
            cases[name] = (lambda c=c, a=a, b=b: torch.sparse.sampled_addmm(c, a, b, beta=0.5, alpha=1.25))
            if name == "bf16":
                # The route the bfloat16 branch took before: FP32 copies, cuSPARSE, copy back.
                def old(c=c, a=a, b=b):
                    r = torch.sparse.sampled_addmm(c.float(), a.float(), b.float(), beta=0.5, alpha=1.25)
                    out = c.clone(); out.values().copy_(r.values()); return out
                cases["bf16_fp32_route"] = old
        times = {name: [] for name in cases}
        for fn in cases.values():
            timed(fn, 3)
        inner = max(1, min(50, int(20 / max(timed(cases["bf16"], 3), 0.01))))
        for _ in range(args.rounds):
            order = list(cases); random.shuffle(order)
            for name in order:
                times[name].append(timed(cases[name], inner))
        for name, fn in cases.items():
            extra, held = peak(fn)
            row = dict(layout=args.layout, m=m, n=n, k=k, degree=degree, nnz=m * degree, dtype=name, ms=statistics.median(times[name]),
                       ratio_to_fp32=statistics.median(x / y for x, y in zip(times[name], times["fp32"])),
                       ratio_to_fp16=statistics.median(x / y for x, y in zip(times[name], times["fp16"])),
                       ratio_to_old=statistics.median(x / y for x, y in zip(times[name], times["bf16_fp32_route"])),
                       peak_extra_mib=extra / 2**20, result_mib=held / 2**20)
            rows.append(row); print(row, flush=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
