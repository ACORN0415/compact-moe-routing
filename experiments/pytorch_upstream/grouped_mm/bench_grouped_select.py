"""bfloat16 grouped_mm on SM8x: the fused CUTLASS kernel against the real per-group fallback.

For placing a kernel selection criterion that uses only what the host knows without reading
the offsets: the shapes and the number of groups. Every case times four things in shuffled
rounds:

  fused        torch._grouped_mm at (rows, K, N), which the SM8x kernel takes
  loop         one torch.mm per group in Python at the same shape (the stand-in used so far)
  fallback     torch._grouped_mm at (rows, K - 4, N), on views of the same tensors that drop
               the last 4 of the K elements (grouped_mm wants strides that are multiples of
               8 elements, which the views keep). K - 4 is not a multiple of 8, so
               sm80_grouped_mm_supported rejects it and the C++ per-group fallback runs, in the
               same process and build. It does 4 / K less work than the fused call.
  loop_k4      the Python loop at (rows, K - 4, N), the control for that substitution:
               loop_k4 / loop shows what the narrower K alone changes.

On a build whose sm80_grouped_mm_supported has a size criterion, "fused" is whatever that build
selects at (rows, K, N). The path column records what it was: after the timing each case runs
the call once under the profiler, and the per-group fallback shows as aten::mm calls. The
criterion_fallback column is the criterion of grouped-mm-sm8x-select recomputed here from the
shapes (fewer than 96 output tiles of 128 x 128 and an inner dimension of at least 512 per
group), whatever the build does. When path is "fallback", fused_ms is the real fallback at K
and fused_over_fallback shows how good a stand-in the K - 4 call is.

Another process that uses the GPU now and then (a desktop application is enough) makes every
kernel launch several times dearer while it is active, which slows the loop and the fallback
far more than the single fused launch. With --max-wait S a calibration (16 torch.mm of
64 x 64) is timed before and after each case; when either takes more than --calib-tol times
the fastest calibration seen so far, the script waits until the calibration is fast again (at
most S seconds) and measures the case again. calib_before_ms, calib_after_ms, attempts and
disturbed (1 when the kept measurement still had a slow calibration) are recorded either way.

"even" gives every group the same number of rows, "single" puts all rows into group 0,
"uniform" draws a group per row and "skewed" draws from the first groups // 8 groups, as
bench_grouped.py does. In weight_grad the kernel sees M = K, inner dimension = rows.
"""
import argparse, csv, itertools, random, statistics, time, torch

def wall(fn, inner):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(inner): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / inner * 1e3

def observed_path(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn()
    return "fallback" if any(e.key == "aten::mm" for e in prof.key_averages()) else "fused"

def criterion_fallback(M, K, N, G, min_tiles=96, max_k_per_group=512):
    # M, K, N of the kernel problem: forward (rows, K, N), weight_grad (K, rows, N)
    return -(-M // 128) * -(-N // 128) < min_tiles and K >= max_k_per_group * G

def group_counts(dist, G, rows):
    if dist == "even":
        base = torch.full((G,), rows // G); base[: rows % G] += 1; return base
    if dist == "single":
        return torch.tensor([rows] + [0] * (G - 1))
    ids = torch.randint(0, G if dist == "uniform" else max(G // 8, 1), (rows,))
    return torch.bincount(ids, minlength=G)

def main():
    p = argparse.ArgumentParser(); p.add_argument("output"); p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--groups", type=int, nargs="*", default=[1, 2, 4, 8, 16, 40])
    p.add_argument("--rows", type=int, nargs="*", default=[64, 512, 2048, 8192, 32768])
    p.add_argument("--kn", nargs="*", default=["512,256", "1024,512", "2048,768", "4096,1024"])
    p.add_argument("--configs", nargs="*", default=None, help="G,K,N triples; replaces --groups x --kn")
    p.add_argument("--dists", nargs="*", default=["even", "single"])
    p.add_argument("--budget-ms", type=float, default=20, help="target time of one timed batch of calls")
    p.add_argument("--max-wait", type=float, default=0, help="seconds to wait for a quiet GPU before measuring a disturbed case again; 0 never repeats")
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--calib-tol", type=float, default=1.3)
    args = p.parse_args()
    torch.manual_seed(0)
    ca, cb = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16), torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    def calib_fn():
        for _ in range(16): torch.mm(ca, cb)
    def calib(): return min(wall(calib_fn, 10) for _ in range(3))
    calib_best = min(calib() for _ in range(20))
    configs = [tuple(map(int, c.split(","))) for c in args.configs] if args.configs else \
        [(G, *map(int, kn.split(","))) for kn in args.kn for G in args.groups]
    rows_out = []
    for G, K, N in configs:
        w = torch.randn(G, K, N, device="cuda", dtype=torch.bfloat16)
        w4 = w[:, : K - 4]
        for rows in args.rows:
            a = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
            a4 = a[:, : K - 4]
            at, a4t = a.t(), a4.t()
            for dist in args.dists:
                if G == 1 and dist == "single" and "even" in args.dists:
                    continue
                counts = group_counts(dist, G, rows)
                offs = counts.cumsum(0).to(torch.int32).cuda(); bounds = [0] + offs.tolist()
                def loop_fwd(a_, w_):
                    out = torch.empty(rows, N, device="cuda", dtype=torch.bfloat16)
                    for g in range(G):
                        torch.mm(a_[bounds[g]:bounds[g + 1]], w_[g], out=out[bounds[g]:bounds[g + 1]])
                    return out
                def loop_dw(at_):
                    out = torch.empty(G, at_.shape[0], N, device="cuda", dtype=torch.bfloat16)
                    for g in range(G):
                        torch.mm(at_[:, bounds[g]:bounds[g + 1]], dy[bounds[g]:bounds[g + 1]], out=out[g])
                    return out
                cases = {
                    "forward": dict(fused=lambda: torch._grouped_mm(a, w, offs=offs), loop=lambda: loop_fwd(a, w),
                                    fallback=lambda: torch._grouped_mm(a4, w4, offs=offs), loop_k4=lambda: loop_fwd(a4, w4)),
                    "weight_grad": dict(fused=lambda: torch._grouped_mm(at, dy, offs=offs), loop=lambda: loop_dw(at),
                                        fallback=lambda: torch._grouped_mm(a4t, dy, offs=offs), loop_k4=lambda: loop_dw(a4t)),
                }
                for name, fns in cases.items():
                    for fn in fns.values(): fn()
                    for attempt in range(1, args.max_attempts + 1):
                        c0 = calib(); calib_best = min(calib_best, c0)
                        if args.max_wait and attempt < args.max_attempts:
                            waited = time.time()
                            while c0 > args.calib_tol * calib_best and time.time() - waited < args.max_wait:
                                time.sleep(1); c0 = calib(); calib_best = min(calib_best, c0)
                        inner = max(2, min(50, int(args.budget_ms / max(wall(fns["loop"], 2), 0.05))))
                        t = {k: [] for k in fns}
                        for _ in range(args.rounds):
                            order = list(fns); random.shuffle(order)
                            for k in order:
                                t[k].append(wall(fns[k], inner))
                        c1 = calib(); calib_best = min(calib_best, c1)
                        disturbed = max(c0, c1) > args.calib_tol * calib_best
                        if not disturbed or not args.max_wait:
                            break
                    med = {k: statistics.median(v) for k, v in t.items()}
                    def ratio(x, y):
                        r = sorted(p_ / q_ for p_, q_ in zip(t[x], t[y])); return statistics.median(r), r[len(r) // 4], r[3 * len(r) // 4]
                    rf, rf1, rf3 = ratio("fused", "fallback"); rl, _, _ = ratio("fused", "loop")
                    path = observed_path(fns["fused"])
                    crit = criterion_fallback(rows, K, N, G) if name == "forward" else criterion_fallback(K, rows, N, G)
                    row = dict(groups=G, k=K, n=N, rows=rows, dist=dist, empty_groups=int((counts == 0).sum()), max_group_rows=int(counts.max()), op=name,
                               fused_ms=med["fused"], loop_ms=med["loop"], fallback_k4_ms=med["fallback"], loop_k4_ms=med["loop_k4"],
                               fused_over_fallback=rf, fused_over_fallback_q1=rf1, fused_over_fallback_q3=rf3, fused_over_loop=rl,
                               fallback_over_loop_k4=ratio("fallback", "loop_k4")[0], loop_k4_over_loop=ratio("loop_k4", "loop")[0],
                               path=path, criterion_fallback=int(crit),
                               calib_before_ms=c0, calib_after_ms=c1, attempts=attempt, disturbed=int(disturbed))
                    rows_out.append(row)
                    print(f"G={G:<3} K={K:<5} N={N:<5} rows={rows:<6} {dist:<7} {name:<12} fused {med['fused']:8.4f}  fallback {med['fallback']:8.4f}  loop {med['loop']:8.4f} ms"
                          f"  fused/fallback x{rf:5.2f}  fused/loop x{rl:5.2f}  loop_k4/loop x{row['loop_k4_over_loop']:.2f}  {path}{'  DISTURBED' if disturbed else ''}{f'  attempts={attempt}' if attempt > 1 else ''}", flush=True)
            del a, dy, a4, at, a4t
        del w, w4
    with open(args.output, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0])); wr.writeheader(); wr.writerows(rows_out)

if __name__ == "__main__":
    main()
