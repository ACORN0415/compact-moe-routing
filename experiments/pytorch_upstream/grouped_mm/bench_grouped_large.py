"""bfloat16 grouped_mm on CUDA against one torch.mm per group, for few large groups.

bench_grouped.py covers 8 to 128 groups at one width each. This one covers the region where
the SM8x CUTLASS kernel can lose to cuBLAS: 2 to 8 groups with thousands to tens of thousands
of rows per group, at several widths. It is meant to place the size criterion in
sm80_grouped_mm_supported, so run it on a build that has no such criterion (otherwise the
large inputs take the fallback and both columns time the same path).

"even" gives every group the same number of rows. "single" puts all rows into group 0, which
is the worst case for the fused kernel and the best for the per-group loop. work_per_group is
rows * K * N / groups, the quantity the host can compute without reading the offsets.
"""
import argparse, csv, random, statistics, time, torch

def wall(fn, inner):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(inner): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / inner * 1e3

def main():
    p = argparse.ArgumentParser(); p.add_argument("output"); p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--max-input-mib", type=int, default=1536, help="skip cases whose rows x K input is larger than this")
    p.add_argument("--rows-per-group", type=int, nargs="*", default=[2048, 8192, 32768])
    args = p.parse_args()
    torch.manual_seed(0)
    rows_out = []
    for K, N in ((1024, 512), (2048, 768), (4096, 1024)):
        for G in (2, 4, 8):
            w = torch.randn(G, K, N, device="cuda", dtype=torch.bfloat16)
            for rows_per_group in args.rows_per_group:
                rows = G * rows_per_group
                if rows * K * 2 > args.max_input_mib << 20:
                    print(f"G={G:<2} K={K:<5} N={N:<5} rows={rows:<7} skipped: input larger than {args.max_input_mib} MiB", flush=True)
                    continue
                a = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
                dy = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
                at = a.t()
                for dist in ("even", "single"):
                    counts = torch.full((G,), rows_per_group) if dist == "even" else torch.tensor([rows] + [0] * (G - 1))
                    offs = counts.cumsum(0).to(torch.int32).cuda(); bounds = [0] + offs.tolist()
                    def loop_fwd():
                        out = torch.empty(rows, N, device="cuda", dtype=torch.bfloat16)
                        for g in range(G):
                            torch.mm(a[bounds[g]:bounds[g + 1]], w[g], out=out[bounds[g]:bounds[g + 1]])
                        return out
                    def loop_dw():
                        out = torch.empty(G, K, N, device="cuda", dtype=torch.bfloat16)
                        for g in range(G):
                            torch.mm(at[:, bounds[g]:bounds[g + 1]], dy[bounds[g]:bounds[g + 1]], out=out[g])
                        return out
                    cases = {
                        "forward": (lambda: torch._grouped_mm(a, w, offs=offs), loop_fwd),
                        "weight_grad": (lambda: torch._grouped_mm(at, dy, offs=offs), loop_dw),
                    }
                    for name, (new, old) in cases.items():
                        ref, got = old(), new()
                        step = max(1, ref.shape[0] // 4096)  # compare a sample of the rows; the float32 copies of all of them would not fit
                        ref_s, got_s = ref[::step].float(), got[::step].float()
                        rel_err = ((got_s - ref_s).abs().max() / ref_s.abs().max()).item()
                        del ref, got, ref_s, got_s
                        inner = max(2, min(50, int(30 / max(wall(old, 2), 0.05))))
                        tn, to = [], []
                        for _ in range(args.rounds):
                            order = [("n", new), ("o", old)]; random.shuffle(order)
                            for tag, fn in order:
                                (tn if tag == "n" else to).append(wall(fn, inner))
                        ratios = sorted(x / y for x, y in zip(tn, to))
                        row = dict(groups=G, k=K, n=N, rows=rows, dist=dist, empty_groups=int((counts == 0).sum()), op=name,
                                   grouped_mm_ms=statistics.median(tn), per_group_mm_ms=statistics.median(to),
                                   ratio=statistics.median(ratios), ratio_q1=ratios[len(ratios) // 4], ratio_q3=ratios[3 * len(ratios) // 4],
                                   rows_per_group=rows_per_group, work_per_group=rows * K * N // G, max_rel_err_vs_loop=rel_err)
                        rows_out.append(row)
                        print(f"G={G:<2} K={K:<5} N={N:<5} rows={rows:<7} {dist:<7} {name:<12} {row['grouped_mm_ms']:8.3f} vs {row['per_group_mm_ms']:8.3f} ms  x{row['ratio']:.2f}  work/group={row['work_per_group']:.2e}  err={rel_err:.1e}", flush=True)
                del a, dy, at
            del w
    with open(args.output, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0])); wr.writeheader(); wr.writerows(rows_out)

if __name__ == "__main__":
    main()
