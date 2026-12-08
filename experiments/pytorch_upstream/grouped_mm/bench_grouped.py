"""bfloat16 grouped_mm on CUDA against one torch.mm per group.

The per-group loop is what the fallback does in C++; as a Python loop it measured
slightly faster than the fallback itself, so it is a conservative stand-in that can be
paired with the new path in the same process. Offsets are already on the host for the loop.
"""
import argparse, csv, random, statistics, time, torch
import torch.nn.functional as F

def wall(fn, inner):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(inner): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / inner * 1e3

def main():
    p = argparse.ArgumentParser(); p.add_argument("output"); p.add_argument("--rounds", type=int, default=11)
    args = p.parse_args()
    torch.manual_seed(0)
    rows_out = []
    for G, K, N in ((40, 1024, 512), (8, 2048, 768), (128, 512, 256)):
        w = torch.randn(G, K, N, device="cuda", dtype=torch.bfloat16)
        for rows in (64, 512, 2048, 8192, 32768):
            for dist in ("uniform", "skewed"):
                ids = torch.randint(0, G, (rows,)) if dist == "uniform" else torch.randint(0, max(G // 8, 1), (rows,))
                counts = torch.bincount(ids, minlength=G)
                offs = counts.cumsum(0).to(torch.int32).cuda(); bounds = [0] + offs.tolist()
                a = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
                dy = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
                at = a.t()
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
                    new(); old()
                    inner = max(2, min(50, int(30 / max(wall(old, 2), 0.05))))
                    tn, to = [], []
                    for _ in range(args.rounds):
                        order = [("n", new), ("o", old)]; random.shuffle(order)
                        for tag, fn in order:
                            (tn if tag == "n" else to).append(wall(fn, inner))
                    ratios = sorted(x / y for x, y in zip(tn, to))
                    row = dict(groups=G, k=K, n=N, rows=rows, dist=dist, empty_groups=int((counts == 0).sum()), op=name,
                               grouped_mm_ms=statistics.median(tn), per_group_mm_ms=statistics.median(to),
                               ratio=statistics.median(ratios), ratio_q1=ratios[len(ratios) // 4], ratio_q3=ratios[3 * len(ratios) // 4])
                    rows_out.append(row)
                    print(f"G={G:<4} K={K:<5} N={N:<4} rows={rows:<6} {dist:<8} {name:<12} {row['grouped_mm_ms']:7.3f} vs {row['per_group_mm_ms']:7.3f} ms  x{row['ratio']:.2f}", flush=True)
    with open(args.output, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0])); wr.writeheader(); wr.writerows(rows_out)

if __name__ == "__main__":
    main()
