"""Where the time of the CUDA grouped_mm fallback goes (2D x 3D, MoE expert projection)."""
import sys, time, torch
torch.manual_seed(0)
G, K, N = 40, 1024, 512
w = torch.randn(G, K, N, device="cuda", dtype=torch.bfloat16)
def case(rows, skew):
    if skew:  # most rows on a few experts, many empty groups
        ids = torch.randint(0, 6, (rows,))
    else:
        ids = torch.randint(0, G, (rows,))
    counts = torch.bincount(ids, minlength=G)
    offs = counts.cumsum(0).to(torch.int32).cuda()
    a = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
    return a, offs, counts
def wall(fn, n=200):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3
def nosync(fn, n=200):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    e = (time.perf_counter() - t) / n * 1e3; torch.cuda.synchronize(); return e
for rows in (64, 512, 4096, 16384):
    for skew in (False, True):
        a, offs, counts = case(rows, skew)
        bounds = [0] + offs.tolist()
        out = torch.empty(rows, N, device="cuda", dtype=torch.bfloat16)
        def loop_all():
            for g in range(G):
                torch.mm(a[bounds[g]:bounds[g + 1]], w[g], out=out[bounds[g]:bounds[g + 1]])
        def loop_nonempty():
            for g in range(G):
                if bounds[g + 1] > bounds[g]:
                    torch.mm(a[bounds[g]:bounds[g + 1]], w[g], out=out[bounds[g]:bounds[g + 1]])
        f = lambda: torch._grouped_mm(a, w, offs=offs)
        one = lambda: torch.mm(a, w[0])
        print(f"rows={rows:<6} skew={skew!s:<5} empty={int((counts == 0).sum()):>2}  grouped_mm {wall(f):.3f} ms (cpu side {nosync(f):.3f})  py loop {wall(loop_all):.3f}  py nonempty {wall(loop_nonempty):.3f}  single mm of all rows {wall(one):.3f}")
