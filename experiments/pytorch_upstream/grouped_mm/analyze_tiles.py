"""Pick the tile of the SM8x grouped_mm kernel and the fallback criterion from bench_grouped_tiles.py.

Every case has the time of the kernel with the 128 x 128 tile (t128), with the 64 x 64 tile
(t64) and of the per-group fallback (the K - 4 call scaled by loop / loop_k4, as
analyze_select_after.py does). A policy maps the shapes and the number of groups, which is all
the host knows without reading the offsets, to one of the three.

  loss    time of the selected path / the fallback, where that is above 1: what the patch costs
          against the code before it
  regret  time of the selected path / the fastest of the three

--sync-ms adds the cost of reading the offsets on the host to the kernel paths of the policy
"offsets", which picks the fastest of the three for every input (an upper bound for any rule
that reads the offsets; the fallback reads them anyway).
"""
import argparse, csv, math, statistics as st

def gm(v): return math.exp(st.mean(map(math.log, v))) if v else float("nan")
def cd(a, b): return -(-a // b)

def load(path):
    out = []
    for r in csv.DictReader(open(path)):
        G, k, n, rows = int(r["groups"]), int(r["k"]), int(r["n"]), int(r["rows"])
        M, K = (rows, k) if r["op"] == "forward" else (k, rows)
        out.append(dict(G=G, k=k, n=n, rows=rows, dist=r["dist"], op=r["op"], M=M, K=K, N=n,
                        t128=float(r["t128_ms"]), t64=float(r["t64_ms"]), fb=float(r["fallback_k4_ms"]) / float(r["loop_k4_over_loop"]),
                        disturbed=int(r["disturbed"])))
    return out

def current(c):
    return "fb" if cd(c["M"], 128) * cd(c["N"], 128) < 96 and c["K"] >= 512 * c["G"] else "t128"

def make(tile_max, fb_tiles, fb_k, tile_edge=128):
    """t64 below tile_max tiles of 128 x 128, the fallback below fb_tiles tiles of the selected kernel with K >= fb_k per group."""
    def policy(c):
        t = cd(c["M"], 128) * cd(c["N"], 128)
        kern = "t64" if t < tile_max else "t128"
        e = 64 if kern == "t64" and tile_edge == 64 else 128
        if cd(c["M"], e) * cd(c["N"], e) < fb_tiles and c["K"] >= fb_k * c["G"]:
            return "fb"
        return kern
    return policy

def summarize(name, cases, policy, sync=0.0, verbose=False):
    sel, loss, regret, wins = [], [], [], []
    for c in cases:
        p = policy(c); t = c[p] + (sync if p != "fb" else 0.0)
        sel.append(p); loss.append(t / c["fb"]); regret.append(t / min(c["t128"], c["t64"], c["fb"]))
    losing = [x for x in loss if x > 1.0]
    won = [x for x in loss if x <= 1.0]
    line = (f"  {name:<34} fb {sel.count('fb'):>3} t64 {sel.count('t64'):>3} t128 {sel.count('t128'):>3} | loss: worst {max(loss):5.2f}  gmean(max(loss,1)) {gm([max(x, 1) for x in loss]):.3f}"
            f"  losing {len(losing):>3} (gmean {gm(losing):.2f})  >1.25x {sum(x > 1.25 for x in loss):>3}  >2x {sum(x > 2 for x in loss):>3}"
            f" | time/fallback gmean {gm(loss):.3f}  wins {len(won)} (gmean {gm(won):.2f}) | regret gmean {gm(regret):.3f} worst {max(regret):.2f}")
    print(line)
    if verbose:
        for x, c, p in sorted(zip(loss, cases, sel), key=lambda z: -z[0])[:verbose]:
            print(f"      G={c['G']:<3} K={c['k']:<5} N={c['n']:<5} rows={c['rows']:<6} {c['dist']:<7} {c['op']:<12} -> {p:<5} x{x:.2f}   t128 {c['t128']:.4f}  t64 {c['t64']:.4f}  fallback {c['fb']:.4f} ms")
    return loss

def main():
    p = argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--sync-ms", type=float, default=0.0); p.add_argument("--top", type=int, default=10)
    p.add_argument("--grid", action="store_true"); p.add_argument("--final", nargs=3, type=int, default=None, metavar=("TILE_MAX", "FB_TILES", "FB_K"))
    args = p.parse_args()
    cases = load(args.csv)
    print(f"{args.csv}: {len(cases)} cases, {sum(c['disturbed'] for c in cases)} disturbed")
    always = {k: (lambda c, k=k: k) for k in ("t128", "t64", "fb")}
    best_kernel = lambda c: "t64" if c["t64"] < c["t128"] else "t128"
    oracle = lambda c: min(("t128", "t64", "fb"), key=lambda k: c[k])
    subsets = [("all", lambda c: True), ("the 660 of bench_grouped_select (even, single)", lambda c: c["dist"] in ("even", "single")),
               ("even", lambda c: c["dist"] == "even"), ("single", lambda c: c["dist"] == "single"), ("hot", lambda c: c["dist"] == "hot"),
               ("forward", lambda c: c["op"] == "forward"), ("weight_grad", lambda c: c["op"] == "weight_grad")]
    final = make(*args.final) if args.final else None
    for name, f in subsets:
        s = [c for c in cases if f(c)]
        if not s: continue
        print(f" {name}: {len(s)}")
        summarize("current (c966d15, t128)", s, current, verbose=args.top if name == "all" else 0)
        summarize("always t128", s, always["t128"])
        summarize("always t64", s, always["t64"])
        summarize("faster kernel, never the fallback", s, best_kernel)
        summarize("offsets read: fastest of three", s, oracle, sync=args.sync_ms)
        if final: summarize(f"final {args.final}", s, final, verbose=args.top if name == "all" else 0)
    if args.grid:
        print(" grid (all cases): tile_max, fb_tiles, fb_k_per_group, tiles counted with the edge of the selected kernel or always 128")
        res = []
        for edge in (128, 64):
            for tm in (0, 16, 32, 48, 64, 96, 128, 192, 256, 10**9):
                for ft in (0, 8, 16, 32, 48, 64, 96, 128, 192, 384):
                    for fk in (256, 512, 1024, 2048, 4096) if ft else (512,):
                        pol = make(tm, ft, fk, edge); loss = [c[pol(c)] / c["fb"] for c in cases]
                        res.append((gm([max(x, 1) for x in loss]), max(loss), gm(loss), edge, tm, ft, fk))
        for key, title in ((lambda r: r[0], "by gmean of max(loss, 1)"), (lambda r: r[1], "by worst loss"), (lambda r: r[2], "by gmean of time / fallback")):
            print(f"  {title}:")
            for r in sorted(res, key=key)[:12]:
                print(f"    edge {r[3]:<4} tile_max {r[4]:<10} fb_tiles {r[5]:<4} fb_k {r[6]:<5} loss gmean {r[0]:.3f} worst {r[1]:.2f}  time/fallback gmean {r[2]:.3f}")

if __name__ == "__main__":
    main()
