"""Evaluate host-side kernel selection criteria for bfloat16 grouped_mm on SM8x.

Reads the benchmark CSVs and, for criteria that use only M, K, N of the kernel problem and
the number of groups (never the offsets), reports the fused / fallback time ratio of the
inputs each criterion would move to the fallback and of those it keeps on the fused kernel.

Kernel dimensions: M = mat_a.size(-2), K = mat_a.size(-1), N = mat_b.size(-1). In the forward
pass (2D x 3D) M is the total number of rows and K the width. In the weight gradient (2D x 2D)
M is the width and K the total number of rows, which the offsets split between the groups.

Fallback time: for bench_grouped_select.py CSVs the forced fallback at K - 4, scaled by
loop / loop_k4. For the other CSVs only the per-group Python loop is available.
"""
import argparse, csv, itertools, math, statistics as st, sys

def gm(v): return math.exp(st.mean(map(math.log, v))) if v else float("nan")
def tiles(m, n): return math.ceil(m / 128) * math.ceil(n / 128)

def load(path, kind):
    out = []
    for r in csv.DictReader(open(path)):
        G, k, n, rows = int(r["groups"]), int(r["k"]), int(r["n"]), int(r["rows"])
        if kind == "select":
            fused, fb = float(r["fused_ms"]), float(r["fallback_k4_ms"]) / float(r["loop_k4_over_loop"])
        else:
            fused, fb = float(r["grouped_mm_ms"]), float(r["per_group_mm_ms"])
        fwd = r["op"] == "forward"
        out.append(dict(op=r["op"], G=G, M=rows if fwd else k, K=k if fwd else rows, N=n, dist=r["dist"], fused=fused, fb=fb, r=fused / fb, two_d=not fwd))
    return out

# A criterion returns True when the input should go to the fallback.
def crit_none(x): return False
def crit_size(x): return x["M"] * x["K"] * x["N"] / x["G"] >= 2**32   # 094839fde86
def make(t0, r1, per_group=True, r1_2d=None):
    # Fallback when the output has fewer than t0 tiles of 128 x 128 (per group in 2D x 2D, where
    # one group may hold every row) and the inner dimension per group is at least r1.
    def c(x):
        t = tiles(x["M"], x["N"]) * (1 if per_group or not x["two_d"] else x["G"])
        return t < t0 and x["K"] / x["G"] >= (r1_2d if (r1_2d is not None and x["two_d"]) else r1)
    return c

def summarize(data, crit):
    moved = [x["r"] for x in data if crit(x)]; kept = [x["r"] for x in data if not crit(x)]
    res = [(x["fb"] if crit(x) else x["fused"]) / min(x["fb"], x["fused"]) for x in data]
    vs_fused = [(x["fb"] if crit(x) else x["fused"]) / x["fused"] for x in data]
    return dict(n=len(data), moved_n=len(moved), moved_min=min(moved, default=float("nan")), moved_gm=gm(moved), moved_max=max(moved, default=float("nan")),
                kept_gm=gm(kept), kept_max=max(kept, default=float("nan")), regret_gm=gm(res), regret_max=max(res), vs_fused_gm=gm(vs_fused))

def table(datasets, crits, out):
    hdr = f"{'dataset':<34}{'criterion':<34}{'n':>4} | {'moved':>5} {'min':>6} {'gmean':>6} {'max':>6} | {'kept':>5} {'gmean':>6} {'worst':>6} | {'regret gm':>9} {'worst':>6} | {'time vs fused':>13}"
    print(hdr, file=out); print("-" * len(hdr), file=out)
    for dname, data in datasets.items():
        for cname, c in crits.items():
            s = summarize(data, c)
            print(f"{dname:<34}{cname:<34}{s['n']:>4} | {s['moved_n']:>5} {s['moved_min']:>6.2f} {s['moved_gm']:>6.2f} {s['moved_max']:>6.2f} | {s['n'] - s['moved_n']:>5} {s['kept_gm']:>6.2f} {s['kept_max']:>6.2f} | "
                  f"{s['regret_gm']:>9.3f} {s['regret_max']:>6.2f} | {s['vs_fused_gm']:>13.3f}", file=out)
        print(file=out)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--dir4090", default="rtx4090"); p.add_argument("--dir3080", default="rtx3080")
    p.add_argument("--search", action="store_true", help="grid search of the two thresholds per dataset group")
    args = p.parse_args()
    sel = load(f"{args.dir4090}/sm80-grouped-select.csv", "select")
    val = load(f"{args.dir4090}/sm80-grouped-select-validate.csv", "select")
    large = load(f"{args.dir4090}/sm80-grouped-large.csv", "loop")
    g3080 = load(f"{args.dir3080}/sm80-grouped.csv", "loop")
    ds = {
        "4090 select even": [x for x in sel if x["dist"] == "even"],
        "4090 select single": [x for x in sel if x["dist"] == "single"],
        "4090 uniform (8/40/128 groups)": [x for x in val if x["dist"] == "uniform"],
        "4090 skewed (8/40/128 groups)": [x for x in val if x["dist"] == "skewed"],
        "4090 large even (vs loop)": [x for x in large if x["dist"] == "even"],
        "4090 large single (vs loop)": [x for x in large if x["dist"] == "single"],
        "3080 uniform (vs loop)": [x for x in g3080 if x["dist"] == "uniform"],
        "3080 skewed (vs loop)": [x for x in g3080 if x["dist"] == "skewed"],
    }
    if args.search:
        groups = {"4090": [x for k, v in ds.items() if k.startswith("4090") for x in v], "3080": [x for k, v in ds.items() if k.startswith("3080") for x in v]}
        for gname, data in groups.items():
            res = []
            for t0, r1, pg in itertools.product((16, 32, 48, 64, 96, 128, 192, 256), (32, 64, 128, 256, 512, 1024, 2048, 4096), (True, False)):
                s = summarize(data, make(t0, r1, pg)); res.append((s["regret_gm"], s["regret_max"], t0, r1, pg, s["moved_n"], s["kept_max"], s["moved_min"]))
            base = summarize(data, crit_none)
            print(f"{gname}: always fused regret gm {base['regret_gm']:.3f} worst {base['regret_max']:.2f}; best by regret geomean:")
            for r in sorted(res)[:8]:
                print(f"   tiles<{r[2]:<4} K/G>={r[3]:<5} {'per-group tiles' if r[4] else 'G x tiles in 2Dx2D'}: regret gm {r[0]:.3f} worst {r[1]:.2f} moved {r[5]} kept worst {r[6]:.2f} moved min {r[7]:.2f}")
            print("  best by worst regret, then geomean:")
            for r in sorted(res, key=lambda r: (round(r[1], 2), r[0]))[:8]:
                print(f"   tiles<{r[2]:<4} K/G>={r[3]:<5} {'per-group tiles' if r[4] else 'G x tiles in 2Dx2D'}: regret gm {r[0]:.3f} worst {r[1]:.2f} moved {r[5]} kept worst {r[6]:.2f} moved min {r[7]:.2f}")
        return
    crits = {
        "none (always fused)": crit_none,
        "M*K*N/G >= 2^32 (094839f)": crit_size,
        "P: tiles<96 & K/G>=256|512(2Dx2D)": make(96, 256, r1_2d=512),
        "P256: tiles<96 & K/G>=256": make(96, 256),
        "P512: tiles<96 & K/G>=512": make(96, 512),
        "Q: tiles<48 & K/G>=1024": make(48, 1024),
        "R: G x tiles<96 & K/G>=256|512": make(96, 256, per_group=False, r1_2d=512),
    }
    ds["4090 all of the above"] = [x for k, v in ds.items() if k.startswith("4090") for x in v]
    ds["3080 all of the above"] = [x for k, v in ds.items() if k.startswith("3080 ") for x in v]
    table(ds, crits, sys.stdout)

if __name__ == "__main__":
    main()
