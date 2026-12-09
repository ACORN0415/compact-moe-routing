"""Compare the build with the kernel selection criterion against the predictions made for it.

The criterion of grouped-mm-sm8x-select: fall back when the output has fewer than 96 tiles of
128 x 128 (per group in 2D x 2D) and K >= 512 * groups. "before" CSVs come from the build
without it (measure-4090-review), "after" CSVs from the build with it (measure-4090-select).

regret = time of the selected path / time of the faster of the two paths.
  predicted  both times from the before CSV (fused, and the fallback stand-in of that CSV)
  measured   an input the criterion keeps: both times from the after CSV.
             an input it moves: selected = the after call at full K, which now is the real
             fallback; fused = the before CSV, the only place the kernel was timed.
"""
import argparse, csv, math, statistics as st

def gm(v): return math.exp(st.mean(map(math.log, v))) if v else float("nan")
def tiles(m, n): return math.ceil(m / 128) * math.ceil(n / 128)
def crit(r):
    G, k, n, rows = int(r["groups"]), int(r["k"]), int(r["n"]), int(r["rows"])
    M, K = (rows, k) if r["op"] == "forward" else (k, rows)
    return tiles(M, n) < 96 and K >= 512 * G
def key(r): return (int(r["groups"]), int(r["k"]), int(r["n"]), int(r["rows"]), r["dist"], r["op"])
def load(path): return {key(r): r for r in csv.DictReader(open(path))}
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]
def dist_line(name, v):
    return f"  {name:<34} n={len(v):<4} gmean {gm(v):.3f}  median {q(v, .5):.2f}  p90 {q(v, .9):.2f}  p99 {q(v, .99):.2f}  worst {max(v):.2f}  >1.25x: {sum(x > 1.25 for x in v)}  >2x: {sum(x > 2 for x in v)}"

def select(before, after, title, top):
    b, a = load(before), load(after)
    assert b.keys() == a.keys()
    print(f"== {title}: {len(a)} cases ==")
    mism = [k for k, r in a.items() if (r["path"] == "fallback") != crit(r)]
    print(f"  observed path differs from the criterion in {len(mism)} cases; fallback observed in {sum(r['path'] == 'fallback' for r in a.values())}")
    rows = []
    for k, ra in a.items():
        rb = b[k]
        fused_b, fb_b = float(rb["fused_ms"]), float(rb["fallback_k4_ms"]) / float(rb["loop_k4_over_loop"])
        sel_a, fb_a = float(ra["fused_ms"]), float(ra["fallback_k4_ms"]) / float(ra["loop_k4_over_loop"])
        moved = crit(ra)
        pred = (fb_b if moved else fused_b) / min(fb_b, fused_b)
        meas = sel_a / min(sel_a, fused_b) if moved else sel_a / min(sel_a, fb_a)
        rows.append(dict(k=k, moved=moved, pred=pred, meas=meas, none=fused_b / min(fb_b, fused_b), sel_a=sel_a, fused_b=fused_b, fb_b=fb_b, fb_a=fb_a,
                         r_before=fused_b / fb_b, r_after=sel_a / fb_a))
    for name, f in (("all", lambda r: True), ("even / uniform", lambda r: r["k"][4] in ("even", "uniform")), ("single / skewed", lambda r: r["k"][4] in ("single", "skewed")),
                    ("forward", lambda r: r["k"][5] == "forward"), ("weight_grad", lambda r: r["k"][5] == "weight_grad")):
        s = [r for r in rows if f(r)]
        if not s: continue
        print(f" {name}: moved {sum(r['moved'] for r in s)} of {len(s)}")
        print(dist_line("no criterion (before)", [r["none"] for r in s]))
        print(dist_line("predicted regret", [r["pred"] for r in s]))
        print(dist_line("measured regret", [r["meas"] for r in s]))
    mv = [r for r in rows if r["moved"]]; kp = [r for r in rows if not r["moved"]]
    if mv:
        print(" moved inputs: real fallback at K (after) / stand-in for it (before, K - 4 scaled):")
        print(dist_line("", [r["sel_a"] / r["fb_b"] for r in mv]))
        print(" moved inputs: real fallback at K (after) / K - 4 stand-in in the same run:")
        print(dist_line("", [r["sel_a"] / r["fb_a"] for r in mv]))
        won = [r for r in mv if r["fused_b"] < r["sel_a"]]
        print(f" moved inputs the kernel would have won: {len(won)} of {len(mv)}, fallback / kernel gmean {gm([r['sel_a'] / r['fused_b'] for r in won]):.2f} worst {max([r['sel_a'] / r['fused_b'] for r in won], default=float('nan')):.2f}")
        lost = [r for r in mv if r["fused_b"] >= r["sel_a"]]
        print(f" moved inputs the kernel lost: {len(lost)}, kernel / fallback gmean {gm([r['fused_b'] / r['sel_a'] for r in lost]):.2f} worst {max([r['fused_b'] / r['sel_a'] for r in lost], default=float('nan')):.2f}")
    print(" kept inputs: kernel time after / before:")
    print(dist_line("", [r["sel_a"] / r["fused_b"] for r in kp]))
    print(dist_line("  (the reciprocal)", [r["fused_b"] / r["sel_a"] for r in kp]))
    print(f" total time of the selected path / always the kernel (before): gmean {gm([(r['sel_a'] if r['moved'] else r['fused_b']) / r['fused_b'] for r in rows]):.3f}")
    print(f" worst {top} by measured regret (G, K, N, rows, dist, op):")
    for r in sorted(rows, key=lambda r: -r["meas"])[:top]:
        G, K, N, R, d, op = r["k"]
        M, Kk = (R, K) if op == "forward" else (K, R)
        print(f"   G={G:<3} K={K:<5} N={N:<5} rows={R:<6} {d:<7} {op:<12} tiles={tiles(M, N):<5} K/G={Kk / G:<8.0f} {'moved' if r['moved'] else 'kept ':<5} selected {r['sel_a']:.4f} ms  other path {(r['fused_b'] if r['moved'] else r['fb_a']):.4f} ms  regret x{r['meas']:.2f} (predicted x{r['pred']:.2f})")
    print()
    return rows

def loop_csv(before, after, title, top):
    b, a = load(before), load(after)
    assert b.keys() == a.keys()
    print(f"== {title}: {len(a)} cases, the fallback stand-in is the per-group Python loop ==")
    rows = []
    for k, ra in a.items():
        rb = b[k]; moved = crit(ra)
        fused_b, loop_b, sel_a, loop_a = float(rb["grouped_mm_ms"]), float(rb["per_group_mm_ms"]), float(ra["grouped_mm_ms"]), float(ra["per_group_mm_ms"])
        pred = (loop_b if moved else fused_b) / min(loop_b, fused_b)
        meas = sel_a / min(sel_a, fused_b) if moved else sel_a / min(sel_a, loop_a)
        rows.append(dict(k=k, moved=moved, pred=pred, meas=meas, none=fused_b / min(fused_b, loop_b), sel_a=sel_a, fused_b=fused_b, loop_a=loop_a, loop_b=loop_b))
    for name, f in (("all", lambda r: True), ("even / uniform", lambda r: r["k"][4] in ("even", "uniform")), ("single / skewed", lambda r: r["k"][4] in ("single", "skewed"))):
        s = [r for r in rows if f(r)]
        print(f" {name}: moved {sum(r['moved'] for r in s)} of {len(s)}")
        print(dist_line("no criterion (before)", [r["none"] for r in s]))
        print(dist_line("predicted regret", [r["pred"] for r in s]))
        print(dist_line("measured regret", [r["meas"] for r in s]))
    mv = [r for r in rows if r["moved"]]
    if mv:
        print(dist_line(" moved: real fallback / loop (after)", [r["sel_a"] / r["loop_a"] for r in mv]))
        print(dist_line(" moved: real fallback / kernel", [r["sel_a"] / r["fused_b"] for r in mv]))
    print(dist_line(" kept: kernel after / before", [r["sel_a"] / r["fused_b"] for r in rows if not r["moved"]]))
    print(f" worst {top} by measured regret:")
    for r in sorted(rows, key=lambda r: -r["meas"])[:top]:
        G, K, N, R, d, op = r["k"]
        M, Kk = (R, K) if op == "forward" else (K, R)
        print(f"   G={G:<3} K={K:<5} N={N:<5} rows={R:<7} {d:<7} {op:<12} tiles={tiles(M, N):<6} K/G={Kk / G:<8.0f} {'moved' if r['moved'] else 'kept ':<5} selected {r['sel_a']:.4f} ms  other path {(r['fused_b'] if r['moved'] else r['loop_a']):.4f} ms  regret x{r['meas']:.2f} (predicted x{r['pred']:.2f})")
    print()

def against_base(d, base, runs):
    # bench_grouped.py on three builds: time of torch._grouped_mm / the same call on the base commit, which is the real fallback.
    bs = load(f"{d}/{base}")
    print(f"== bench_grouped.py, grouped_mm time / the base commit 186c856 (real fallback) ==")
    print(f"  {'groups':<8}{'dist':<9}" + "".join(f"{name + ' min..max gmean':>34}" for name in runs) + "   moved")
    data = {name: load(f"{d}/{f}") for name, f in runs.items()}
    for G in (8, 40, 128):
        for dist in ("uniform", "skewed", None):
            ks = [k for k in bs if k[0] == G and (dist is None or k[4] == dist)]
            line = f"  {G:<8}{dist or 'both':<9}"
            for name, dd in data.items():
                r = [float(dd[k]["grouped_mm_ms"]) / float(bs[k]["grouped_mm_ms"]) for k in ks]
                line += f"{f'{min(r):.2f}..{max(r):.2f}  {gm(r):.3f}':>34}"
            print(line + f"   {sum(crit(bs[k]) for k in ks)}")
    for name, dd in data.items():
        r = [float(dd[k]["grouped_mm_ms"]) / float(bs[k]["grouped_mm_ms"]) for k in bs]
        print(f"  all 60, {name}: gmean {gm(r):.3f} worst {max(r):.2f}; regret against the base commit gmean {gm([max(x, 1) for x in r]):.3f}")
    first, last = list(data.values())[0], list(data.values())[-1]
    r = [float(last[k]["grouped_mm_ms"]) / float(first[k]["grouped_mm_ms"]) for k in bs if not crit(bs[k])]
    print(dist_line(" kept inputs, after / before", r))
    for k in bs:
        if crit(bs[k]):
            print(f"   moved: G={k[0]} K={k[1]} N={k[2]} rows={k[3]} {k[4]} {k[5]}: " + "  ".join(f"{name} {float(dd[k]['grouped_mm_ms']):.4f} ms" for name, dd in data.items()) + f"  base {float(bs[k]['grouped_mm_ms']):.4f} ms")
    print()

def main():
    p = argparse.ArgumentParser(); p.add_argument("--dir", default="rtx4090"); p.add_argument("--top", type=int, default=15)
    p.add_argument("--select", nargs=2, metavar=("BEFORE", "AFTER"), help="only compare these two bench_grouped_select.py CSVs")
    args = p.parse_args(); d = args.dir
    if args.select:
        select(*args.select, "bench_grouped_select.py, even / single", args.top)
        return
    against_base(d, "baseline-186c856-grouped.csv", {"before": "sm80-grouped-review.csv", "after": "sm80-grouped-selected.csv"})
    select(f"{d}/sm80-grouped-select.csv", f"{d}/sm80-grouped-select-after.csv", "bench_grouped_select.py, even / single", args.top)
    select(f"{d}/sm80-grouped-select-validate.csv", f"{d}/sm80-grouped-select-validate-after.csv", "bench_grouped_select.py, 8 / 40 / 128 groups uniform / skewed", 8)
    loop_csv(f"{d}/sm80-grouped-large.csv", f"{d}/sm80-grouped-large-after.csv", "bench_grouped_large.py", args.top)

if __name__ == "__main__":
    main()
