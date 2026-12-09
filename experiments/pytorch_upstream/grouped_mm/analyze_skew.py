"""Compare builds on bench_grouped_tiles.py --tiles sel=0 CSVs (the path each build selects).

  loss    selected / fallback of the same run, where above 1 (the fallback is the K - 4 call
          scaled by loop / loop_k4): what the build costs against the code without the kernel
  wins    the same ratio where it is at most 1

With two CSVs the second is also compared case by case with the first (after / before).
"""
import argparse, csv, math, statistics as st

def gm(v): return math.exp(st.mean(map(math.log, v))) if v else float("nan")
def key(r): return (int(r["groups"]), int(r["k"]), int(r["n"]), int(r["rows"]), r["dist"], r["op"])
def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[key(r)] = dict(sel=float(r["sel_ms"]), fb=float(r["fallback_k4_ms"]) / float(r["loop_k4_over_loop"]), path=r["path"], disturbed=int(r["disturbed"]))
    return out

SUBSETS = [("all", lambda k: True), ("even + single (the 660)", lambda k: k[4] in ("even", "single")), ("even", lambda k: k[4] == "even"),
           ("single", lambda k: k[4] == "single"), ("hot", lambda k: k[4] == "hot"), ("forward", lambda k: k[5] == "forward"), ("weight_grad", lambda k: k[5] == "weight_grad")]

def line(name, d, keys):
    loss = [d[k]["sel"] / d[k]["fb"] for k in keys]; losing = [x for x in loss if x > 1]; won = [x for x in loss if x <= 1]
    return (f"  {name:<8} n={len(keys):<4} fallback path {sum(d[k]['path'] == 'fallback' for k in keys):>3} | loss worst {max(loss):5.2f}  gmean over losing {gm(losing):.3f} ({len(losing)})"
            f"  gmean(max(loss,1)) {gm([max(x, 1) for x in loss]):.3f}  >1.1x {sum(x > 1.1 for x in loss):>3}  >1.25x {sum(x > 1.25 for x in loss):>3}  >2x {sum(x > 2 for x in loss):>3}"
            f" | wins {len(won)} gmean {gm(won):.3f} | selected / fallback gmean {gm(loss):.3f}")

def main():
    p = argparse.ArgumentParser(); p.add_argument("csv", nargs="+"); p.add_argument("--names", nargs="*"); p.add_argument("--top", type=int, default=10)
    args = p.parse_args()
    data = [load(c) for c in args.csv]; names = args.names or [f"csv{i}" for i in range(len(data))]
    keys = [k for k in data[0] if all(k in d for d in data)]
    for n, d, c in zip(names, data, args.csv): print(f"{n}: {c}, {len(d)} cases, {sum(v['disturbed'] for v in d.values())} disturbed")
    for sname, f in SUBSETS:
        ks = [k for k in keys if f(k)]
        if not ks: continue
        print(f" {sname}")
        for n, d in zip(names, data): print(line(n, d, ks))
        if len(data) == 2:
            b, a = data
            r = [a[k]["sel"] / b[k]["sel"] for k in ks]
            won_b = [k for k in ks if b[k]["sel"] <= b[k]["fb"]]
            rw = [a[k]["sel"] / b[k]["sel"] for k in won_b]
            print(f"  {names[1]} / {names[0]} selected time: gmean {gm(r):.3f}  min {min(r):.2f}  max {max(r):.2f}  slower by >1.1x {sum(x > 1.1 for x in r)}  >1.25x {sum(x > 1.25 for x in r)}"
                  f" | on the {len(won_b)} cases {names[0]} won: gmean {gm(rw):.3f} max {max(rw):.2f}, still won {sum(a[k]['sel'] <= a[k]['fb'] for k in won_b)}")
    for n, d in zip(names, data):
        print(f" worst {args.top} losses of {n}:")
        for k in sorted(keys, key=lambda k: -d[k]["sel"] / d[k]["fb"])[:args.top]:
            print(f"   G={k[0]:<3} K={k[1]:<5} N={k[2]:<5} rows={k[3]:<6} {k[4]:<7} {k[5]:<12} {d[k]['path']:<8} selected {d[k]['sel']:.4f}  fallback {d[k]['fb']:.4f} ms  x{d[k]['sel'] / d[k]['fb']:.2f}")
    if len(data) == 2:
        b, a = data
        print(f" largest slowdowns {names[1]} / {names[0]}:")
        for k in sorted(keys, key=lambda k: -a[k]["sel"] / b[k]["sel"])[:args.top]:
            print(f"   G={k[0]:<3} K={k[1]:<5} N={k[2]:<5} rows={k[3]:<6} {k[4]:<7} {k[5]:<12} {b[k]['path']}->{a[k]['path']}  {b[k]['sel']:.4f} -> {a[k]['sel']:.4f} ms  x{a[k]['sel'] / b[k]['sel']:.2f}  (fallback {a[k]['fb']:.4f})")

if __name__ == "__main__":
    main()
