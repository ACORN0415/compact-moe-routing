"""44절(분할 체크포인트)과 40절(모든 라우트) 3080·4090 비교. CSV에서 다시 계산."""
import csv, statistics as st
from pathlib import Path
A = Path("results/rtx3080/routing-storage"); B = Path("results/rtx4090/routing-storage")
def load(d, f):
    p = d / f
    return list(csv.DictReader(p.open())) if p.exists() and p.stat().st_size else []
def g(r, c, n=3):
    return "–" if r is None or r.get(c, "") == "" else f"{float(r[c]):.{n}f}"

def seg(fname):
    print(f"\n### {fname} (비율=같은 라운드의 mixed_arrays 대비)")
    a, b = load(A, fname), load(B, fname)
    key = lambda r: (r["sample"], r["method"])
    da = {key(r): r for r in a}
    print(f"행 수 3080 {len(a)} / 4090 {len(b)}; 4090 all_equal False 수: {sum(r['all_equal'] != 'True' for r in b)}")
    print("| 샘플 | 방법 | 바이트 | 준비 µs 3080 / 4090 | 준비 비율 3080 / 4090 | FC1 맵 µs(비율) 3080 / 4090 | rank 맵 µs(비율) 3080 / 4090 | 병합 µs(비율) 3080 / 4090 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in b:
        x = da.get(key(r))
        c = lambda q, s: f"{g(q, s+'_us', 1)} ({g(q, s+'_ratio')})"
        print(f"| {r['sample']} | {r['method']} | {r['resident_bytes']} | {g(x,'prepare_us',1)} / {g(r,'prepare_us',1)} | {g(x,'prepare_ratio')} / {g(r,'prepare_ratio')} | {c(x,'select')} / {c(r,'select')} | {c(x,'rank')} / {c(r,'rank')} | {c(x,'combine')} / {c(r,'combine')} |")

def generic(fname, keycols, valcols, title=""):
    print(f"\n### {fname} {title}")
    a, b = load(A, fname), load(B, fname)
    key = lambda r: tuple(r[c] for c in keycols)
    da = {key(r): r for r in a}
    flags = [c for c in b[0] if all(r[c] in ("True", "False") for r in b)] if b else []
    print(f"행 수 3080 {len(a)} / 4090 {len(b)}; 4090 불리언 열의 False 수: " + ", ".join(f"{c}={sum(r[c]=='False' for r in b)}" for c in flags))
    print("| " + " | ".join(keycols) + " | " + " | ".join(f"{v} 3080 / 4090" for v in valcols) + " |")
    print("|" + "---|" * (len(keycols) + len(valcols)))
    for r in b:
        x = da.get(key(r))
        print("| " + " | ".join(r[c] for c in keycols) + " | " + " | ".join(f"{g(x, v)} / {g(r, v)}" for v in valcols) + " |")

def prob():
    print("\n### prob-order-timing.csv (40절; 그룹별 중앙값, 병합은 mixed_arrays 대비 비율의 최소–최대)")
    a, b = load(A, "prob-order-timing.csv"), load(B, "prob-order-timing.csv")
    if not b: print("4090 없음"); return
    print(f"행 수 3080 {len(a)} / 4090 {len(b)}; 4090 outputs_equal False 수 {sum(r['outputs_equal'] != 'True' for r in b)}")
    def groups(rows):
        out = {}
        for r in rows:
            out.setdefault((r["model"], r["probabilities"], r["tokens"], r["experts"]), {}).setdefault(r["method"], []).append(r)
        return out
    ga, gb = groups(a), groups(b)
    med = lambda rows, c: st.median(float(r[c]) for r in rows if r[c] != "") if rows and any(r[c] != "" for r in rows) else None
    fm = lambda v, n=1: "–" if v is None else f"{v:.{n}f}"
    for k, methods in gb.items():
        print(f"\n**{k[0]} ({k[1]}), {k[2]}토큰, 전문가 {k[3]}** ({len(next(iter(methods.values())))}개 경우)")
        print("| 라우트 | 보관 B (4090) | 준비 µs 3080 / 4090 | FC1 µs 3080 / 4090 | rank µs 3080 / 4090 | 병합 비율 3080 | 병합 비율 4090 |")
        print("|---|---|---|---|---|---|---|")
        for m, rows in methods.items():
            xs = ga.get(k, {}).get(m, [])
            byt = sorted(int(r["resident_bytes"]) for r in rows)
            cr = lambda rs: "–" if not rs else f"{min(float(r['combine_ratio']) for r in rs):.2f}–{max(float(r['combine_ratio']) for r in rs):.2f}"
            print(f"| {m} | {byt[0]:,}" + (f"–{byt[-1]:,}" if byt[-1] != byt[0] else "") + f" | {fm(med(xs,'prepare_us'))} / {fm(med(rows,'prepare_us'))} | {fm(med(xs,'select_us'))} / {fm(med(rows,'select_us'))} | {fm(med(xs,'rank_us'))} / {fm(med(rows,'rank_us'))} | {cr(xs)} | {cr(rows)} |")
        for stage in ("prepare_us", "select_us", "rank_us"):
            order = lambda grp: [m for m, _ in sorted(((m, med(rs, stage)) for m, rs in grp.items() if med(rs, stage) is not None), key=lambda t: t[1])]
            oa, ob = order(ga.get(k, {})), order(methods)
            print(f"- {stage} 빠른 순 3080: {' < '.join(oa[:4])} … | 4090: {' < '.join(ob[:4])} … (1위 {'같음' if oa[:1]==ob[:1] else '다름'})")

seg("segmented-checkpoints.csv"); seg("segmented-checkpoints-density.csv")
generic("segmented-backward.csv", ["sample", "method"], ["backward_us", "backward_ratio"])
for n in ("top32", "top8", "top2-e8", "top2-e64"):
    generic(f"segmented-window-sweep-{n}.csv", ["method", "window_routes", "resident_bytes"], ["combine_us", "combine_ratio"])
generic("segmented-window-maps-top2.csv", ["experts", "stage|route"], ["us", "ratio_to_mixed"])
generic("segmented-jetmoe-windows.csv", ["split", "tokens", "method", "resident_bytes"], ["prepare_ratio", "fc1_ratio", "rank_ratio", "combine_ratio"])
generic("segmented-full-layer.csv", ["sample", "tokens", "method"], ["layer_us", "layer_ratio", "route_ratio", "route_share_of_layer"], "(45절)")
generic("segmented-repeat.csv", ["sample", "tokens", "trials"], ["wrong_prepare", "wrong_fc1", "wrong_rank"])
prob()
