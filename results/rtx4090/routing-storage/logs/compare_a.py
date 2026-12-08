"""3080 CSV와 4090 CSV를 나란히 놓는다 (56~63절). 수치는 전부 CSV에서 다시 계산한다."""
import csv, statistics as st, sys
from pathlib import Path
A = Path("results/rtx3080/routing-storage"); B = Path("results/rtx4090/routing-storage")
def load(d, f):
    p = d / f
    return list(csv.DictReader(p.open())) if p.exists() else []
def f(x, n=3): return "" if x in ("", None) else f"{float(x):.{n}f}"

def model(fname):
    print(f"\n### {fname} (forward ms; 비율=grouped_mm 대비, 괄호는 사분위)")
    a, b = load(A, fname), load(B, fname)
    key = lambda r: (r["batch"], r["length"], r["implementation"])
    da = {key(r): r for r in a}
    print("| 형태 | 구현 | 3080 ms | 3080 비율 | 4090 ms | 4090 비율 | 4090 피크 MB | next token |")
    print("|---|---|---|---|---|---|---|---|")
    for r in b:
        x = da.get(key(r))
        cell = lambda q: f"{float(q['forward_us'])/1e3:.1f}"
        rat = lambda q: f"{f(q['ratio_to_grouped_mm'])} ({f(q['grouped_q1'])}–{f(q['grouped_q3'])})"
        print(f"| {r['batch']}×{r['length']} | {r['implementation']} | {cell(x) if x else '–'} | {rat(x) if x else '–'} | {cell(r)} | {rat(r)} | {int(r['forward_peak_bytes'])/2**20:.0f} | {r['next_token_agrees']} |")

def train(fname, afile=None):
    print(f"\n### {fname} (학습 스텝 ms; 비율=grouped_mm 대비){' — 3080 쪽은 '+afile if afile else ''}")
    a, b = load(A, afile or fname), load(B, fname)
    key = lambda r: (r["batch"], r["length"], r["implementation"])
    da = {key(r): r for r in a}
    print("| 형태 | 구현 | 3080 ms | 3080 비율 | 3080 피크 MB(비율) | 4090 ms | 4090 비율 | 4090 피크 MB(비율) | 4090 MoE 보유 MB | loss 3080/4090 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in b:
        x = da.get(key(r))
        ms = lambda q: f(q["step_ms"], 1)
        rat = lambda q: f"{f(q['ratio_to_grouped_mm'])} ({f(q['grouped_q1'])}–{f(q['grouped_q3'])})" if q["ratio_to_grouped_mm"] else "–"
        pk = lambda q: f"{int(q['step_peak_bytes'])/2**20:.0f} ({f(q['peak_ratio_to_grouped_mm'])})"
        print(f"| {r['batch']}×{r['length']} | {r['implementation']} | {ms(x) if x else '–'} | {rat(x) if x else '–'} | {pk(x) if x else '–'} | {ms(r)} | {rat(r)} | {pk(r)} | {int(r['moe_retained_bytes'])/2**20:.0f} | {f(x['loss'],4) if x else '–'}/{f(r['loss'],4)} |")

def kernel():
    print("\n### grouped-mm-kernel.csv (호출당 µs; 비율=torch grouped_mm 대비)")
    a, b = load(A, "grouped-mm-kernel.csv"), load(B, "grouped-mm-kernel.csv")
    key = lambda r: (r["tokens"], r["method"], r["kind"])
    da = {key(r): r for r in a}
    print("| 종류 | 토큰(행, 최대 그룹) | 방법 | 3080 µs | 3080 비율 | 4090 µs | 4090 비율 (사분위) |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(b, key=lambda r: (r["kind"], int(r["tokens"]))):
        x = da.get(key(r))
        print(f"| {r['kind']} | {r['tokens']} ({r['rows']}, {r['largest_group']}) | {r['method']} | {f(x['call_us'],0) if x else '–'} | {f(x['ratio_to_torch']) if x else '–'} | {f(r['call_us'],0)} | {f(r['ratio_to_torch'])} ({f(r['q1'])}–{f(r['q3'])}) |")
    print("\nTriton 배율(grouped_mm 시간 / Triton 시간):")
    for d, rows in (("3080", a), ("4090", b)):
        for kind in ("forward", "forward+backward"):
            print(" ", d, kind, ", ".join(f"{r['rows']}행 {1/float(r['ratio_to_torch']):.2f}×" for r in rows if r["method"] == "triton" and r["kind"] == kind))

def layer(fname):
    print(f"\n### {fname} (층 하나 학습 스텝; 범위는 샘플 간 최소–최대)")
    a, b = load(A, fname), load(B, fname)
    def groups(rows):
        g = {}
        for r in rows: g.setdefault((r["model"], int(r["tokens"]), r["method"]), []).append(r)
        return g
    ga, gb = groups(a), groups(b)
    rng = lambda rows, c, n: f"{min(float(r[c]) for r in rows):.{n}f}–{max(float(r[c]) for r in rows):.{n}f}"
    print("| 경우 | 방법 | 3080 ms | 3080 비율 | 3080 피크 비율 | 4090 ms | 4090 비율 | 4090 피크 MB (비율) |")
    print("|---|---|---|---|---|---|---|---|")
    for k, rows in gb.items():
        x = ga.get(k)
        pk = f"{min(int(r['step_peak_bytes']) for r in rows)/2**20:.0f}–{max(int(r['step_peak_bytes']) for r in rows)/2**20:.0f} ({rng(rows,'peak_ratio',3)})"
        print(f"| {k[0]} {k[1]} | {k[2]} | {rng(x,'step_ms',2) if x else '–'} | {rng(x,'step_ratio',3) if x else '–'} | {rng(x,'peak_ratio',3) if x else '–'} | {rng(rows,'step_ms',2)} | {rng(rows,'step_ratio',3)} | {pk} |")
    cols = ["output_rel_l2", "grad_input_rel_l2", "grad_probs_rel_l2", "grad_gate_up_rel_l2", "grad_down_rel_l2"]
    vals = [float(r[c]) for r in b for c in cols if r["method"] != "grouped_mm"]
    if vals: print(f"\n4090: 출력·그래디언트의 grouped_mm 대비 상대 L2 {min(vals)*100:.2f}%–{max(vals)*100:.2f}%")

def finetune(fname, windows, evals):
    print(f"\n### {fname}")
    for d, name in ((A, "3080"), (B, "4090")):
        rows = load(d, fname)
        if not rows: print(name, "없음"); continue
        runs = {}
        for r in rows: runs.setdefault(r["run"], []).append(r)
        first = runs["grouped_mm"]
        for run, rs in runs.items():
            w = " / ".join(f"{st.mean(float(r['train_loss']) for r in rs[lo-1:hi]):.3f}" for lo, hi in windows)
            held = {int(r["step"]): float(r["held_out_loss"]) for r in rs if r["held_out_loss"]}
            e = " / ".join(f"{held[s-1]:.4f}" for s in evals)
            dist = st.mean(abs(float(r["train_loss"]) - float(q["train_loss"])) for r, q in zip(rs[-50:], first[-50:]))
            secs = max(float(r["seconds"]) for r in rs if r["seconds"])
            print(f"  {name} {run}: held-out 시작 {held[0]:.4f}; 구간 학습 손실 {w}; held-out {e}; 마지막 50스텝 첫 실행과의 평균 거리 {dist:.4f}; {secs:.1f} s")
        t = {run: max(float(r["seconds"]) for r in rs if r["seconds"]) for run, rs in runs.items()}
        tri = [k for k in t if k.startswith("triton")][0]
        print(f"  {name} 시간 비율 {tri}/grouped_mm = {t[tri]/t['grouped_mm']:.3f}")

model("triton-model.csv"); model("triton-model-split.csv"); model("triton-model-padded.csv")
train("triton-train.csv"); train("triton-train-frontier.csv"); train("triton-train-checkpointed.csv"); train("triton-train-padded.csv")
kernel()
for n in ("triton-layer-train.csv", "triton-layer-train-qwen.csv", "triton-layer-train-projected-granite.csv", "triton-layer-train-projected-qwen36.csv"): layer(n)
finetune("triton-finetune.csv", [(1,50),(101,150),(251,300)], [150,300])
print("  (3080의 현재 코드 재실행: triton-finetune-fused-backward.csv)")
finetune("triton-finetune-lr1e-4.csv", [(1,50),(251,300)], [300]); finetune("triton-finetune-lr3e-4.csv", [(1,50),(251,300)], [300])
for s in (0, 1): finetune(f"triton-finetune-long-seed{s}.csv", [(1,250),(501,750),(1251,1500)], [250,750,1500])
