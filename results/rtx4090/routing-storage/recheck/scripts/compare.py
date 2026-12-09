#!/usr/bin/env python3
"""원래 CSV 대 recheck run1 대 run2 를 키별로 맞춰 비율·절대 시간 차이를 계산하고, 감시 기록의 교란 구간과 겹친 행을 표시한다.
usage: python3 compare.py > ../compare.md   (저장소 루트가 아니어도 된다)

판정: 기준선이 아닌 행의 비율 차이 |new/orig - 1| 이 max(3%, 그 행의 사분위 범위 (q3-q1)/ratio; 원래·재측정 중 큰 쪽) 를 넘으면 '불일치'.
기준선 행(비율 1.0)과 모든 행의 절대 시간은 참고로만 내고(5% 초과 표시), 판정에는 쓰지 않는다.
"""
import ast, bisect, csv, datetime, re, statistics as st, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]          # results/rtx4090/routing-storage
C = R / "recheck"
RUNS = ("run1", "run2")
TOL = 0.03

# file: (key columns, absolute-time column, [(ratio, q1, q3)], env)
SPECS = {
    "triton-model.csv": (("batch", "length", "implementation"), "forward_us", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "triton-model-padded.csv": (("batch", "length", "implementation"), "forward_us", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "triton-train.csv": (("batch", "length", "implementation"), "step_ms", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "triton-train-frontier.csv": (("batch", "length", "implementation"), "step_ms", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "triton-train-checkpointed.csv": (("batch", "length", "implementation"), "step_ms", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "triton-train-padded.csv": (("batch", "length", "implementation"), "step_ms", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "grouped-mm-kernel.csv": (("kind", "tokens", "method"), "call_us", [("ratio_to_torch", "q1", "q3")]),
    "triton-layer-train.csv": (("model", "sample", "tokens", "method"), "step_ms", [("step_ratio", "q1", "q3")]),
    "triton-layer-train-qwen.csv": (("model", "sample", "tokens", "method"), "step_ms", [("step_ratio", "q1", "q3")]),
    "triton-layer-train-projected-qwen36.csv": (("model", "sample", "tokens", "method"), "step_ms", [("step_ratio", "q1", "q3")]),
    "segmented-jetmoe-windows.csv": (("split", "tokens", "method"), "combine_us", [("combine_ratio", None, None)]),
    "aten-layer-vs-transformers.csv": (("model", "sample", "tokens", "method"), "layer_us", [("layer_ratio", "layer_q1", "layer_q3")]),
    "aten-model.csv": (("kind", "batch", "tokens", "implementation"), "forward_us", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "aten-model-train.csv": (("batch", "tokens", "implementation"), "step_us", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "aten-model-generate.csv": (("batch", "prompt_tokens", "implementation"), "generate_us", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "aten-model-batched.csv": (("kind", "batch", "tokens", "implementation"), "forward_us", [("ratio_to_grouped_mm", "grouped_q1", "grouped_q3")]),
    "aten-layer-real-nosync.csv": (("model", "sample", "tokens", "method"), "layer_us", [("layer_ratio", "layer_q1", "layer_q3")]),
    "prob-order-timing.csv": (("model", "sample", "probabilities", "tokens", "method"), "combine_us", [("combine_ratio", "combine_q1", "combine_q3"), ("prepare_ratio", "prepare_q1", "prepare_q3")]),
    "segmented-checkpoints.csv": (("model", "sample", "tokens", "window", "segment_tokens", "method"), "combine_us", [("combine_ratio", "combine_q1", "combine_q3"), ("prepare_ratio", "prepare_q1", "prepare_q3")]),
}

def load(p):
    return list(csv.DictReader(p.open())) if p.exists() and p.stat().st_size else []
def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return None
def keyed(rows, keycols):
    d = {}
    for r in rows:
        k = tuple(r[c] for c in keycols); n = 0
        while (k + ((n,) if n else ())) in d: n += 1
        d[k + ((n,) if n else ())] = r
    return d

# ---------- 감시 기록 ----------
def ep(s): return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
class Mon:
    """run 별 감시 기록. 교란 신호:
    (a) 데스크톱 활동: VUNexHub CPU% >= 20 이거나 Xorg+gnome-shell CPU% >= 10 인 초(기저 유휴: VUNexHub 4~14%, Xorg·gnome-shell 0~4%),
    (b) VUNexHub GPU 메모리(fb)의 주기 밖 변화: 기저에서는 초당 +16 MB 로 2,534 MB 까지 늘고 5분마다 한 번 약 2.45 GB 를 푼다.
        그 밖의 1초 변화(+40 MB 초과 증가, 또는 -40 MB 초과 감소인데 2,000 MB 미만)를 센다. 주기적 해제 횟수는 따로 센다,
    (c) 벤치 직전·직후의 연속 프로브(64x64 mm 16번)."""
    def __init__(s, tag):
        s.tag = tag; s.fb = {}; s.t = []; s.cpu = []; s.desk = []; s.comp = []; s.probe = []
        p = C / "monitor" / f"pmon-{tag}.log"
        if p.exists():
            for line in p.open():
                f = line.split()
                if not f or f[0].startswith("#") or len(f) < 14 or f[4] != "G": continue
                t = datetime.datetime.strptime(f[0] + f[1], "%Y%m%d%H:%M:%S").timestamp()
                try: s.fb.setdefault(f[13], []).append((t, int(f[11])))
                except ValueError: pass
        for r in load(C / "monitor" / f"proc-{tag}.csv"):
            s.t.append(float(r["epoch"])); s.cpu.append(float(r["cpu_pct_VUNexHub"])); s.comp.append(int(r["compilers"]))
            s.desk.append(float(r["cpu_pct_Xorg"]) + float(r["cpu_pct_gnome-shell"]))
        for r in load(C / "monitor" / f"probe-{tag}.csv"):
            s.probe.append((float(r["epoch"]), float(r["calib_ms"])))
        s.probe_best = min((v for _, v in s.probe), default=None)
    def window(s, t0, t1):
        v = [(t, m) for t, m in s.fb.get("VUNexHub", []) if t0 - 1 <= t <= t1 + 1]
        d = [v[i][1] - v[i - 1][1] for i in range(1, len(v))]
        release = sum(x <= -2000 for x in d); odd = sum((x > 40) or (-2000 < x < -40) for x in d)
        i, j = bisect.bisect_left(s.t, t0), bisect.bisect_right(s.t, t1)
        cpu = s.cpu[i:j] or [0.0]; desk = s.desk[i:j] or [0.0]; comp = max(s.comp[i:j] or [0])
        busy = sum(1 for a, b in zip(cpu, desk) if a >= 20 or b >= 10)
        return dict(release=release, odd=odd, fb_min=min((m for _, m in v), default=0), fb_max=max((m for _, m in v), default=0),
                    cpu_max=max(cpu), cpu_mean=st.mean(cpu), desk_max=max(desk), busy=busy, secs=len(cpu), compilers=comp)

def bench_times(run):
    """telemetry-RUN.log -> {name: (start, end)} (마지막 시도)."""
    out = {}; p = C / "logs" / f"telemetry-{run}.log"
    if not p.exists(): return out
    for line in p.open():
        m = re.match(r"(\S+) attempt=\d+ rc=(\d+) start=(\d+) end=(\d+) max_compilers_during=(\d+)", line)
        if m: out[m.group(1)] = (int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(2)))
    return out
def row_times(run, name, keycols, day):
    """시각이 붙은 로그에서 행이 출력된 시각(=그 행 측정이 끝난 시각). {key: epoch}"""
    out = {}; p = C / "logs" / f"{run}-{name}.log"
    if not p.exists(): return out
    for line in p.open():
        m = re.match(r"(\d\d:\d\d:\d\d) (\{.*\})\s*$", line)
        if not m: continue
        try: d = ast.literal_eval(m.group(2))
        except Exception: continue
        k = tuple(str(d.get(c, "")) for c in keycols)
        out[k] = ep(f"{day} {m.group(1)}")
    return out

def pct(x): return "–" if x is None else f"{x * 100:.1f}%"
def main():
    mons = {r: Mon(r) for r in RUNS}; times = {r: bench_times(r) for r in RUNS}
    print("# 원래 CSV 대 recheck 비교\n")
    print(f"판정: 기준선이 아닌 행에서 |재측정 비율/원래 비율 − 1| > max(3%, 사분위 범위/비율) 이면 불일치. 절대 시간은 참고(5% 초과 수만 셈).\n")
    print("## 벤치별 요약\n")
    print("| 파일 | 행(비교한 비율 수) | 비율 차이 원래↔run1 중앙값/최대 | 원래↔run2 중앙값/최대 | run1↔run2 중앙값/최대 | 절대 시간 차이 원래↔run1 중앙값/최대 | 원래↔run2 | run1↔run2 | 불일치(원래↔run1, 원래↔run2, run1↔run2) | 절대 시간 5% 초과(run1, run2) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    mism = []; detail = {}
    for fname, (keycols, abscol, ratios) in SPECS.items():
        name = fname[:-4]
        data = {"orig": keyed(load(R / fname), keycols)}
        for r in RUNS: data[r] = keyed(load(C / r / fname), keycols)
        if not data["run1"] and not data["run2"]: continue
        pairs = (("orig", "run1"), ("orig", "run2"), ("run1", "run2"))
        dr = {p: [] for p in pairs}; da = {p: [] for p in pairs}; nm = {p: 0 for p in pairs}; n5 = {p: 0 for p in pairs}
        rt = {r: row_times(r, name, keycols, datetime.datetime.fromtimestamp(times[r][name][0]).strftime("%F")) if name in times[r] else {} for r in RUNS}
        nrat = 0
        for k, o in data["orig"].items():
            for a, b in pairs:
                x, y = data[a].get(k), data[b].get(k)
                if not x or not y: continue
                ax, ay = fl(x[abscol]), fl(y[abscol])
                if ax and ay:
                    d = ay / ax - 1; da[(a, b)].append(abs(d)); n5[(a, b)] += abs(d) > 0.05
                for rc, q1, q3 in ratios:
                    rx, ry = fl(x[rc]), fl(y[rc])
                    if not rx or not ry or (rx == 1.0 and ry == 1.0): continue
                    if (a, b) == pairs[0]: nrat += 1
                    d = ry / rx - 1
                    iqr = max(((fl(q[q3]) or 0) - (fl(q[q1]) or 0)) / fl(q[rc]) for q in (x, y)) if q1 else 0.0
                    dr[(a, b)].append(abs(d))
                    if abs(d) > max(TOL, iqr):
                        nm[(a, b)] += 1
                        mism.append((fname, k, rc, a, b, rx, ry, d, iqr, ax, ay))
        s = lambda v: f"{pct(st.median(v))} / {pct(max(v))}" if v else "–"
        print(f"| {fname} | {len(data['orig'])} ({nrat}) | " + " | ".join(s(dr[p]) for p in pairs) + " | " + " | ".join(s(da[p]) for p in pairs) +
              f" | {nm[pairs[0]]}, {nm[pairs[1]]}, {nm[pairs[2]]} | {n5[pairs[0]]}, {n5[pairs[1]]} |")
        detail[fname] = rt

    print("\n## 실행별 교란 기록 (벤치 구간)\n")
    print("열: 데스크톱 활동 초(VUNexHub CPU% >= 20 또는 Xorg+gnome-shell CPU% >= 10), VUNexHub GPU 메모리의 주기적 해제 횟수와 주기 밖 변화 횟수, 벤치 직전·직후 연속 프로브(64×64 mm 16번; 중앙값 ms 와 최솟값의 1.5배를 넘은 표본 비율), 컴파일 프로세스 최대 수.\n")
    print("| run | 벤치 | 시작 | 끝 | 초 | 데스크톱 활동 초 | VUNexHub CPU% 평균/최대 | Xorg+gnome CPU% 최대 | fb 범위 MB | 주기 해제 / 주기 밖 변화 | 프로브 전 (중앙 ms, >1.5×) | 프로브 후 | 컴파일 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in RUNS:
        best = mons[r].probe_best
        for name, (t0, t1, comp, rc) in times[r].items():
            w = mons[r].window(t0, t1)
            def pb(lo, hi):
                v = [x for t, x in mons[r].probe if lo <= t <= hi]
                if not v: return "–"
                if len(v) < 500: return "무효(휴면 프로브)"   # run1 의 첫 두 벤치는 --interval 0.05 프로브라 깨어나는 지연이 섞였다
                return f"{st.median(v):.4f}, {sum(x > 1.5 * best for x in v) / len(v) * 100:.2f}% (n={len(v)})"
            hm = lambda t: datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S")
            print(f"| {r} | {name}{'' if rc == 0 else f' (rc={rc})'} | {hm(t0)} | {hm(t1)} | {t1 - t0} | {w['busy']} | {w['cpu_mean']:.1f} / {w['cpu_max']:.1f} | {w['desk_max']:.1f} | {w['fb_min']}–{w['fb_max']} | {w['release']} / {w['odd']} | {pb(t0 - 12, t0)} | {pb(t1, t1 + 12)} | {comp} |")
    for r in RUNS:
        if mons[r].probe_best: print(f"\n{r}: 프로브 최솟값 {mons[r].probe_best:.4f} ms, 프로브 표본 {len(mons[r].probe)}개")

    print("\n## 불일치 행\n")
    if not mism: print("없음.")
    else:
        print("| 파일 | 키 | 비율 열 | 비교 | 앞 값 | 뒤 값 | 차이 | 사분위 범위 | 절대 시간 앞→뒤 | 재측정 쪽 그 행 측정 구간의 감시 기록 |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for fname, k, rc, a, b, rx, ry, d, iqr, ax, ay in mism:
            note = []
            for r in (a, b):
                if r == "orig": continue
                name = fname[:-4]; rt = detail[fname][r]
                if name not in times[r]: continue
                t0, t1 = times[r][name][:2]
                if k in rt:
                    ends = sorted(rt.values()); i = bisect.bisect_left(ends, rt[k]); w0 = ends[i - 1] if i else t0; w = mons[r].window(w0, rt[k])
                    note.append(f"{r} 행 {datetime.datetime.fromtimestamp(w0).strftime('%H:%M:%S')}–{datetime.datetime.fromtimestamp(rt[k]).strftime('%H:%M:%S')}: 활동 {w['busy']}초, CPU 최대 {w['cpu_max']:.0f}%, 해제 {w['release']}, 주기 밖 {w['odd']}")
                else:
                    w = mons[r].window(t0, t1); note.append(f"{r} 벤치 전체: 활동 {w['busy']}초, CPU 최대 {w['cpu_max']:.0f}%, 해제 {w['release']}, 주기 밖 {w['odd']}")
            print(f"| {fname} | {' '.join(map(str, k))} | {rc} | {a}→{b} | {rx:.3f} | {ry:.3f} | {d * 100:+.1f}% | {iqr * 100:.1f}% | {ax:.4g}→{ay:.4g} | {'; '.join(note)} |")

if __name__ == "__main__":
    main()
