#!/usr/bin/env python3
"""기저 프로필 요약: 유휴 구간의 GPU-Util/메모리/데스크톱 CPU 와 프로브 분포. usage: python3 baseline_profile.py > ../baseline-profile.md"""
import collections, csv, datetime, statistics as st
from pathlib import Path
M = Path(__file__).resolve().parents[1] / "monitor"
def gpu(tag):
    out = []
    for x in csv.DictReader((M / f"gpu-{tag}.csv").open(), skipinitialspace=True):
        try: out.append((datetime.datetime.strptime(x["timestamp"][:19], "%Y/%m/%d %H:%M:%S").timestamp(), int(x["utilization.gpu [%]"]), int(x["memory.used [MiB]"]), float(x["power.draw [W]"])))
        except ValueError: pass
    return out
def fbs(tag):
    v = []
    for line in (M / f"pmon-{tag}.log").open():
        f = line.split()
        if f and f[0][0] != "#" and len(f) >= 14 and f[13] == "VUNexHub":
            v.append((datetime.datetime.strptime(f[0] + f[1], "%Y%m%d%H:%M:%S").timestamp(), int(f[11]), f[5]))
    return v
def probe(name):
    return [(float(x["epoch"]), float(x["calib_ms"]), float(x["calib_max_ms"])) for x in csv.DictReader((M / f"probe-{name}.csv").open())]
E = lambda s: datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
hm = lambda t: datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S")
print("# 기저 프로필\n")
for tag, lo, hi in (("baseline", E("2026-12-09 10:08:20"), E("2026-12-09 10:17:48")), ("baseline3", None, None)):
    if not (M / f"gpu-{tag}.csv").exists(): continue
    g = gpu(tag); p3 = probe("baseline3") if tag == "baseline3" and (M / "probe-baseline3.csv").exists() else None
    if tag == "baseline3": lo, hi = g[0][0] + 5, (p3[0][0] - 8 if p3 else g[-1][0])
    idle = [x for x in g if lo <= x[0] < hi]
    u = collections.Counter(x[1] for x in idle)
    print(f"## 유휴 구간 {tag} ({hm(lo)}–{hm(hi)}, {len(idle)}초, 잠금을 쥐고 감시만)\n")
    print("- 전체 GPU-Util 분포(%: 초): " + ", ".join(f"{k}%: {v}" for k, v in sorted(u.items())))
    print(f"- 전력 중앙값 {st.median(x[3] for x in idle):.1f} W, 전체 메모리 {min(x[2] for x in idle)}–{max(x[2] for x in idle)} MiB")
    v = [x for x in fbs(tag) if lo <= x[0] < hi]; d = [(v[i][0], v[i][1] - v[i - 1][1]) for i in range(1, len(v))]
    print(f"- VUNexHub GPU 메모리 {min(x[1] for x in v)}–{max(x[1] for x in v)} MB; 1초 변화: 0 MB {sum(x == 0 for _, x in d)}초, +8~+24 MB {sum(8 <= x <= 24 for _, x in d)}초, 그 밖 {sum(not (x == 0 or 8 <= x <= 24) for _, x in d)}초; 2 GB 이상 해제 시각: {', '.join(hm(t) + f' ({x} MB)' for t, x in d if x <= -2000) or '없음'}")
    print(f"- pmon 의 VUNexHub sm% 값 분포: {dict(collections.Counter(x[2] for x in v).most_common())} ('-' 는 드라이버가 값을 내지 않은 초)")
    pr = [r for r in csv.DictReader((M / f"proc-{tag}.csv").open()) if lo <= float(r["epoch"]) < hi]
    for n in ("VUNexHub", "Xorg", "gnome-shell", "code"):
        c = sorted(float(r["cpu_pct_" + n]) for r in pr); print(f"- {n} CPU%: 중앙 {st.median(c):.1f}, 90% {c[int(len(c) * .9)]:.1f}, 최대 {c[-1]:.1f}")
    print(f"- 컴파일 프로세스 최대 {max(int(r['compilers']) for r in pr)}, load1 {min(float(r['load1']) for r in pr)}–{max(float(r['load1']) for r in pr)}\n")
print("## 프로브 (64×64 bfloat16 mm 16번, 동기화 포함, ms)\n")
print("| 프로브 | 방식 | 표본 | 최소 | 중앙 | 99% | 최대 | >1.2× | >1.5× | >3× | 중앙값이 1.1×를 넘은 초 |"); print("|---|---|---|---|---|---|---|---|---|---|---|")
for name, how in (("baseline", "0.1초 쉬고 측정(무효: 휴면 뒤 깨어나는 지연)"), ("test-busy1", "연속"), ("test-sleep1", "0.1초 쉬고 측정"), ("test-busy2", "연속"), ("test-sleep2", "0.1초 쉬고 측정"), ("baseline2", "연속 400초"), ("baseline3", "연속 330초"), ("run1", "벤치 전후 6초씩(첫 두 벤치는 0.05초 쉼)"), ("run2", "벤치 전후 6초씩 연속")):
    if not (M / f"probe-{name}.csv").exists(): continue
    p = probe(name); c = sorted(x[1] for x in p); b = c[0]
    sec = collections.defaultdict(list)
    for t, a, _ in p: sec[int(t)].append(a)
    slow = sum(st.median(v) > 1.1 * b for v in sec.values())
    f = lambda th: f"{sum(x > th * b for x in c) / len(c) * 100:.3f}%"
    print(f"| {name} | {how} | {len(c)} | {b:.4f} | {st.median(c):.4f} | {c[int(len(c) * .99)]:.4f} | {c[-1]:.4f} | {f(1.2)} | {f(1.5)} | {f(3)} | {slow}/{len(sec)} |")
