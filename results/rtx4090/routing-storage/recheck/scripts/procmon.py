#!/usr/bin/env python3
"""GPU를 쓰지 않는 1초 간격 감시: 데스크톱 GPU 프로세스(VUNexHub, Xorg, gnome-shell, code)의 CPU 사용(jiffies 증분),
loadavg, 컴파일 프로세스 수를 CSV로 남긴다. usage: procmon.py OUT.csv"""
import os, sys, time, datetime
NAMES = ("VUNexHub", "Xorg", "gnome-shell", "code")
COMP = {"ninja", "cc1plus", "nvcc", "cicc", "cudafe++", "ld", "lto1"}
HZ = os.sysconf("SC_CLK_TCK")
def scan():
    cpu = {n: 0 for n in NAMES}; comp = 0
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            s = open(f"/proc/{p}/stat").read()
        except OSError: continue
        comm = s[s.index("(") + 1:s.rindex(")")]; f = s[s.rindex(")") + 2:].split()
        if comm in COMP: comp += 1
        if comm in cpu: cpu[comm] += int(f[11]) + int(f[12])
    return cpu, comp
out = open(sys.argv[1], "a", buffering=1)
if out.tell() == 0:
    out.write("time,epoch,load1,compilers," + ",".join(f"cpu_pct_{n}" for n in NAMES) + "\n")
prev, _ = scan(); t_prev = time.time()
while True:
    time.sleep(max(0.0, 1.0 - (time.time() % 1.0)))
    cur, comp = scan(); t = time.time(); dt = t - t_prev
    load1 = open("/proc/loadavg").read().split()[0]
    out.write(f"{datetime.datetime.fromtimestamp(t).strftime('%F %T')},{t:.2f},{load1},{comp}," +
              ",".join(f"{(cur[n] - prev[n]) / HZ / dt * 100:.1f}" for n in NAMES) + "\n")
    prev, t_prev = cur, t
