"""작은 프로브: 64x64 bfloat16 torch.mm 16번(동기화 포함)의 시간을 주기적으로 잰다 (bench_grouped_select.py 의 calib 과 같은 구성).
usage: probe.py OUT.csv --seconds S [--interval 0.1]. 열: time,epoch,calib_ms(3번 중 최소),calib_max_ms(3번 중 최대)"""
import argparse, datetime, time, torch
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--seconds", type=float, default=10); p.add_argument("--interval", type=float, default=0.1)
a = p.parse_args()
ca = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16); cb = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
def wall(reps=10):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps):
        for _ in range(16): torch.mm(ca, cb)
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e3
for _ in range(50): wall()
f = open(a.out, "a", buffering=1)
if f.tell() == 0: f.write("time,epoch,calib_ms,calib_max_ms\n")
end = time.time() + a.seconds
while time.time() < end:
    v = [wall() for _ in range(3)]; t = time.time()
    f.write(f"{datetime.datetime.fromtimestamp(t).strftime('%F %T')},{t:.3f},{min(v):.4f},{max(v):.4f}\n")
    time.sleep(a.interval)
