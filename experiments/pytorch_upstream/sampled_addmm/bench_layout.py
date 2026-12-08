"""sampled_addmm on CUDA by operand layout, and the cost of copying into the fast layout.

"as_given" passes the operands in the stated layout. "copied" first copies mat1 to
row-major and mat2 to column-major inside the timed region.
"""
import argparse, csv, random, statistics, torch
from bench_sampled_addmm import make, timed, peak

def relayout(t, column_major):
    return t.mT.contiguous().mT if column_major else t.contiguous()

def main():
    p = argparse.ArgumentParser(); p.add_argument("output")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--shapes", nargs="*", default=["4096,4096,128", "8192,8192,128", "4096,4096,768", "512,512,64", "16384,16384,64"])
    p.add_argument("--degrees", type=int, nargs="*", default=[1, 4, 16, 64])
    p.add_argument("--dtypes", nargs="*", default=["fp32", "fp16", "bf16"])
    args = p.parse_args()
    dt = dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)
    rows = []
    for shape in args.shapes:
        m, n, k = map(int, shape.split(","))
        for degree in args.degrees:
            for name in args.dtypes:
                c, a, b = make(m, n, k, degree, dt[name], torch.int32, 7)
                cases = {}
                for a_col in (False, True):
                    for b_col in (False, True):
                        a_, b_ = relayout(a, a_col), relayout(b, b_col)
                        tag = f"mat1_{'col' if a_col else 'row'}/mat2_{'col' if b_col else 'row'}"
                        cases[tag + "/as_given"] = lambda a_=a_, b_=b_: torch.sparse.sampled_addmm(c, a_, b_)
                        if a_col or not b_col:
                            cases[tag + "/copied"] = lambda a_=a_, b_=b_: torch.sparse.sampled_addmm(c, relayout(a_, False), relayout(b_, True))
                for fn in cases.values():
                    timed(fn, 3)
                times = {t: [] for t in cases}
                inner = max(1, min(30, int(10 / max(timed(cases["mat1_row/mat2_row/as_given"], 3), 0.01))))
                for _ in range(args.rounds):
                    order = list(cases); random.shuffle(order)
                    for t in order:
                        times[t].append(timed(cases[t], inner))
                best = "mat1_row/mat2_col/as_given"
                for t, fn in cases.items():
                    extra, held = peak(fn)
                    row = dict(m=m, n=n, k=k, degree=degree, dtype=name, case=t, ms=statistics.median(times[t]),
                               ratio_to_fast_layout=statistics.median(x / y for x, y in zip(times[t], times[best])),
                               peak_extra_mib=extra / 2**20, result_mib=held / 2**20)
                    rows.append(row)
                    print(f"{m:>6} k={k:<4} d={degree:<3} {name} {t:<32} {row['ms']:8.3f} ms  x{row['ratio_to_fast_layout']:6.2f}  peak {row['peak_extra_mib']:7.2f}", flush=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
