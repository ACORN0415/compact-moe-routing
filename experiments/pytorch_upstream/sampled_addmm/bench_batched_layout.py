"""Batched sampled_addmm on CUDA by the layout of mat2, above the size threshold.

Above the threshold (nnz * K >= 2**23 and nnz >= columns) a row-major mat2 is copied to
column-major before the kernel runs. For a batched bfloat16 input the launcher then copied
it back to row-major, so the call held two copies and ran on the slow layout. This times
that case against a column-major mat2 passed as given and against one 2D call per matrix
of the batch, which never had the second copy. float32 goes through cuSPARSE and is the
control. "threshold" tells whether the shape is above the size threshold.
"""
import argparse, csv, random, statistics, torch
from bench_sampled_addmm import timed, peak

def make_batched(batch, m, n, k, degree, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    cols = torch.rand((batch, m, n), device="cuda", generator=g).topk(degree, dim=2).indices.sort(dim=2).values
    crow = torch.arange(0, m * degree + 1, degree, device="cuda", dtype=torch.int32).expand(batch, -1).contiguous()
    vals = torch.randn((batch, m * degree), device="cuda", generator=g).to(dtype)
    c = torch.sparse_csr_tensor(crow, cols.reshape(batch, -1).to(torch.int32), vals, size=(batch, m, n))
    a = torch.randn((batch, m, k), device="cuda", generator=g).to(dtype)
    b = torch.randn((batch, k, n), device="cuda", generator=g).to(dtype)
    return c, a, b

def main():
    p = argparse.ArgumentParser(); p.add_argument("output")
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--shapes", nargs="*", default=["4096,4096,128,4", "4096,4096,128,16", "4096,4096,128,64", "4096,4096,768,4", "4096,4096,768,16",
                                                   "4096,4096,768,64", "8192,8192,128,16", "8192,8192,128,64", "16384,16384,64,16", "16384,16384,64,64"])
    p.add_argument("--dtypes", nargs="*", default=["bf16", "fp32"])
    args = p.parse_args()
    dt = dict(fp32=torch.float32, fp16=torch.float16, bf16=torch.bfloat16)
    rows = []
    for shape in args.shapes:
        m, n, k, degree = map(int, shape.split(","))
        nnz = m * degree
        above = nnz * k >= 2**23 and nnz >= n
        for name in args.dtypes:
            c, a, b = make_batched(args.batch, m, n, k, degree, dt[name], 7)
            b_col = b.mT.contiguous().mT
            c2d = [torch.sparse_csr_tensor(c.crow_indices()[i], c.col_indices()[i], c.values()[i], size=(m, n)) for i in range(args.batch)]
            cases = {
                "batched/mat2_row": lambda: torch.sparse.sampled_addmm(c, a, b),
                "batched/mat2_col": lambda: torch.sparse.sampled_addmm(c, a, b_col),
                "per_matrix_2d/mat2_row": lambda: [torch.sparse.sampled_addmm(c2d[i], a[i], b[i]) for i in range(args.batch)],
            }
            ref = cases["batched/mat2_col"]().values()
            for t, fn in cases.items():
                out = fn()
                got = out.values() if t.startswith("batched") else torch.stack([o.values() for o in out])
                assert torch.allclose(got.float(), ref.float(), atol=0.5, rtol=5e-2), (shape, name, t)
                timed(fn, 3)
            times = {t: [] for t in cases}
            inner = max(1, min(30, int(10 / max(timed(cases["batched/mat2_row"], 3), 0.01))))
            for _ in range(args.rounds):
                order = list(cases); random.shuffle(order)
                for t in order:
                    times[t].append(timed(cases[t], inner))
            mat2_mib = b.numel() * b.element_size() / 2**20
            for t, fn in cases.items():
                extra, held = peak(fn)
                row = dict(batch=args.batch, m=m, n=n, k=k, degree=degree, nnz=nnz, threshold="above" if above else "below", dtype=name, case=t,
                           ms=statistics.median(times[t]),
                           ratio_to_mat2_col=statistics.median(x / y for x, y in zip(times[t], times["batched/mat2_col"])),
                           peak_extra_mib=extra / 2**20, result_mib=held / 2**20, mat2_mib=mat2_mib,
                           peak_extra_in_mat2=(extra - held) / 2**20 / mat2_mib)
                rows.append(row)
                print(f"B={args.batch} {m:>6} k={k:<4} d={degree:<3} {row['threshold']} {name} {t:<24} {row['ms']:8.3f} ms  x{row['ratio_to_mat2_col']:6.2f}  "
                      f"peak {row['peak_extra_mib']:8.2f} MiB (temp {row['peak_extra_in_mat2']:.2f} x mat2)", flush=True)
            del c, a, b, b_col, c2d
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
