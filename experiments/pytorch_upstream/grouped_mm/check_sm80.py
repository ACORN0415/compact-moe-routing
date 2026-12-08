"""Check bfloat16 grouped_mm on an SM8x device against per-group FP32 products."""
import itertools, torch
torch.manual_seed(1)
dev = "cuda"
import os
VERBOSE = bool(os.environ.get("VERBOSE"))
def offsets(total, groups, mode, multiple=1):
    if mode == "even":
        counts = torch.full((groups,), total // groups)
        counts[-1] += total - counts.sum()
    elif mode == "skew":
        counts = torch.zeros(groups, dtype=torch.long); counts[min(1, groups - 1)] += total // 2; counts[max(groups - 2, 0)] += total - total // 2
    else:
        counts = torch.bincount(torch.randint(0, groups, (total // multiple,)), minlength=groups) * multiple
    return counts.cumsum(0).to(torch.int32).to(dev), [0] + counts.cumsum(0).tolist()
def close(actual, expected, what):
    torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2 * (expected.abs().max().item() if expected.numel() else 0.0) + 1e-6, msg=lambda m: f"{what}: {m}")
n_cases = 0
# 2D x 3D: rows of A are grouped (MoE forward and the gradient of the input).
for G, total, K, N, mode, b_col in itertools.product([1, 3, 40], [0, 5, 64, 1000], [16, 64, 136], [8, 48, 512], ["even", "skew", "random"], [False, True]):
    offs, bounds = offsets(total, G, mode)
    a = torch.randn(total, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(G, K, N, device=dev, dtype=torch.bfloat16) / K ** 0.5
    b_ = b.mT.contiguous().mT if b_col else b
    out = torch._grouped_mm(a, b_, offs=offs)
    assert out.shape == (total, N) and out.dtype == torch.bfloat16
    expected = torch.cat([a[bounds[g]:bounds[g + 1]].float() @ b[g].float() for g in range(G)]) if total else torch.zeros(0, N, device=dev)
    close(out, expected, f"2Dx3D G={G} total={total} K={K} N={N} {mode} b_col={b_col}")
    n_cases += 1
# 2D x 2D: the contraction dimension is grouped (gradient of the weights), A column-major, B row-major.
for G, total, M, N, mode in itertools.product([1, 3, 40], [0, 64, 1000], [16, 136], [8, 512], ["even", "skew", "random"]):
    offs, bounds = offsets(total, G, mode)
    a = torch.randn(total, M, device=dev, dtype=torch.bfloat16).t()      # (M, total), column-major
    b = torch.randn(total, N, device=dev, dtype=torch.bfloat16) / max(total, 1) ** 0.5
    if VERBOSE: print("2Dx2D", G, total, M, N, mode, bounds, flush=True)
    out = torch._grouped_mm(a, b, offs=offs)
    assert out.shape == (G, M, N)
    expected = torch.stack([a[:, bounds[g]:bounds[g + 1]].float() @ b[bounds[g]:bounds[g + 1]].float() for g in range(G)])
    close(out, expected, f"2Dx2D G={G} total={total} M={M} N={N} {mode}")
    n_cases += 1
print("cases", n_cases)
# Layouts the kernel does not take still work through the fallback.
offs, bounds = offsets(104, 4, "random")
a = torch.randn(24, 104, device=dev, dtype=torch.bfloat16).t(); b = torch.randn(4, 24, 16, device=dev, dtype=torch.bfloat16)
close(torch._grouped_mm(a, b, offs=offs), torch.cat([a[bounds[g]:bounds[g + 1]].float() @ b[g].float() for g in range(4)]), "column-major 2D A")
# Autograd through torch.nn.functional.grouped_mm.
offs, bounds = offsets(256, 8, "random")
a = torch.randn(256, 64, device=dev, dtype=torch.bfloat16, requires_grad=True); b = torch.randn(8, 64, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
torch.nn.functional.grouped_mm(a, b, offs=offs).float().square().sum().backward()
a32 = a.detach().float().requires_grad_(); b32 = b.detach().float().requires_grad_()
torch.cat([a32[bounds[g]:bounds[g + 1]] @ b32[g] for g in range(8)]).square().sum().backward()
close(a.grad, a32.grad, "grad a"); close(b.grad, b32.grad, "grad b")
print("fallback layout and autograd ok")
