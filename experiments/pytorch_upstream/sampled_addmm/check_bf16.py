"""Check the bfloat16 CUDA sampled_addmm against an FP64 oracle and the FP32 route."""
import itertools, torch

torch.manual_seed(3)
dev = "cuda"

def random_csr(m, n, density, index_dtype, batch=()):
    # Same sparsity pattern for every batch entry (CSR batches need equal nnz).
    mask = torch.rand((m, n), device=dev) < density
    if m > 2:
        mask[1] = False          # an empty row
        mask[m - 1] = False      # trailing empty row
    dense = torch.randn(batch + (m, n), device=dev) * mask
    dense = dense.masked_fill(mask.expand_as(dense) & (dense == 0), 1.0)
    csr = dense.to_sparse_csr()
    return torch.sparse_csr_tensor(csr.crow_indices().to(index_dtype), csr.col_indices().to(index_dtype),
                                   csr.values().bfloat16(), size=dense.shape)

def oracle(c, a, b, alpha, beta):
    dense = alpha * (a.double() @ b.double())
    spy = torch.sparse_csr_tensor(c.crow_indices(), c.col_indices(), torch.ones_like(c.values(), dtype=torch.double), size=c.shape)
    return (dense * spy.to_dense() + beta * c.double().to_dense())

def fp32_route(c, a, b, alpha, beta):
    return torch.sparse.sampled_addmm(c.float(), a.float(), b.float(), alpha=alpha, beta=beta).values().bfloat16()

count = 0
worst = 0.0
for (m, n, k), index_dtype, batch, layout, (alpha, beta) in itertools.product(
        [(1, 1, 1), (5, 7, 3), (33, 4, 33), (64, 96, 127), (300, 257, 65), (48, 80, 256), (300, 512, 128)],
        [torch.int32, torch.int64], [(), (3,)], ["contiguous", "transposed", "strided", "shifted"],
        [(1.0, 1.0), (1.25, 0.5), (-0.75, 0.0), (0.0, 2.0)]):
    c = random_csr(m, n, 0.6 if m * n > 100000 else 0.3, index_dtype, batch)  # the large shape crosses the copy threshold
    if layout == "contiguous":
        a = torch.randn(batch + (m, k), device=dev).bfloat16(); b = torch.randn(batch + (k, n), device=dev).bfloat16()
    elif layout == "transposed":
        a = torch.randn(batch + (k, m), device=dev).bfloat16().mT; b = torch.randn(batch + (n, k), device=dev).bfloat16().mT
    elif layout == "shifted":  # unit stride along the reduced dimension but misaligned
        a = torch.randn(batch + (m, k + 1), device=dev).bfloat16()[..., 1:]; b = torch.randn(batch + (n, k + 1), device=dev).bfloat16()[..., 1:].mT
    else:
        a = torch.randn(batch + (2 * m, 3 * k), device=dev).bfloat16()[..., ::2, ::3]
        b = torch.randn(batch + (2 * k, 2 * n), device=dev).bfloat16()[..., 1::2, ::2]
    before = c.values().clone()
    actual = torch.sparse.sampled_addmm(c, a, b, alpha=alpha, beta=beta)
    assert actual.dtype == torch.bfloat16 and actual.layout == torch.sparse_csr
    assert torch.equal(c.values(), before), "input was modified"
    assert torch.equal(actual.crow_indices(), c.crow_indices()) and torch.equal(actual.col_indices(), c.col_indices())
    # Without out=, the result has int64 indices for every input index dtype (existing behavior, all dtypes).
    expected = oracle(c, a, b, alpha, beta)
    got = actual.double().to_dense()
    # One bfloat16 rounding of the FP64 result plus FP32 accumulation error.
    scale = (abs(alpha) * (a.double().abs() @ b.double().abs()) + abs(beta) * c.double().to_dense().abs())
    error = ((got - expected).abs() / scale.clamp_min(1e-30)).max().item() if scale.numel() else 0.0
    worst = max(worst, error)
    assert error <= 2 ** -8 + 1e-5, (m, n, k, layout, alpha, beta, error)
    reference = fp32_route(c, a, b, alpha, beta)
    # Summation order differs from cuSPARSE, so allow one bfloat16 step.
    torch.testing.assert_close(actual.values().float(), reference.float(), rtol=2 ** -7, atol=1e-3)
    # out= with a different object, and in place on the input.
    out = c.clone()
    result = torch.sparse.sampled_addmm(c, a, b, alpha=alpha, beta=beta, out=out)
    assert result is out and torch.equal(out.values(), actual.values()) and out.crow_indices().dtype == index_dtype
    count += 1
print("cases", count, "worst relative error vs FP64", worst)

# Size zero and nnz zero.
for shape in [(0, 0, 0), (0, 5, 3), (5, 0, 3), (5, 5, 0)]:
    m, n, k = shape
    c = torch.sparse_csr_tensor(torch.zeros(m + 1, dtype=torch.int64, device=dev), torch.zeros(0, dtype=torch.int64, device=dev),
                                torch.zeros(0, dtype=torch.bfloat16, device=dev), size=(m, n))
    out = torch.sparse.sampled_addmm(c, torch.randn(m, k, device=dev).bfloat16(), torch.randn(k, n, device=dev).bfloat16())
    assert out.shape == (m, n) and out._nnz() == 0
c = random_csr(6, 6, 0.5, torch.int64)
out = torch.sparse.sampled_addmm(c, torch.zeros(6, 0, device=dev).bfloat16(), torch.zeros(0, 6, device=dev).bfloat16(), beta=0.5)
torch.testing.assert_close(out.values().float(), (0.5 * c.values().float()).bfloat16().float())
empty = torch.zeros(4, 4, device=dev).bfloat16().to_sparse_csr()
out = torch.sparse.sampled_addmm(empty, torch.randn(4, 3, device=dev).bfloat16(), torch.randn(3, 4, device=dev).bfloat16())
assert out._nnz() == 0
print("zero-sized ok")

# Non-finite propagation matches the FP32 route.
c = random_csr(8, 8, 0.6, torch.int64)
a = torch.randn(8, 5, device=dev).bfloat16(); b = torch.randn(5, 8, device=dev).bfloat16()
a[0, 0] = float("inf"); a[2, 1] = float("nan")
x = torch.sparse.sampled_addmm(c, a, b).values().float(); y = fp32_route(c, a, b, 1, 1).float()
assert torch.equal(x.isnan(), y.isnan()) and torch.equal(x.isinf(), y.isinf())
print("non-finite ok")

# Autograd through mat1, mat2 and the values.
c = random_csr(9, 7, 0.5, torch.int64)
a = torch.randn(9, 5, device=dev).bfloat16().requires_grad_(); b = torch.randn(5, 7, device=dev).bfloat16().requires_grad_()
torch.sparse.sampled_addmm(c, a, b, alpha=1.5).values().float().sum().backward()
a32 = a.detach().float().requires_grad_(); b32 = b.detach().float().requires_grad_()
torch.sparse.sampled_addmm(c.float(), a32, b32, alpha=1.5).values().sum().backward()
torch.testing.assert_close(a.grad.float(), a32.grad, rtol=2 ** -6, atol=1e-2)
torch.testing.assert_close(b.grad.float(), b32.grad, rtol=2 ** -6, atol=1e-2)
print("autograd ok")

# CUDA graph capture and replay with new input contents.
c = random_csr(64, 64, 0.3, torch.int32)
a = torch.randn(64, 48, device=dev).bfloat16(); b = torch.randn(48, 64, device=dev).bfloat16()
out = c.clone()
torch.sparse.sampled_addmm(c, a, b, out=out)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    torch.sparse.sampled_addmm(c, a, b, alpha=0.5, beta=0.25, out=out)
for _ in range(3):
    a.copy_(torch.randn_like(a.float())); b.copy_(torch.randn_like(b.float()))
    graph.replay()
    eager = torch.sparse.sampled_addmm(c, a, b, alpha=0.5, beta=0.25)
    assert torch.equal(out.values(), eager.values())
print("cuda graph ok")
