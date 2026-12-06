"""Check native INT8 dot products with independently scaled reference rows."""

import torch
from torch.nn import functional as F

from src.moe_forward import moe_forward
from src.moe_quantization import quantize_expert_weights


def quantize(a):
    a = a.float()
    maxima = a.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(maxima > 0, maxima / 127, 1.0)
    codes = ((a / scales).abs() + 0.5).floor().clamp_max(127) * a.sign()
    return codes, scales


def project(a, weights, scales):
    codes, row_scales = quantize(a)
    return ((codes @ weights.float()) * scales * row_scales).to(a.dtype)


def reference(a, w1, w2, s1, s2, ids, p):
    result = []
    for row, expert_ids, probabilities in zip(a, ids.tolist(), p):
        contributions = []
        for expert, probability in zip(expert_ids, probabilities):
            gate, up = project(row, w1[expert], s1[expert]).chunk(2, dim=-1)
            feature = F.silu(gate) * up
            contributions.append(project(feature, w2[expert], s2[expert]).float() * probability)
        result.append(torch.stack(contributions).sum(0))
    return torch.stack(result).to(a.dtype)


@torch.no_grad()
def main():
    torch.manual_seed(919)
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn(17, 65, device="cuda", dtype=dtype) * 0.2
        a[0].zero_()
        w1 = torch.randn(7, 65, 142, device="cuda", dtype=dtype) * 0.2
        w2 = torch.randn(7, 71, 65, device="cuda", dtype=dtype) * 0.2
        q1, s1 = quantize_expert_weights(w1)
        q2, s2 = quantize_expert_weights(w2)
        ids = torch.randint(7, (17, 3), device="cuda", dtype=torch.int32)
        p = torch.rand(17, 3, device="cuda").softmax(1)
        args = (a, q1, q2, ids, p)
        opts = dict(weight_scales=(s1, s2), fused_swiglu=True, route_kernel_sort=True, activation_int8=True)
        for block_k in (16, 48):
            for option in ("config", "down_config"):
                try:
                    moe_forward(*args, **opts, **{option: {"BLOCK_K": block_k}})
                except ValueError as error:
                    assert str(error) == "W8A8 requires BLOCK_K to be a power of two >= 32"
                else:
                    raise AssertionError(f"W8A8 accepted {option} BLOCK_K={block_k}")
        expected = reference(a, q1, q2, s1, s2, ids, p)
        custom = moe_forward(*args, **opts, config={"BLOCK_K": 64}, down_config={"BLOCK_K": 64})
        torch.testing.assert_close(custom, expected, rtol=0.02, atol=0.003)
        moe_forward(*args, **opts)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = moe_forward(*args, **opts)
        for _ in range(2):
            ids.add_(1).remainder_(7)
            p.copy_(p.roll(1, 1))
            graph.replay()
            expected = reference(a, q1, q2, s1, s2, ids, p)
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.003)
    print("FP16/BF16 W8A8 references, zero rows, odd dimensions, tile validation and changed-route graph replay passed.")


if __name__ == "__main__":
    main()
