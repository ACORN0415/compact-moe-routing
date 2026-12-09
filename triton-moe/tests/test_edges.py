"""Boundary inputs: empty and overloaded experts, one token, top-1, tile edges and index-width edges."""

import pytest
import torch

from reference import emulated, make_case, reference_fp64, run_layer
from test_reference import EMULATED, FP64, check
from triton_moe import KEEP_MODES, MAX_EXPERTS, MAX_TOP_K, experts_forward


def verify(case, keeps=("output",)):
    args = [case[name] for name in ("hidden", "gate_up", "down", "ids", "probs", "grad")]
    fp64, emulation = reference_fp64(*args), emulated(*args)
    results = {}
    for keep in keeps:
        results[keep] = run_layer(case, keep)
        check(results[keep], emulation, EMULATED, f"{keep} emulation")
        check(results[keep], fp64, FP64[case["hidden"].dtype], f"{keep} FP64")
    return results


# The GEMM tiles rows by 64 and the weight gradient by 32; the route is sorted in one program up to 512 rows
# and its inverse map is 8 bits wide up to 256 rows.
@pytest.mark.parametrize("rows", [1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1025])
def test_all_rows_on_one_expert(rows):
    results = verify(make_case(rows, 1, 6, 48, 40, pattern="one", seed=rows), KEEP_MODES)
    for result in results.values():
        for name in ("gate_up", "down"):
            unused = [e for e in range(6) if e != 3]
            assert not result[name][unused].any(), "an expert without rows must get an exactly zero gradient"


@pytest.mark.parametrize("tokens,top_k", [(40, 8), (400, 8), (9000, 2)])
def test_empty_experts(tokens, top_k):
    experts = 32
    case = make_case(tokens, top_k, experts, 64, 32, pattern="subset", seed=tokens)
    used = set(case["ids"].unique().tolist())
    assert experts - 1 not in used and 1 not in used and 0 in used
    result = verify(case, KEEP_MODES)["none"]
    unused = [e for e in range(experts) if e not in used]
    assert not result["gate_up"][unused].any() and not result["down"][unused].any()
    assert result["gate_up"][sorted(used)].flatten(1).any(dim=1).all()


@pytest.mark.parametrize("top_k", [1, 2, 8, 16, MAX_TOP_K])
def test_one_token(top_k):
    verify(make_case(1, top_k, 64, 96, 48, seed=top_k), KEEP_MODES)


@pytest.mark.parametrize("top_k", [1, 3, 16, MAX_TOP_K])
@pytest.mark.parametrize("tokens", [17, 700])
def test_top_k(tokens, top_k):
    verify(make_case(tokens, top_k, 40, 64, 32, seed=top_k))


@pytest.mark.parametrize("experts,tokens", [(1, 5), (1, 600), (2, 300), (3, 300), (17, 300), (MAX_EXPERTS, 60), (MAX_EXPERTS, 3000)])
def test_expert_counts(experts, tokens):
    verify(make_case(tokens, min(4, experts), experts, 32, 16, seed=experts))


# Column tiles are 128 (GEMM outputs, weight gradient), 32 (GEMM inner dimension) and 256 (combine).
@pytest.mark.parametrize("hidden,intermediate", [(1, 1), (2, 3), (31, 33), (33, 31), (127, 129), (129, 127), (128, 128),
                                                 (257, 65), (65, 257), (513, 16)])
def test_column_tile_edges(hidden, intermediate):
    verify(make_case(70, 3, 5, hidden, intermediate, seed=hidden + intermediate), KEEP_MODES)


@pytest.mark.parametrize("tokens,top_k", [(255, 1), (256, 1), (257, 1), (32, 8), (33, 8), (511, 1), (512, 1), (513, 1),
                                          (64, 8), (65, 8), (171, 3)])
def test_small_route_edges(tokens, top_k):
    verify(make_case(tokens, top_k, 7, 40, 24, pattern="duplicates", seed=tokens * top_k))


# 65,536 is where the token map and the inverse map change from 16 to 32 bits.
@pytest.mark.slow
@pytest.mark.parametrize("tokens,top_k", [(65535, 1), (65536, 1), (65537, 1), (8192, 8), (8193, 8), (32768, 2), (32769, 2),
                                          (70000, 3)])
def test_index_width_edges(tokens, top_k):
    verify(make_case(tokens, top_k, 8, 24, 16, pattern="duplicates", seed=top_k), ("output", "none"))


def test_zero_tokens():
    case = make_case(4, 8, 32, 64, 32)
    hidden = case["hidden"][:0].requires_grad_()
    gate_up, down = case["gate_up"].requires_grad_(), case["down"].requires_grad_()
    probs = case["probs"][:0].requires_grad_()
    for keep in KEEP_MODES:
        out = experts_forward(hidden, gate_up, down, case["ids"][:0], probs, keep=keep)
        assert out.shape == (0, 64) and out.dtype == hidden.dtype
        out.sum().backward()
        assert hidden.grad.shape == (0, 64) and probs.grad.shape == (0, 8)
        assert gate_up.grad.shape == gate_up.shape and not gate_up.grad.any() and not down.grad.any()


def test_zero_probabilities_and_zero_inputs():
    case = make_case(50, 4, 8, 32, 16)
    zero = run_layer({**case, "probs": torch.zeros_like(case["probs"])}, "output")
    assert not zero["out"].any() and not zero["hidden"].any() and not zero["gate_up"].any() and not zero["down"].any()
    assert zero["probs"].any()  # d out / d p is the expert output, whatever p is
    silent = run_layer({**case, "hidden": torch.zeros_like(case["hidden"])}, "output")
    assert not silent["out"].any() and not silent["gate_up"].any()


def test_large_magnitudes_stay_finite_where_the_reference_does():
    case = make_case(100, 4, 8, 64, 32, seed=5)
    case["hidden"] = case["hidden"] * 40  # gate pre-activations of a few hundred: exp(-gate) overflows FP32 for some
    verify(case, KEEP_MODES)
