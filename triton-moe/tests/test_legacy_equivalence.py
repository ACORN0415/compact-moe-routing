"""The package against the research implementation it was extracted from.

experiments/compact_moe_route/triton_train_layer.py stays in the repository
as the code the recorded benchmarks ran. This test runs both on the same
inputs and expects the same bits, so the two cannot drift apart unnoticed.
It is skipped outside a checkout of the repository.
"""

import sys
from pathlib import Path

import pytest
import torch

from reference import make_case, run_layer
from triton_moe import KEEP_MODES, _kernels

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "experiments" / "compact_moe_route" / "triton_train_layer.py").exists():
    pytest.skip("the research code is not next to this package", allow_module_level=True)
sys.path.insert(0, str(ROOT))
legacy = pytest.importorskip("experiments.compact_moe_route.triton_train_layer")
legacy_forward = pytest.importorskip("moe_forward")
legacy_gemm = pytest.importorskip("experiments.claude_grouped_gemm.grouped_gemm")

LEAVES = ("hidden", "gate_up", "down", "probs")
SHAPES = [
    (1, 8, 32, 64, 32, "uniform"),
    (64, 8, 32, 96, 48, "uniform"),
    (513, 2, 8, 200, 130, "duplicates"),
    (2048, 8, 32, 1024, 512, "uniform"),     # a Granite layer
    (512, 8, 256, 2048, 512, "uniform"),     # a Qwen layer
    (3000, 8, 256, 128, 64, "skewed"),
    (9000, 8, 32, 64, 32, "subset"),         # 72,000 rows: 32-bit inverse map
]


def run_legacy(case, keep):
    leaves = {name: case[name].detach().clone().requires_grad_() for name in LEAVES}
    out = legacy.FusedExperts.apply(leaves["hidden"], leaves["gate_up"], leaves["down"], case["ids"], leaves["probs"], keep)
    out.backward(case["grad"])
    return dict(out=out.detach(), **{name: leaves[name].grad for name in LEAVES})


@pytest.mark.parametrize("keep", KEEP_MODES)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_same_bits_as_the_research_layer(shape, keep):
    case = make_case(*shape[:5], pattern=shape[5], seed=3)
    expected, result = run_legacy(case, keep), run_layer(case, keep)
    for name in expected:
        assert torch.equal(expected[name], result[name]), name


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_same_bits_as_the_research_forward(shape):
    """bench_triton_model.py's triton_mixed: the same kernels on weights copied into (experts, in, out) layout."""
    case = make_case(*shape[:5], pattern=shape[5], seed=3)
    gate_up, down = (case[name].transpose(1, 2).contiguous() for name in ("gate_up", "down"))
    route = legacy_forward.prepare_route(case["ids"].int(), gate_up.shape[0], kernel_sort=True, index_layout="mixed")
    activated = legacy_gemm.grouped_gemm_direct(case["hidden"], gate_up, route.offsets, token_ids=route.tokens, swiglu=True)
    expected = legacy_forward.combine(legacy_gemm.grouped_gemm_direct(activated, down, route.offsets), route.inverse,
                                      case["probs"], token_tiles=True)
    with torch.no_grad():
        assert torch.equal(expected, run_layer(case, "none", wants=())["out"])


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_same_route(shape):
    case = make_case(*shape[:5], pattern=shape[5], seed=3)
    expected = legacy_forward.prepare_route(case["ids"], shape[2], kernel_sort=True, index_layout="mixed")
    route = _kernels.prepare_route(case["ids"], shape[2])
    for name in ("tokens", "offsets", "inverse"):
        assert getattr(route, name).dtype == getattr(expected, name).dtype
        assert torch.equal(getattr(route, name), getattr(expected, name)), name
