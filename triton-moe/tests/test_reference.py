"""Output and all four gradients against the FP64 autograd reference and the rounding-emulating reference."""

import functools

import pytest
import torch

from reference import emulated, make_case, reference_fp64, relative_l2, run_layer, worst_row
from triton_moe import KEEP_MODES

# Limits as (whole-tensor relative L2, worst row over the RMS row norm). Measured on an RTX 4090 the
# layer is within (2e-4, 5e-3) of the emulation for both dtypes and within (5e-3, 3e-2) for bfloat16,
# (6e-4, 3e-3) for float16 of FP64. One wrong row gives a worst-row figure near 1.4, one wrong
# element in a 1,024-wide row about 0.04.
# A probability gradient is one scalar per assignment, a dot product whose terms cancel, so its worst
# "row" among tens of thousands is several times further out (0.02 of the emulation and 0.08 of FP64
# were seen); a gradient paired with the wrong row is still near 1.4.
EMULATED = (1e-3, 1.5e-2)
FP64 = {torch.bfloat16: (2e-2, 8e-2), torch.float16: (2.5e-3, 1e-2)}
PROBABILITY_ROW_FACTOR = 4
NAMES = ("out", "hidden", "gate_up", "down", "probs")

SHAPES = [
    # tokens, top_k, experts, hidden, intermediate, pattern
    (64, 8, 32, 96, 48, "uniform"),          # one program sorts the route
    (513, 8, 32, 200, 130, "uniform"),       # no dimension is a multiple of a tile
    (2048, 8, 32, 256, 128, "uniform"),      # Granite's routing geometry
    (300, 2, 8, 130, 70, "duplicates"),      # JetMoE's top-2 of 8, with repeated experts in a token
    (333, 8, 256, 64, 32, "uniform"),        # Qwen's 256 experts: most groups hold a few rows
    (700, 4, 16, 64, 64, "skewed"),          # 90% of the rows on one expert
]


@functools.lru_cache(maxsize=None)
def references(shape, dtype, seed=0):
    case = make_case(*shape[:5], dtype=dtype, seed=seed, pattern=shape[5])
    args = [case[name] for name in ("hidden", "gate_up", "down", "ids", "probs", "grad")]
    return case, reference_fp64(*args), emulated(*args)


def check(result, expected, limits, label):
    for name in result:
        total, row = relative_l2(result[name], expected[name]), worst_row(result[name], expected[name])
        row_limit = limits[1] * (PROBABILITY_ROW_FACTOR if name == "probs" else 1)
        assert total <= limits[0] and row <= row_limit, f"{label} {name}: relative L2 {total:.2e}, worst row {row:.2e}"
        assert torch.isfinite(result[name]).all(), f"{label} {name} is not finite"


@pytest.mark.parametrize("keep", KEEP_MODES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_forward_and_gradients(shape, dtype, keep):
    case, fp64, emulation = references(shape, dtype)
    result = run_layer(case, keep)
    assert set(result) == set(NAMES)
    check(result, emulation, EMULATED, "emulation")
    check(result, fp64, FP64[dtype], "FP64")


@pytest.mark.parametrize("probability_dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64], ids=str)
def test_probability_and_id_dtypes(probability_dtype, id_dtype):
    case = make_case(200, 4, 16, 96, 48, seed=3)
    case["probs"] = case["probs"].float().to(probability_dtype)
    case["ids"] = case["ids"].to(id_dtype)
    args = [case[name] for name in ("hidden", "gate_up", "down", "ids", "probs", "grad")]
    result = run_layer(case, "output")
    assert result["probs"].dtype == probability_dtype and result["out"].dtype == torch.bfloat16
    check(result, emulated(*args), EMULATED, "emulation")
    check(result, reference_fp64(*args), FP64[torch.bfloat16], "FP64")
