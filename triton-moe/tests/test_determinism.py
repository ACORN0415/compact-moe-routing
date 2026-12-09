"""Repeated runs give the same bits.

Section 41 of the research record found a kernel that was right in program
order and wrong across the warps of one program, visible only as a few
failures in hundreds of repetitions. The kernels here do not read what
another program or warp writes; this test is the empirical side of that.
"""

import pytest
import torch

from reference import make_case, run_layer
from triton_moe import KEEP_MODES

REPEATS = 300
SHAPES = [
    (60, 8, 32, 96, 48, "uniform"),         # route sorted by one program
    (2048, 8, 32, 128, 64, "uniform"),      # Granite's routing geometry
    (2048, 2, 8, 96, 48, "duplicates"),     # the top-2 geometry of the section 41 race
    (4096, 2, 8, 64, 32, "uniform"),
    (500, 8, 256, 64, 32, "skewed"),
]


@pytest.mark.slow
@pytest.mark.parametrize("keep", KEEP_MODES)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_repeated_runs_are_bitwise_identical(shape, keep):
    case = make_case(*shape[:5], pattern=shape[5], seed=11)
    first = run_layer(case, keep)
    for repeat in range(REPEATS):
        again = run_layer(case, keep)
        for name in first:
            assert torch.equal(first[name], again[name]), f"{name} changed at repetition {repeat}"


@pytest.mark.slow
def test_fresh_inputs_every_repetition():
    """Different data each time, against a second run of the same data: catches state leaking between calls."""
    for seed in range(100):
        case = make_case(257 + seed, 1 + seed % 8, 8 + seed % 9, 48, 24, pattern=("uniform", "duplicates", "skewed")[seed % 3], seed=seed)
        keep = KEEP_MODES[seed % 4]
        first, again = run_layer(case, keep), run_layer(case, keep)
        for name in first:
            assert torch.equal(first[name], again[name]), (seed, name)
