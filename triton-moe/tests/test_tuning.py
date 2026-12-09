"""Kernel options are chosen per device; every option set must compute the same layer."""

import pytest
import torch

from reference import make_case, run_layer
from triton_moe import KEEP_MODES, _kernels

OPTION_SETS = {"base": {}, **{f"sm{major}{minor}": sites for (major, minor), sites in _kernels.DEVICE_TUNING.items()}}
SHAPES = [
    (64, 8, 32, 96, 48, "uniform"),
    (300, 8, 32, 200, 130, "skewed"),       # 2,400 rows: the single-program sort where a device raises its limit
    (513, 2, 8, 200, 130, "duplicates"),
    (700, 8, 256, 256, 64, "uniform"),
]


@pytest.fixture
def options():
    index = torch.cuda.current_device()
    saved = _kernels._tuning_cache.get(index)

    def use(sites):
        _kernels._tuning_cache[index] = {**_kernels.BASE_TUNING, **sites}

    yield use
    _kernels._tuning_cache.pop(index, None)
    if saved is not None:
        _kernels._tuning_cache[index] = saved


def test_device_entries_name_known_sites_and_keep_every_option():
    for sites in _kernels.DEVICE_TUNING.values():
        for site, values in sites.items():
            assert set(values) == set(_kernels.BASE_TUNING[site]), site


def test_this_device_gets_its_entry():
    device = torch.device("cuda", torch.cuda.current_device())
    _kernels._tuning_cache.pop(device.index, None)
    expected = {**_kernels.BASE_TUNING, **_kernels.DEVICE_TUNING.get(tuple(torch.cuda.get_device_capability(device)), {})}
    assert _kernels.tuning(device) == expected


@pytest.mark.parametrize("keep", KEEP_MODES)
@pytest.mark.parametrize("name", [n for n in OPTION_SETS if n != "base"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_same_bits_as_the_base_options(shape, name, keep, options):
    """Today's device entries change tiles without changing a rounding or an accumulation order."""
    case = make_case(*shape[:5], pattern=shape[5], seed=5)
    options({})
    expected = run_layer(case, keep)
    options(OPTION_SETS[name])
    result = run_layer(case, keep)
    for key in expected:
        assert torch.equal(expected[key], result[key]), key


@pytest.mark.parametrize("name", list(OPTION_SETS))
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_same_route(shape, name, options):
    case = make_case(*shape[:5], pattern=shape[5], seed=5)
    expected = _kernels.prepare_route(case["ids"], shape[2], tile=dict(kernel_sort_rows=0))  # torch.sort path
    options(OPTION_SETS[name])
    route = _kernels.prepare_route(case["ids"], shape[2])
    for field in ("tokens", "offsets", "inverse"):
        assert torch.equal(getattr(route, field), getattr(expected, field)), field
