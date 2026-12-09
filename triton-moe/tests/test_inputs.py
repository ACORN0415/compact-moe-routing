"""What the layer refuses, and what it accepts in any memory layout."""

import warnings

import pytest
import torch

import triton_moe.experts as experts_module
from reference import make_case, run_layer
from triton_moe import MAX_EXPERTS, MAX_TOP_K, UnsupportedInputError, experts_forward, unsupported_reason

ORDER = ("hidden", "gate_up", "down", "ids", "probs")


def arguments(**changes):
    case = {**make_case(8, 2, 4, 16, 8), **changes}
    return [case[name] for name in ORDER]


def test_supported_inputs_have_no_reason():
    assert unsupported_reason(*arguments()) is None


@pytest.mark.parametrize("changes,fragment", [
    (lambda: dict(hidden=torch.zeros(8, 16, dtype=torch.bfloat16)), "CUDA only"),
    (lambda: dict(ids=torch.zeros(8, 2, dtype=torch.int64)), "same CUDA device"),
    (lambda: dict(hidden=torch.zeros(8, 16, device="cuda")), "bfloat16 or float16"),
    (lambda: dict(hidden=torch.zeros(8, 16, device="cuda", dtype=torch.float64)), "bfloat16 or float16"),
    (lambda: dict(gate_up=torch.zeros(4, 16, 16, device="cuda")), "weights must have hidden's dtype"),
    (lambda: dict(down=torch.zeros(4, 16, 8, device="cuda", dtype=torch.float16)), "weights must have hidden's dtype"),
    (lambda: dict(hidden=torch.zeros(8, 2, 16, device="cuda", dtype=torch.bfloat16)), "expected hidden"),
    (lambda: dict(gate_up=torch.zeros(4, 15, 16, device="cuda", dtype=torch.bfloat16)), "inconsistent shapes"),
    (lambda: dict(gate_up=torch.zeros(4, 16, 12, device="cuda", dtype=torch.bfloat16)), "inconsistent shapes"),
    (lambda: dict(down=torch.zeros(4, 8, 16, device="cuda", dtype=torch.bfloat16)), "inconsistent shapes"),
    (lambda: dict(down=torch.zeros(5, 16, 8, device="cuda", dtype=torch.bfloat16)), "inconsistent shapes"),
    (lambda: dict(ids=torch.zeros(7, 2, device="cuda", dtype=torch.int64)), "expert_ids must be"),
    (lambda: dict(ids=torch.zeros(16, device="cuda", dtype=torch.int64)), "expert_ids must be"),
    (lambda: dict(ids=torch.zeros(8, 2, device="cuda", dtype=torch.uint8)), "int32 or int64"),
    (lambda: dict(ids=torch.zeros(8, 2, device="cuda")), "int32 or int64"),
    (lambda: dict(ids=torch.zeros(8, 0, device="cuda", dtype=torch.int64), probs=torch.zeros(8, 0, device="cuda")), "top_k"),
    (lambda: dict(ids=torch.zeros(8, MAX_TOP_K + 1, device="cuda", dtype=torch.int64),
          probs=torch.zeros(8, MAX_TOP_K + 1, device="cuda")), "top_k"),
    (lambda: dict(probs=torch.zeros(8, 3, device="cuda")), "probabilities"),
    (lambda: dict(probs=torch.zeros(8, 2, device="cuda", dtype=torch.float64)), "probabilities must be"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_unsupported_inputs_raise(changes, fragment):
    args = arguments(**changes())  # built here: collection must work without a GPU
    reason = unsupported_reason(*args)
    assert reason is not None and fragment in reason, reason
    with pytest.raises(UnsupportedInputError, match=fragment):
        experts_forward(*args)


def test_too_many_experts():
    args = arguments(gate_up=torch.zeros(MAX_EXPERTS + 1, 16, 16, device="cuda", dtype=torch.bfloat16),
                     down=torch.zeros(MAX_EXPERTS + 1, 16, 8, device="cuda", dtype=torch.bfloat16))
    assert "experts are supported" in unsupported_reason(*args)


def test_sizes_beyond_the_32_bit_index_are_refused():
    """rows * max(hidden, intermediate) must stay below 2**31; expanded tensors make the shapes without the memory."""
    tokens, top_k, intermediate = 2**20, 32, 64
    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(1, device="cuda", dtype=dtype).expand(*shape)
    args = [zeros(tokens, 1), zeros(1, 2 * intermediate, 1), zeros(1, 1, intermediate), zeros(tokens, top_k, dtype=torch.int64), zeros(tokens, top_k)]
    assert "32-bit" in unsupported_reason(*args)
    args[1], args[2] = zeros(1, intermediate, 1), zeros(1, 1, intermediate // 2)  # one element below the limit
    assert tokens * top_k * (intermediate // 2) == 2**30 and unsupported_reason(*args) is None


def test_validate_finds_bad_expert_ids():
    case = make_case(8, 2, 4, 16, 8)
    args = [case[name] for name in ORDER]
    experts_forward(*args, validate=True)
    for bad in (4, -1):
        ids = case["ids"].clone()
        ids[3, 1] = bad
        with pytest.raises(ValueError, match="expert IDs must be in"):
            experts_forward(case["hidden"], case["gate_up"], case["down"], ids, case["probs"], validate=True)


def strided(tensor):
    """The same values behind a step-2 view of a larger buffer, for each dimension."""
    buffer = torch.zeros([2 * n for n in tensor.shape], device=tensor.device, dtype=tensor.dtype)
    view = buffer[tuple(slice(None, None, 2) for _ in tensor.shape)]
    view.copy_(tensor)
    assert not view.is_contiguous() or tensor.numel() <= 1
    return view


@pytest.mark.parametrize("which", ["hidden", "gate_up", "down", "ids", "probs", "grad", "all"])
@pytest.mark.parametrize("keep", ["output", "projected"])
def test_any_memory_layout(which, keep):
    """Views with non-unit strides give the bits of their contiguous copies, forward and backward."""
    case = make_case(300, 4, 8, 96, 48, seed=4)
    names = list(case) if which == "all" else [which]
    expected = run_layer(case, keep)
    result = run_layer({**case, **{name: strided(case[name]) for name in names}}, keep)
    for name in expected:
        assert torch.equal(expected[name], result[name]), name


def test_transposed_weight_storage():
    """Weights kept as (experts, in, out) and passed through a transposed view."""
    case = make_case(300, 4, 8, 96, 48, seed=4)
    expected = run_layer(case, "none")
    stored = {name: case[name].transpose(1, 2).contiguous() for name in ("gate_up", "down")}
    result = run_layer({**case, **{name: value.transpose(1, 2) for name, value in stored.items()}}, "none")
    for name in expected:
        assert torch.equal(expected[name], result[name]), name


def test_inputs_are_not_modified():
    case = make_case(300, 4, 8, 96, 48, seed=4)
    before = {name: value.clone() for name, value in case.items()}
    run_layer(case, "none")
    for name in case:
        assert torch.equal(case[name], before[name]), name


def test_sm90_warns_once(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    monkeypatch.setattr(experts_module, "_noted_devices", set())
    args = arguments()
    with pytest.warns(UserWarning, match="SonicMoE and DeepGEMM"):
        experts_forward(*args)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        experts_forward(*args)


def test_below_sm90_is_silent(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 6))
    monkeypatch.setattr(experts_module, "_noted_devices", set())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        experts_forward(*arguments())
