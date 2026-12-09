"""The keep modes compute the same function; what differs is what stays allocated."""

import pytest
import torch

from reference import make_case, run_layer
from triton_moe import DEFAULT_KEEP, KEEP_MODES, experts_forward

LEAVES = ("hidden", "gate_up", "down", "probs")


def test_default_mode():
    assert DEFAULT_KEEP == "output"
    case = make_case(100, 4, 8, 64, 32)
    default = experts_forward(case["hidden"].requires_grad_(), case["gate_up"], case["down"], case["ids"], case["probs"])
    explicit = experts_forward(case["hidden"], case["gate_up"], case["down"], case["ids"], case["probs"], keep="output")
    assert torch.equal(default, explicit)
    with pytest.raises(ValueError, match="keep must be one of"):
        experts_forward(case["hidden"], case["gate_up"], case["down"], case["ids"], case["probs"], keep="all")


@pytest.mark.parametrize("shape", [(64, 8, 32, 96, 48), (700, 8, 32, 256, 128), (2048, 8, 32, 128, 64), (500, 2, 8, 96, 48)],
                         ids=lambda s: "x".join(map(str, s)))
def test_modes_agree(shape):
    """ "output" and "none" recompute with the kernels that "both" ran in the forward, so the three agree to the bit

    in the output, and "output" and "none" in every gradient. "projected" (in the forward) and "both" (in the
    backward) take the SwiGLU output from a different kernel than the other modes, which writes the same
    formula as gate * (1 / (1 + exp(-gate))) instead of gate / (1 + exp(-gate)). On the GPUs measured that gave
    the same bits everywhere; the test allows it one differently rounded element in ten thousand.
    """
    case = make_case(*shape, seed=7)
    results = {keep: run_layer(case, keep) for keep in KEEP_MODES}
    output = results["output"]
    assert torch.equal(results["both"]["out"], output["out"]) and torch.equal(results["none"]["out"], output["out"])
    for name in LEAVES:
        assert torch.equal(results["none"][name], output[name]), name
    for keep in ("projected", "both"):
        for name in ("out", *LEAVES):
            differing = (results[keep][name] != output[name]).float().mean().item()
            assert differing <= 1e-4, f"{keep} {name}: {differing:.2e} of the elements differ from keep='output'"


@pytest.mark.parametrize("keep", KEEP_MODES)
def test_without_gradients(keep):
    case = make_case(300, 8, 32, 96, 48, seed=1)
    args = [case[name] for name in ("hidden", "gate_up", "down", "ids", "probs")]
    reference = run_layer(case, "none")["out"]
    with torch.no_grad():
        assert torch.equal(experts_forward(*args, keep=keep), reference)
    with torch.inference_mode():
        assert torch.equal(experts_forward(*args, keep=keep), reference)
    out = experts_forward(*args, keep=keep)  # grad mode on, nothing requires a gradient
    assert not out.requires_grad and torch.equal(out, reference)


@pytest.mark.parametrize("keep", KEEP_MODES)
@pytest.mark.parametrize("wants", [("hidden",), ("gate_up",), ("down",), ("probs",), ("gate_up", "down"), ("hidden", "probs")],
                         ids="+".join)
def test_gradient_subsets(keep, wants):
    """A gradient is the same whether or not the other inputs ask for theirs."""
    case = make_case(300, 4, 16, 96, 48, seed=2)
    full, part = run_layer(case, keep), run_layer(case, keep, wants)
    assert set(part) == {"out", *wants}
    assert torch.equal(full["out"], part["out"])
    for name in wants:
        assert torch.equal(full[name], part[name]), name


def test_second_order_gradients_are_refused():
    case = make_case(20, 2, 4, 32, 16)
    hidden = case["hidden"].requires_grad_()
    out = experts_forward(hidden, case["gate_up"], case["down"], case["ids"], case["probs"])
    (grad,) = torch.autograd.grad(out.float().square().sum(), hidden, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad.float().sum().backward()


def test_gradients_accumulate_over_two_uses():
    """The same weights used by two calls receive the sum of both gradients."""
    first, second = make_case(100, 4, 8, 64, 32, seed=1), make_case(60, 4, 8, 64, 32, seed=2)
    separate = [run_layer({**case, "gate_up": first["gate_up"], "down": first["down"]}, "output") for case in (first, second)]
    gate_up, down = first["gate_up"].clone().requires_grad_(), first["down"].clone().requires_grad_()
    for case in (first, second):
        experts_forward(case["hidden"], gate_up, down, case["ids"], case["probs"]).backward(case["grad"])
    assert torch.equal(gate_up.grad, separate[0]["gate_up"] + separate[1]["gate_up"])
    assert torch.equal(down.grad, separate[0]["down"] + separate[1]["down"])


def test_retained_memory_follows_the_mode():
    """Bytes the graph holds after the forward: rows * (2 * intermediate + hidden), (intermediate + hidden), hidden, 0."""
    tokens, top_k, hidden_size, intermediate = 2048, 8, 256, 128
    case = make_case(tokens, top_k, 32, hidden_size, intermediate)
    leaves = [case[name].requires_grad_() for name in LEAVES[:3]] + [case["ids"], case["probs"].requires_grad_()]
    rows, item = tokens * top_k, 2
    expected = {"projected": rows * (2 * intermediate + hidden_size) * item, "both": rows * (intermediate + hidden_size) * item,
                "output": rows * hidden_size * item, "none": 0}
    for keep in KEEP_MODES:
        experts_forward(*leaves, keep=keep).sum().backward()  # warm up: compile, fill the allocator
    for keep in KEEP_MODES:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        out = experts_forward(*leaves, keep=keep)
        torch.cuda.synchronize()
        retained = torch.cuda.memory_allocated() - before - out.numel() * item
        route = rows * 2 + rows * 2 + 32 * 4  # token map, inverse map and offsets at this size
        assert expected[keep] <= retained <= expected[keep] + route + 4096, (keep, retained, expected[keep])
        del out
