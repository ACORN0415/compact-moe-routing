"""The transformers adapter: registration, agreement with grouped_mm, and the fallback.

The Granite tests run only when TRITON_MOE_GRANITE_MODEL names a local
checkpoint directory of ibm-granite's GraniteMoe model (the repository's
granite_prepare.py downloads one); TRITON_MOE_TOKENS may name a 1-D tensor of
token IDs to use instead of the built-in text.
"""

import os
import warnings

import pytest
import torch

from reference import make_case, relative_l2
from test_reference import EMULATED, check
from reference import emulated

transformers = pytest.importorskip("transformers")
from transformers.integrations import moe as hf_moe  # noqa: E402

import triton_moe.hf as triton_hf  # noqa: E402


class Experts:
    """The attributes transformers' experts functions read, around weights in (experts, out, in) layout."""

    has_gate, has_bias, is_transposed, has_post_expert_norm, is_concatenated, _is_expert_parallel = True, False, False, False, True, False
    _apply_gate = hf_moe._default_apply_gate
    act_fn = torch.nn.SiLU()

    def __init__(self, gate_up, down):
        self.gate_up_proj, self.down_proj, self.num_experts = gate_up, down, gate_up.shape[0]


def step(function, module, case):
    module.gate_up_proj.grad = module.down_proj.grad = None
    hidden, probs = case["hidden"].clone().requires_grad_(), case["probs"].clone().requires_grad_()
    out = function(module, hidden, case["ids"], probs)
    out.backward(case["grad"])
    return dict(out=out.detach(), hidden=hidden.grad, gate_up=module.gate_up_proj.grad, down=module.down_proj.grad, probs=probs.grad)


def test_register_adds_a_named_implementation():
    name = triton_hf.register("triton_moe_test", keep="none")
    assert name == "triton_moe_test" and name in hf_moe.ALL_EXPERTS_FUNCTIONS
    assert hf_moe.ALL_EXPERTS_FUNCTIONS.get_interface(name, None).__name__ == "triton_experts_forward"
    with pytest.raises(ValueError, match="keep must be one of"):
        triton_hf.register("triton_moe_test", keep="everything")


@pytest.mark.parametrize("shape", [(512, 8, 32, 256, 128), (300, 2, 8, 96, 48)], ids=lambda s: "x".join(map(str, s)))
def test_agrees_with_grouped_mm_on_a_module(shape):
    case = make_case(*shape, seed=9)
    module = Experts(case["gate_up"].requires_grad_(), case["down"].requires_grad_())
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no fallback
        result = step(triton_hf.make_experts_forward("output"), module, case)
    stock = step(hf_moe.grouped_mm_experts_forward, module, case)
    for name in result:  # two bfloat16 paths: each is about 0.5% from FP64
        assert relative_l2(result[name], stock[name]) < 1.5e-2, name
    check(result, emulated(*[case[name] for name in ("hidden", "gate_up", "down", "ids", "probs", "grad")]), EMULATED, "emulation")


@pytest.mark.parametrize("change,fragment", [
    (dict(has_bias=True), "bias"),
    (dict(is_transposed=True), r"\(experts, in, out\)"),
    (dict(has_post_expert_norm=True), "post-expert norm"),
    (dict(is_concatenated=False), "interleaved"),
    (dict(_is_expert_parallel=True), "expert-parallel"),
    (dict(act_fn=torch.nn.GELU()), "other than SiLU"),
    (dict(_apply_gate=lambda self, x: x[:, : x.shape[1] // 2]), "custom gate"),
    (dict(has_gate=False), "gate/up"),
])
def test_module_structures_outside_the_layer(change, fragment):
    case = make_case(8, 2, 4, 16, 8)
    kind = type("Changed", (Experts,), change)
    assert triton_hf.module_unsupported_reason(Experts(case["gate_up"], case["down"])) is None
    reason = triton_hf.module_unsupported_reason(kind(case["gate_up"], case["down"]))
    assert reason is not None and __import__("re").search(fragment, reason), reason


@pytest.mark.parametrize("dtype,device", [(torch.float32, "cuda"), (torch.float32, "cpu")])
def test_unsupported_tensors_fall_back_to_grouped_mm(monkeypatch, dtype, device):
    """float32 or CPU: the registered function warns once and returns transformers' own result."""
    monkeypatch.setattr(triton_hf, "_warned", set())
    case = {name: (value.to(device=device, dtype=dtype) if value.is_floating_point() else value.to(device))
            for name, value in make_case(64, 4, 8, 32, 16).items()}
    module = Experts(case["gate_up"], case["down"])
    forward = triton_hf.make_experts_forward()
    expected = hf_moe.grouped_mm_experts_forward(module, case["hidden"], case["ids"], case["probs"])
    with pytest.warns(UserWarning, match="using transformers' grouped_mm"):
        out = forward(module, case["hidden"], case["ids"], case["probs"])
    assert out.dtype == dtype and torch.allclose(out, expected, rtol=1e-4, atol=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the same reason is reported once
        forward(module, case["hidden"], case["ids"], case["probs"])


MODEL = os.environ.get("TRITON_MOE_GRANITE_MODEL")
TEXT = ("The tower was built in the twelfth century and rebuilt after the fire of 1666 . Its bells were cast in "
        "the nearby foundry , and the largest of them weighs more than three tonnes . During the war the roof was "
        "damaged by a bomb , but the walls survived , and the building was restored in the following decade . ")


@pytest.fixture(scope="module")
def granite():
    if not MODEL:
        pytest.skip("set TRITON_MOE_GRANITE_MODEL to a local Granite MoE checkpoint to run the model tests")
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    if os.environ.get("TRITON_MOE_TOKENS"):
        stream = torch.load(os.environ["TRITON_MOE_TOKENS"])
    else:
        stream = transformers.AutoTokenizer.from_pretrained(MODEL)(TEXT * 40, return_tensors="pt").input_ids[0]
    for keep in ("projected", "both", "output", "none"):
        triton_hf.register(f"triton_{keep}", keep=keep)
    yield model, stream.cuda()
    del model
    torch.cuda.empty_cache()


@pytest.mark.parametrize("batch,length", [(1, 128), (1, 512), (4, 512)])
def test_granite_forward_matches_grouped_mm(granite, batch, length):
    """The level bench_triton_model.py recorded: same next token, logits within 0.22-0.75 of grouped_mm's

    where grouped_mm is itself 0.23-1.44 from eager (largest logit 18-26).
    """
    model, stream = granite
    model.eval()
    ids = stream[: batch * length].view(batch, length)
    logits = {}
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("error", message="triton_moe")  # the Triton layer must run, not the fallback
        for name in ("eager", "grouped_mm", "triton_output"):
            model.set_experts_implementation(name)
            logits[name] = model(ids, use_cache=False).logits.float()
    triton, stock, eager = logits["triton_output"], logits["grouped_mm"], logits["eager"]
    distance = {"triton": relative_l2(triton, eager), "grouped_mm": relative_l2(stock, eager)}
    same_token = {"triton": float((triton.argmax(-1) == eager.argmax(-1)).float().mean()),
                  "grouped_mm": float((stock.argmax(-1) == eager.argmax(-1)).float().mean())}
    last = float((triton - stock)[:, -1].abs().max())
    print(f"\n{batch}x{length}: last-position |triton - grouped_mm| {last:.3f} (|grouped_mm - eager| "
          f"{float((stock - eager)[:, -1].abs().max()):.3f}); all positions, relative L2 to eager: triton {distance['triton']:.4f}, "
          f"grouped_mm {distance['grouped_mm']:.4f}; same next token as eager: triton {same_token['triton']:.4f}, "
          f"grouped_mm {same_token['grouped_mm']:.4f}")
    assert torch.equal(triton[:, -1].argmax(-1), eager[:, -1].argmax(-1))
    assert last < 2.0
    # Over all positions the layer must be as close to eager as grouped_mm is, up to the noise between
    # bfloat16 paths: a few near-tied positions in a hundred pick the other token in either of them.
    assert distance["triton"] < 1.5 * distance["grouped_mm"] + 0.005
    assert same_token["triton"] > same_token["grouped_mm"] - 0.04 and same_token["triton"] > 0.9


@pytest.mark.parametrize("keep", ["projected", "both", "output", "none"])
def test_granite_training_step_matches_grouped_mm(granite, keep):
    """The level bench_triton_train.py recorded: loss equal to the second decimal, probe gradients

    5-15% from grouped_mm's in relative L2 (the distance between any two bfloat16 paths, section 57).
    """
    model, stream = granite
    model.train()
    ids = stream[:512].view(1, 512)
    layers = model.model.layers
    probes = [layers[index].block_sparse_moe.experts for index in (0, len(layers) // 2, len(layers) - 1)]
    facts = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="triton_moe")  # the Triton layer must run, not the fallback
        for name in ("grouped_mm", f"triton_{keep}"):
            model.set_experts_implementation(name)
            model.zero_grad(set_to_none=True)
            loss = model(ids, labels=ids, use_cache=False).loss
            loss.backward()
            facts[name] = (loss.item(), [p.down_proj.grad.double().cpu() for p in probes] + [p.gate_up_proj.grad.double().cpu() for p in probes])
    model.zero_grad(set_to_none=True)
    (stock_loss, stock_grads), (loss, grads) = facts["grouped_mm"], facts[f"triton_{keep}"]
    distances = [float((a - b).norm() / b.norm()) for a, b in zip(grads, stock_grads)]
    print(f"\n{keep}: loss {loss:.4f} against grouped_mm {stock_loss:.4f}; gradient relative L2 {min(distances):.3f}-{max(distances):.3f}")
    assert abs(loss - stock_loss) < 0.02
    assert max(distances) < 0.25
