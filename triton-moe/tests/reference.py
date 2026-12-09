"""Slow pure-PyTorch references and input builders for the tests.

reference_fp64   the layer as a plain FP64 function; gradients by autograd.
                 It shares no code and no formula with the kernels' backward.
emulated         the same arithmetic in FP64, rounded to the storage dtype at
                 every point where a kernel stores a tensor, with the backward
                 written out by hand. The kernels differ from it only by FP32
                 accumulation order, so the comparison is much tighter than
                 the one against FP64 and still catches a single wrong row.
"""

import torch


def make_case(tokens, top_k, experts, hidden, intermediate, dtype=torch.bfloat16, seed=0, pattern="uniform",
              device="cuda"):
    """Random layer inputs. pattern: uniform (distinct experts per token when top_k <= experts),

    duplicates (IDs drawn with replacement), one (every assignment to one expert),
    subset (only every third expert is used, the last one never), skewed (most rows to expert 1).
    """
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(tokens, hidden, generator=g)
    gate_up = torch.randn(experts, 2 * intermediate, hidden, generator=g) / hidden**0.5
    down = torch.randn(experts, hidden, intermediate, generator=g) / intermediate**0.5
    if pattern == "uniform" and top_k <= experts:
        ids = torch.rand(tokens, experts, generator=g).topk(top_k, dim=1).indices
    elif pattern in ("uniform", "duplicates"):
        ids = torch.randint(0, experts, (tokens, top_k), generator=g)
    elif pattern == "one":
        ids = torch.full((tokens, top_k), experts // 2)
    elif pattern == "subset":
        allowed = torch.arange(0, max(experts - 1, 1), 3)
        ids = allowed[torch.randint(0, allowed.numel(), (tokens, top_k), generator=g)]
    elif pattern == "skewed":
        ids = torch.randint(0, experts, (tokens, top_k), generator=g)
        ids[torch.rand(tokens, top_k, generator=g) < 0.9] = min(1, experts - 1)
    else:
        raise ValueError(pattern)
    probs = torch.softmax(torch.randn(tokens, top_k, generator=g), dim=1)
    grad = torch.randn(tokens, hidden, generator=g)
    to = lambda t: t.to(device=device, dtype=dtype)  # noqa: E731
    return dict(hidden=to(h), gate_up=to(gate_up), down=to(down), ids=ids.to(device), probs=to(probs), grad=to(grad))


def _route(ids):
    top_k = ids.shape[1]
    flat = ids.reshape(-1)
    order = torch.sort(flat, stable=True).indices
    return order, order // top_k, flat[order]


def _grouped(rows, weight, row_expert):
    """rows[r] @ weight[e(r)], one expert at a time; weight is (experts, in, out)."""
    out = rows.new_zeros(rows.shape[0], weight.shape[2])
    for e in row_expert.unique().tolist():
        sel = row_expert == e
        out[sel] = rows[sel] @ weight[e]
    return out


def _grouped_outer(left, right, row_expert, experts):
    """G[e] = left[rows of e]^T @ right[rows of e]."""
    out = left.new_zeros(experts, left.shape[1], right.shape[1])
    for e in row_expert.unique().tolist():
        sel = row_expert == e
        out[e] = left[sel].T @ right[sel]
    return out


def reference_fp64(hidden, gate_up, down, ids, probs, grad):
    """Output and the four gradients of <output, grad>, FP64 autograd on the given (already rounded) inputs."""
    h, w1, w2, p = (t.detach().double().requires_grad_() for t in (hidden, gate_up, down, probs))
    order, token, row_expert = _route(ids)
    gate, up = _grouped(h[token], w1.transpose(1, 2), row_expert).chunk(2, dim=1)
    expert_out = _grouped(torch.nn.functional.silu(gate) * up, w2.transpose(1, 2), row_expert)
    weighted = expert_out * p.reshape(-1)[order].unsqueeze(1)
    out = torch.zeros_like(h).index_add(0, token, weighted)
    (out * grad.double()).sum().backward()
    return dict(out=out.detach(), hidden=h.grad, gate_up=w1.grad, down=w2.grad, probs=p.grad)


@torch.no_grad()
def emulated(hidden, gate_up, down, ids, probs, grad):
    """As reference_fp64, rounding to the storage dtype wherever the kernels store."""
    dtype = hidden.dtype
    rnd = lambda t: t.to(dtype).double()  # noqa: E731
    h, w1, w2, p, g = (t.double() for t in (hidden, gate_up, down, probs, grad))
    experts = w1.shape[0]
    order, token, row_expert = _route(ids)
    x = h[token]
    projected = rnd(_grouped(x, w1.transpose(1, 2), row_expert))
    gate, up = projected.chunk(2, dim=1)
    sigmoid = torch.sigmoid(gate)
    silu = rnd(gate * sigmoid)
    activated = rnd(silu * up)
    expert_out = rnd(_grouped(activated, w2.transpose(1, 2), row_expert))
    p_rows = p.reshape(-1)[order].unsqueeze(1)
    out = rnd(torch.zeros_like(h).index_add(0, token, expert_out * p_rows))

    grad_expert = rnd(g[token] * p_rows)
    grad_probs = torch.empty_like(p).reshape(-1)
    grad_probs[order] = (g[token] * expert_out).sum(dim=1)
    grad_probs = grad_probs.reshape(p.shape).to(probs.dtype).double()
    grad_down = rnd(_grouped_outer(grad_expert, activated, row_expert, experts))
    grad_activated = rnd(_grouped(grad_expert, w2, row_expert))
    grad_projected = torch.cat([rnd(grad_activated * up * sigmoid * (1 + gate * (1 - sigmoid))), rnd(grad_activated * silu)], dim=1)
    grad_gate_up = rnd(_grouped_outer(grad_projected, x, row_expert, experts))
    grad_hidden = rnd(torch.zeros_like(h).index_add(0, token, rnd(_grouped(grad_projected, w1, row_expert))))
    return dict(out=out, hidden=grad_hidden, gate_up=grad_gate_up, down=grad_down, probs=grad_probs)


def run_layer(case, keep, wants=("hidden", "gate_up", "down", "probs")):
    """The Triton layer on a case: output and the requested gradients of <output, grad>."""
    from triton_moe import experts_forward

    leaves = {name: case[name].detach().clone().requires_grad_(name in wants) for name in ("hidden", "gate_up", "down", "probs")}
    out = experts_forward(leaves["hidden"], leaves["gate_up"], leaves["down"], case["ids"], leaves["probs"], keep=keep)
    result = dict(out=out.detach())
    if wants:
        out.backward(case["grad"])
        result.update({name: leaves[name].grad for name in wants})
    return result


def relative_l2(value, expected):
    return float((value.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30))


def worst_row(value, expected):
    """Largest per-row L2 error over the RMS row norm; rows are the leading dimension."""
    value, expected = value.double().flatten(1), expected.double().flatten(1)
    scale = expected.norm(dim=1).square().mean().sqrt().clamp_min(1e-30)
    return float(((value - expected).norm(dim=1) / scale).max())
