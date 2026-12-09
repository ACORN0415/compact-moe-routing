"""Stage 3: narrow the 16-sequence decode difference down to layers.

(a) Same-input comparison. The experts inputs (hidden rows, top-k ids, top-k weights) of all 24 layers
    are captured from the eager decode of the benchmark batch. Each implementation then runs on exactly
    those inputs and is compared with an FP64 evaluation of the same layer (bf16 weights and inputs
    promoted to double, per-slot sum). The checkpoint ops are also checked piece by piece:
    offsets against bincount, both maps against a stable sort, the combine bitwise against the
    slot-order FP32 reference (GPU op, CPU op, torch.nn._moe_routing._reference_combine).
(b) Trajectory. Hidden states after every layer of each implementation's own decode run against the
    FP32 decode on the same cache, and how many (layer, token) top-k sets differ from eager's.

Run from the repository root with PYTHONPATH set to it.
"""
import copy
import csv
import sys

import torch
from torch.nn import _moe_routing as moe
from transformers.integrations import moe as hf_moe

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import BF16_NAMES, OUT, cast_cache, decode, load, use  # noqa: E402

torch.set_grad_enabled(False)
model, stream = load()
LENGTH = 512
ids = stream[: 16 * (LENGTH + 1)].view(16, LENGTH + 1)
use(model, "eager")
cache = model(ids[:, :LENGTH], use_cache=True).past_key_values
experts = [layer.block_sparse_moe.experts for layer in model.model.layers]


def capture(run):
    seen = []
    hooks = [m.register_forward_hook(lambda mod, args, out: seen.append(tuple(a.clone() for a in args) + (out.clone(),)))
             for m in experts]
    result = run()
    for h in hooks:
        h.remove()
    return seen, result


def fp64_layer(module, h, idx, w):
    """sum_i w[t, i] * down_e(silu(gate_e(h_t)) * up_e(h_t)) in double, slot by slot."""
    out = torch.zeros(h.shape, dtype=torch.float64, device=h.device)
    hd, wd = h.double(), w.double()
    for e in idx.unique().tolist():
        token, slot = torch.where(idx == e)
        gate, up = torch.nn.functional.linear(hd[token], module.gate_up_proj[e].double()).chunk(2, dim=-1)
        y = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, module.down_proj[e].double())
        out.index_add_(0, token, y * wd[token, slot, None])
    return out


def call(module, name, h, idx, w):
    if name == "eager":
        module._experts_implementation = "eager"
        module.config._experts_implementation = "eager" if hasattr(module, "config") else None
        use(model, "eager")
        return module(h, idx, w)
    return hf_moe.ALL_EXPERTS_FUNCTIONS[name](module, h, idx, w)


# ------------------------------------------------------------------ (a) same inputs, layer by layer
eager_inputs, eager_out = capture(lambda: decode(model, "eager", ids, cache))
torch.save([dict(h=h.cpu(), idx=i.cpu(), w=w.cpu(), out=o.cpu()) for h, i, w, o in eager_inputs], OUT / "m2_eager_layer_inputs.pt")
rows, pieces = [], []
print("== (a) every implementation on eager's layer inputs, against FP64 ==")
print("layer  experts_hit largest_group | rel L2 to FP64: " + " ".join(f"{n:>16s}" for n in BF16_NAMES) + " | worst-token rel L2 (moe_checkpoint, grouped_mm, eager) | ckpt==sort_map==ckpt_maps")
for layer, (module, (h, idx, w, hooked)) in enumerate(zip(experts, eager_inputs)):
    ref = fp64_layer(module, h, idx, w)
    outs = {name: call(module, name, h, idx, w) for name in BF16_NAMES}
    assert torch.equal(outs["eager"], hooked)
    floor = ref.to(torch.bfloat16)
    stats = {}
    for name, o in list(outs.items()) + [("fp64_rounded_to_bf16", floor)]:
        err = o.double() - ref
        token_rel = err.norm(dim=1) / ref.norm(dim=1)
        stats[name] = dict(rel=float(err.norm() / ref.norm()), max_abs=float(err.abs().max()),
                           worst_token=int(token_rel.argmax()), worst_token_rel=float(token_rel.max()),
                           bits_differ_from_floor=int((o.view(torch.int16) != floor.view(torch.int16)).sum()),
                           ulp_max=int((o.view(torch.int16).int() - floor.view(torch.int16).int()).abs().max()))
        rows.append(dict(layer=layer, implementation=name, rel_l2_to_fp64=stats[name]["rel"],
                         max_abs_to_fp64=stats[name]["max_abs"], ref_max_abs=float(ref.abs().max()),
                         worst_token=stats[name]["worst_token"], worst_token_rel_l2=stats[name]["worst_token_rel"],
                         elements_not_equal_to_rounded_fp64=stats[name]["bits_differ_from_floor"],
                         max_bf16_steps_from_rounded_fp64=stats[name]["ulp_max"]))
    counts = torch.bincount(idx.reshape(-1), minlength=32)
    same = torch.equal(outs["moe_checkpoint"], outs["sort_map_combine"]) and torch.equal(outs["moe_checkpoint"], outs["checkpoint_maps"])
    print(f"{layer:5d}  {int((counts > 0).sum()):11d} {int(counts.max()):13d} | " + " ".join(f"{stats[n]['rel']:16.6f}" for n in BF16_NAMES)
          + f" | {stats['moe_checkpoint']['worst_token_rel']:.5f} {stats['grouped_mm']['worst_token_rel']:.5f} {stats['eager']['worst_token_rel']:.5f}"
          + f" | {same} | floor {stats['fp64_rounded_to_bf16']['rel']:.6f}")

    # piecewise checks of the checkpoint ops on this layer's real route
    route = moe.checkpoint_route(idx, module.num_experts)
    gather = moe.checkpoint_permute(idx, route, expert_order=True)
    inverse = moe.checkpoint_permute(idx, route, expert_order=False)
    order = torch.sort(idx.reshape(-1), stable=True).indices
    inv_ref = torch.empty_like(order)
    inv_ref[order] = torch.arange(order.numel(), device=order.device)
    y = hf_moe._grouped_linear(h.index_select(0, gather), module.gate_up_proj, route.offsets, is_transposed=module.is_transposed)
    y = hf_moe._grouped_linear(module._apply_gate(y), module.down_proj, route.offsets, is_transposed=module.is_transposed)
    combined = moe.checkpoint_combine(y, idx, w, route)
    # y * p is exact in FP32 (8-bit x 8-bit significands), so fused and unfused accumulation agree: one reference.
    acc = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
    rows_of = inv_ref.view_as(idx)
    for i in range(idx.shape[1]):
        acc = acc + y[rows_of[:, i]].float() * w[:, i, None].float()
    # grouped linear rows against per-row FP64
    hd = h.double()
    flat = idx.reshape(-1)[order]
    tok = order // idx.shape[1]
    yref = torch.empty(y.shape, dtype=torch.float64, device=y.device)
    for e in flat.unique().tolist():
        sel = (flat == e).nonzero().squeeze(1)
        g, u = torch.nn.functional.linear(hd[tok[sel]], module.gate_up_proj[e].double()).chunk(2, dim=-1)
        yref[sel] = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, module.down_proj[e].double())
    piece = dict(
        layer=layer,
        offsets=torch.equal(route.offsets.long(), counts.cumsum(0)),
        checkpoints_shape=tuple(route.checkpoints.shape),
        gather=torch.equal(gather.long(), tok),
        inverse=torch.equal(inverse.long(), inv_ref),
        combine_bits_gpu_vs_slot_order_fp32=torch.equal(combined.view(torch.int16), acc.to(torch.bfloat16).view(torch.int16)),
        combine_bits_gpu_vs_module_reference=torch.equal(combined.view(torch.int16), moe._reference_combine(y, idx, w).view(torch.int16)),
        combine_bits_gpu_vs_cpu_op=torch.equal(
            combined.cpu().view(torch.int16),
            moe.checkpoint_combine(y.cpu(), idx.cpu(), w.cpu(), moe.checkpoint_route(idx.cpu(), module.num_experts)).view(torch.int16)),
        map_combine_bits=torch.equal(torch._moe_map_combine(y, inverse.view_as(idx), w).view(torch.int16), combined.view(torch.int16)),
        grouped_rows_rel_l2_to_fp64=float((y.double() - yref).norm() / yref.norm()),
        grouped_rows_worst_row_rel_l2=float(((y.double() - yref).norm(dim=1) / yref.norm(dim=1)).max()),
        topk_ids_distinct=bool((idx.sort(1).values.diff(dim=1) != 0).all()),
        prob_ties_within_token=int((w.sort(1).values.diff(dim=1) == 0).sum()),
    )
    piece["passed"] = all(v for k, v in piece.items() if isinstance(v, bool))
    pieces.append(piece)
with (OUT / "m2_layer_same_input.csv").open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
with (OUT / "m2_checkpoint_pieces.csv").open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(pieces[0]))
    wr.writeheader()
    wr.writerows(pieces)
print("\ncheckpoint piecewise checks: layers passed", sum(p["passed"] for p in pieces), "/", len(pieces))
for p in pieces:
    if not p["passed"]:
        print("FAILED", p)
print("grouped rows rel L2 to FP64, min/max over layers:", min(p["grouped_rows_rel_l2_to_fp64"] for p in pieces),
      max(p["grouped_rows_rel_l2_to_fp64"] for p in pieces), "worst row:", max(p["grouped_rows_worst_row_rel_l2"] for p in pieces))
print("prob ties within a token (sum over layers):", sum(p["prob_ties_within_token"] for p in pieces))
print("summary over 24 layers, rel L2 to FP64 (mean / max) and max bf16 steps from the rounded FP64 value:")
for name in BF16_NAMES + ("fp64_rounded_to_bf16",):
    r = [x for x in rows if x["implementation"] == name]
    print(f"  {name:22s} mean {sum(x['rel_l2_to_fp64'] for x in r) / len(r):.6f} max {max(x['rel_l2_to_fp64'] for x in r):.6f} "
          f"worst-token max {max(x['worst_token_rel_l2'] for x in r):.5f} max|err| {max(x['max_abs_to_fp64'] for x in r):.5f} "
          f"max steps {max(x['max_bf16_steps_from_rounded_fp64'] for x in r)}")

# ------------------------------------------------------------------ (b) trajectories
print("\n== (b) each implementation's own decode run: hidden states against the FP32 decode on the same cache ==")
model32 = copy.deepcopy(model).float()
experts32 = [layer.block_sparse_moe.experts for layer in model32.model.layers]
seen32 = []
hooks = [m.register_forward_hook(lambda mod, args, out: seen32.append(args[1].clone())) for m in experts32]
ref = decode(model32, "grouped_mm", ids, cast_cache(cache, torch.float32), output_hidden_states=True)
for hk in hooks:
    hk.remove()
ref_hidden = [x[:, -1].double() for x in ref.hidden_states]
traj = []
for name in BF16_NAMES:
    seen, out = capture(lambda: decode(model, name, ids, cache, output_hidden_states=True))
    hidden = [x[:, -1].double() for x in out.hidden_states]
    for layer in range(len(hidden)):
        err = hidden[layer] - ref_hidden[layer]
        row = dict(implementation=name, hidden_state=layer, rel_l2_all=float(err.norm() / ref_hidden[layer].norm()),
                   rel_l2_sequence8=float(err[8].norm() / ref_hidden[layer][8].norm()),
                   max_sequence_rel_l2=float((err.norm(dim=1) / ref_hidden[layer].norm(dim=1)).max()))
        if layer < len(seen):
            mine, theirs = seen[layer][1].sort(1).values, seen32[layer].sort(1).values
            row["tokens_with_topk_set_differing_from_fp32"] = int((mine != theirs).any(1).sum())
            row["sequence8_topk_set_differs"] = bool((mine[8] != theirs[8]).any())
        traj.append(row)
with (OUT / "m2_trajectory.csv").open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=["implementation", "hidden_state", "rel_l2_all", "rel_l2_sequence8", "max_sequence_rel_l2",
                                       "tokens_with_topk_set_differing_from_fp32", "sequence8_topk_set_differs"])
    wr.writeheader()
    wr.writerows(traj)
print("hidden  " + " ".join(f"{n:>16s}" for n in BF16_NAMES) + "   (rel L2 to FP32, all 16 sequences | sequence 8)")
for layer in range(len(ref_hidden)):
    r = {x["implementation"]: x for x in traj if x["hidden_state"] == layer}
    print(f"{layer:6d}  " + " ".join(f"{r[n]['rel_l2_all']:16.5f}" for n in BF16_NAMES) + "  |  "
          + " ".join(f"{r[n]['rel_l2_sequence8']:.5f}" for n in BF16_NAMES))
print("tokens (of 16 x 24 layers) whose top-k set differs from the FP32 run:",
      {n: sum(x.get("tokens_with_topk_set_differing_from_fp32", 0) for x in traj if x["implementation"] == n) for n in BF16_NAMES})
print("layers where sequence 8's top-k set differs from the FP32 run:",
      {n: [x["hidden_state"] for x in traj if x["implementation"] == n and x.get("sequence8_topk_set_differs")] for n in BF16_NAMES})
