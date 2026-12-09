"""Stage 4: the checkpoint ops alone at decode sizes (16 tokens, 32 experts, top-8 and neighbours).

Part 1  random and boundary inputs against references, bitwise:
        offsets = cumsum(bincount), both maps = stable sort, combine = FP32 slot-order fused multiply-add
        accumulation rounded once (the fused step is emulated in double), _moe_map_combine and the CPU op.
        The first run used an unfused FP32 reference and reported 277 combine differences, all in FP32
        inputs or in products that underflow FP32 ('tiny' probabilities x 'tiny' values); CUDA equalled the
        CPU op in every one. Its log and CSV are kept as m3_stress-run1-unfused-reference.*.
Part 2  the same input repeated: every result must be bit-identical to the first (race check), with
        calls of other sizes interleaved.
Part 3  the 24 real layer inputs of the benchmark's 16-sequence decode (m2_eager_layer_inputs.pt) through
        the whole checkpoint experts forward with the model's weights, repeated.

Run from the repository root with PYTHONPATH set to it.
  m3_stress.py [cases=6000] [repeat_cases=200] [repeats=100] [layer_repeats=300]
"""
import csv
import random
import sys

import torch
from torch.nn import _moe_routing as moe

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import OUT  # noqa: E402

torch.set_grad_enabled(False)
CASES, REPEAT_CASES, REPEATS, LAYER_REPEATS = (int(a) for a in (sys.argv[1:] + ["6000", "200", "100", "300"][len(sys.argv) - 1:]))
rng = random.Random(20261209)
gen = torch.Generator().manual_seed(20261209)
ROUTES = ("uniform", "one_set", "one_set_shuffled", "few_experts", "hot", "low_block", "high_block", "ascending", "descending", "cyclic")
PROBS = ("softmax", "equal", "one_hot", "pair_ties", "tiny", "with_zeros", "uniform", "all_ties_but_one")
VALUES = ("normal", "large", "cancelling", "tiny", "constant")


def draw_ids(kind, tokens, experts, top_k):
    scores = torch.rand(tokens, experts, generator=gen)
    if kind == "one_set":
        scores = scores[:1].expand(tokens, experts)
    elif kind == "one_set_shuffled":
        chosen = torch.randperm(experts, generator=gen)[:top_k]
        scores = torch.rand(tokens, experts, generator=gen)
        scores[:, chosen] += 2.0
    elif kind == "few_experts":
        keep = torch.randperm(experts, generator=gen)[: min(experts, top_k + rng.randrange(1, 5))]
        scores[:, keep] += 2.0
    elif kind == "hot":
        scores[:, : max(1, experts // 8)] += 0.5
    elif kind == "low_block":
        scores[:, :top_k] += 2.0
    elif kind == "high_block":
        scores[:, experts - top_k:] += 2.0
    ids = scores.topk(top_k).indices
    if kind == "ascending":
        ids = ids.sort(1).values
    elif kind == "descending":
        ids = ids.sort(1, descending=True).values
    elif kind == "cyclic":
        ids = (torch.arange(tokens)[:, None] + torch.arange(top_k)[None]) % experts
    return ids


def draw_probs(kind, tokens, top_k):
    if kind == "softmax":
        p = torch.softmax(torch.randn(tokens, top_k, generator=gen) * rng.choice((0.3, 1.0, 4.0)), -1)
    elif kind == "equal":
        p = torch.full((tokens, top_k), 1.0 / top_k)
    elif kind == "one_hot":
        p = torch.zeros(tokens, top_k)
        p[torch.arange(tokens), torch.randint(top_k, (tokens,), generator=gen)] = 1.0
    elif kind == "pair_ties":
        p = torch.softmax(torch.randn(tokens, (top_k + 1) // 2, generator=gen), -1).repeat_interleave(2, 1)[:, :top_k] / 2
    elif kind == "tiny":
        p = torch.rand(tokens, top_k, generator=gen) * 1e-30
    elif kind == "with_zeros":
        p = torch.softmax(torch.randn(tokens, top_k, generator=gen), -1) * (torch.rand(tokens, top_k, generator=gen) > 0.5)
    elif kind == "uniform":
        p = torch.rand(tokens, top_k, generator=gen)
    else:
        p = torch.full((tokens, top_k), 0.1)
        p[:, rng.randrange(top_k)] = 0.3
    return p


def draw_values(kind, rows, hidden):
    y = torch.randn(rows, hidden, generator=gen)
    if kind == "large":
        y = y * 1e4
    elif kind == "cancelling":
        y = y.sign() * 1000.0 + y * 0.01
    elif kind == "tiny":
        y = y * 1e-20
    elif kind == "constant":
        y = torch.full_like(y, 1.0)
    return y


def references(ids, probs, y, experts):
    tokens, top_k = ids.shape
    order = torch.sort(ids.reshape(-1), stable=True).indices
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    acc = torch.zeros(tokens, y.shape[1], dtype=torch.float32, device=y.device)
    rows = inverse.view(tokens, top_k)
    for i in range(top_k):
        # fused multiply-add emulated in double: the product is exact there, one rounding to FP32 per slot
        acc = (acc.double() + y[rows[:, i]].double() * probs[:, i, None].float().double()).float()
    return torch.bincount(ids.reshape(-1), minlength=experts).cumsum(0), order // top_k, inverse, acc.to(y.dtype)


def bits(x):
    return x.contiguous().view(torch.int16 if x.dtype in (torch.bfloat16, torch.float16) else torch.int32)


def run_ops(ids, probs, y, experts):
    route = moe.checkpoint_route(ids, experts)
    gather = moe.checkpoint_permute(ids, route, expert_order=True)
    inverse = moe.checkpoint_permute(ids, route, expert_order=False)
    out = moe.checkpoint_combine(y, ids, probs, route)
    # _moe_map_combine has a CUDA kernel only
    return route, gather, inverse, out, torch._moe_map_combine(y, inverse.view_as(ids), probs) if y.is_cuda else out


# ------------------------------------------------------------------ part 1
rows, saved = [], []
for case in range(CASES):
    decode_shape = case % 2 == 0
    tokens, experts, top_k = (16, 32, 8) if decode_shape else (
        rng.choice((1, 2, 3, 8, 15, 16, 17, 31, 32, 33, 63, 64)), rng.choice((8, 32, 64, 256)), rng.choice((1, 2, 4, 8)))
    hidden = 1024 if case % 4 == 0 else rng.choice((1, 7, 24, 64, 127, 1025))
    route_kind, prob_kind, value_kind = rng.choice(ROUTES), rng.choice(PROBS), rng.choice(VALUES)
    dtype = torch.bfloat16 if case % 5 else rng.choice((torch.float16, torch.float32))
    id_dtype = torch.int64 if case % 3 else torch.int32
    ids = draw_ids(route_kind, tokens, experts, top_k).to(id_dtype)
    probs = draw_probs(prob_kind, tokens, top_k).to(dtype)
    y = draw_values(value_kind, tokens * top_k, hidden).to(dtype)
    ref_offsets, ref_gather, ref_inverse, ref_out = references(ids, probs, y, experts)
    g = [t.cuda() for t in (ids, probs, y)]
    route, gather, inverse, out, map_out = run_ops(*g, experts)
    cpu = run_ops(ids, probs, y, experts)
    exact = dtype != torch.float32  # FP32 inputs: products round, fused and unfused accumulation may differ by an ulp
    checks = dict(
        offsets=torch.equal(route.offsets.cpu().long(), ref_offsets),
        gather=torch.equal(gather.cpu().long(), ref_gather),
        inverse=torch.equal(inverse.cpu().long(), ref_inverse),
        combine=torch.equal(bits(out.cpu()), bits(ref_out)),
        map_combine=torch.equal(bits(map_out), bits(out)),
        combine_cuda_equals_cpu=torch.equal(bits(out.cpu()), bits(cpu[3])),
        maps_cuda_equal_cpu=torch.equal(gather.cpu(), cpu[1]) and torch.equal(inverse.cpu(), cpu[2]),
    )
    finite = bool(torch.isfinite(out).all())  # float16 'large' values overflow in the reference too; informational
    rows.append(dict(case=case, tokens=tokens, experts=experts, top_k=top_k, hidden=hidden, route=route_kind, probs=prob_kind,
                     values=value_kind, dtype=str(dtype).split(".")[1], id_dtype=str(id_dtype).split(".")[1],
                     experts_hit=int((torch.bincount(ids.reshape(-1).long(), minlength=experts) > 0).sum()), finite=finite, **checks,
                     passed=all(checks.values())))
    if not rows[-1]["passed"]:
        print("FAILED", rows[-1], flush=True)
        torch.save(dict(ids=ids, probs=probs, y=y, experts=experts), OUT / f"m3_failed_case{case}.pt")
    if len(saved) < REPEAT_CASES and case % (CASES // REPEAT_CASES) == 0:
        saved.append((g, experts, out.clone(), gather.clone(), inverse.clone()))
with (OUT / "m3_stress.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
failed = [r for r in rows if not r["passed"]]
print(f"part 1: {len(rows)} cases ({sum(r['tokens'] == 16 and r['experts'] == 32 and r['top_k'] == 8 for r in rows)} at 16 tokens x 32 experts x top-8), "
      f"{len(failed)} failed")
for key in ("offsets", "gather", "inverse", "combine", "map_combine", "combine_cuda_equals_cpu", "maps_cuda_equal_cpu"):
    print(f"   {key}: {sum(not r[key] for r in rows)} failures")

# ------------------------------------------------------------------ part 2
big_ids = torch.rand(4096, 32, generator=gen).topk(8).indices.cuda()
big_probs = torch.rand(4096, 8, generator=gen).to(torch.bfloat16).cuda()
big_y = torch.randn(4096 * 8, 1024, generator=gen).to(torch.bfloat16).cuda()
differing = total = 0
for index, (g, experts, first, gather0, inverse0) in enumerate(saved):
    for repeat in range(REPEATS):
        if repeat % 7 == 3:  # other sizes in between, no synchronization
            run_ops(big_ids, big_probs, big_y, 32)
        route, gather, inverse, out, map_out = run_ops(*g, experts)
        same = torch.equal(bits(out), bits(first)) and torch.equal(bits(map_out), bits(first)) and torch.equal(gather, gather0) and torch.equal(inverse, inverse0)
        differing += not same
        total += 1
print(f"part 2: {len(saved)} inputs x {REPEATS} repeats = {total} runs, {differing} differed from the first run")
part2_differing = differing

# ------------------------------------------------------------------ part 3
from transformers.integrations import moe as hf_moe  # noqa: E402

from common import load  # noqa: E402
from experiments.compact_moe_route.bench_aten_model import checkpoint_experts_forward  # noqa: E402

model, _ = load()
layers = torch.load(OUT / "m2_eager_layer_inputs.pt")
differing = total = 0
for layer, item in enumerate(layers):
    module = model.model.layers[layer].block_sparse_moe.experts
    h, idx, w = item["h"].cuda(), item["idx"].cuda(), item["w"].cuda()
    first = checkpoint_experts_forward(module, h, idx, w)
    for repeat in range(LAYER_REPEATS):
        if repeat % 5 == 2:
            run_ops(big_ids, big_probs, big_y, 32)
        if repeat % 11 == 5:
            hf_moe.grouped_mm_experts_forward(module, h, idx, w)
        out = checkpoint_experts_forward(module, h, idx, w)
        differing += not torch.equal(bits(out), bits(first))
        total += 1
print(f"part 3: 24 real decode layers x {LAYER_REPEATS} repeats = {total} whole checkpoint forwards, {differing} differed from the first run")
raise SystemExit(bool(failed) or differing > 0 or part2_differing > 0)
