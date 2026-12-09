"""Stage 1-2: reproduce the 16-sequence decode mismatch, repeat for determinism, and measure every
bfloat16 implementation against FP32 references. Then sweep many other 16-sequence decode batches
to get the base rate of next-token flips per implementation.

Run from the repository root:
  flock -x /tmp/rtx4090-research.lock /home/devel/Projects/pytorch-aten/.venv/bin/python \
      results/rtx4090/routing-storage/logs-aten/decode-mismatch/m1_model.py [sweep_batches]
"""
import copy
import csv
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import BF16_NAMES, OUT, cast_cache, decode, load, use  # noqa: E402

torch.set_grad_enabled(False)
SWEEP = int(sys.argv[1]) if len(sys.argv) > 1 else 40
model, stream = load()
model32 = copy.deepcopy(model).float()
print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
LENGTH = 512


def batch_at(start, batch=16):
    return stream[start: start + batch * (LENGTH + 1)].view(batch, LENGTH + 1)


def references(ids, cache):
    """A: FP32 prefill and decode. B: FP32 decode on the bfloat16 eager cache (same cache as the bf16 runs)."""
    use(model32, "grouped_mm")
    cache32 = model32(ids[:, :LENGTH], use_cache=True).past_key_values
    a = decode(model32, "grouped_mm", ids, cache32).logits[:, -1]
    a_eager = decode(model32, "eager", ids, cache32).logits[:, -1]
    b = decode(model32, "grouped_mm", ids, cast_cache(cache, torch.float32)).logits[:, -1]
    return a, a_eager, b


def run_batch(ids, repeats):
    use(model, "eager")
    cache = model(ids[:, :LENGTH], use_cache=True).past_key_values
    outputs, repeatable = {}, {}
    for name in BF16_NAMES:
        runs = [decode(model, name, ids, cache).logits[:, -1].float() for _ in range(repeats)]
        outputs[name] = runs[0]
        repeatable[name] = all(torch.equal(runs[0], r) for r in runs[1:])
    return cache, outputs, repeatable


# ---------------------------------------------------------------- stage 1: the benchmark's own batch
ids = batch_at(0)
cache, outputs, repeatable = run_batch(ids, repeats=8)
ref_a, ref_a_eager, ref_b = references(ids, cache)
torch.save(dict(ids=ids.cpu(), outputs={k: v.cpu() for k, v in outputs.items()}, ref_a=ref_a.cpu(), ref_b=ref_b.cpu()),
           OUT / "m1_logits.pt")
print("\n== stage 1: benchmark batch (stream[:16*513]) ==")
print("FP32 floor (fp32 eager vs fp32 grouped_mm) max abs", float((ref_a - ref_a_eager).abs().max()),
      "argmax equal", bool((ref_a.argmax(-1) == ref_a_eager.argmax(-1)).all()))
print("eager logits max abs", float(outputs["eager"].abs().max()), "| fp32 A max abs", float(ref_a.abs().max()),
      "| fp32 B max abs", float(ref_b.abs().max()))
for name in BF16_NAMES:
    o = outputs[name]
    print(f"{name:17s} repeatable(8x)={repeatable[name]} max|d eager|={float((o - outputs['eager']).abs().max()):.6f} "
          f"agree_eager={(o.argmax(-1) == outputs['eager'].argmax(-1)).tolist().count(True)}/16 "
          f"agree_refA={(o.argmax(-1) == ref_a.argmax(-1)).tolist().count(True)}/16 "
          f"agree_refB={(o.argmax(-1) == ref_b.argmax(-1)).tolist().count(True)}/16 "
          f"L2_refA={float((o - ref_a).norm()):.3f} L2_refB={float((o - ref_b).norm()):.3f} "
          f"max|d refB|={float((o - ref_b).abs().max()):.4f}")

rows = []
print("\nper-sequence detail (rows where any implementation's argmax differs from eager or the FP32 references)")
for b in range(16):
    tops = {name: int(outputs[name][b].argmax()) for name in BF16_NAMES}
    tops["fp32_A"], tops["fp32_B"] = int(ref_a[b].argmax()), int(ref_b[b].argmax())
    cands = sorted(set(tops.values()))
    for name in list(BF16_NAMES) + ["fp32_A", "fp32_B"]:
        logits = outputs[name][b] if name in outputs else (ref_a if name == "fp32_A" else ref_b)[b]
        top2 = logits.topk(2)
        rows.append(dict(sequence=b, implementation=name, top1=int(top2.indices[0]), top2=int(top2.indices[1]),
                         top1_logit=float(top2.values[0]), top2_logit=float(top2.values[1]),
                         margin=float(top2.values[0] - top2.values[1]),
                         l2_to_fp32_A=float((logits - ref_a[b]).norm()), l2_to_fp32_B=float((logits - ref_b[b]).norm()),
                         max_abs_to_fp32_B=float((logits - ref_b[b]).abs().max()),
                         candidate_logits=" ".join(f"{c}:{float(logits[c]):.4f}" for c in cands)))
    if len(cands) > 1:
        print(f"sequence {b}: candidates {cands}")
        for r in rows[-len(BF16_NAMES) - 2:]:
            print(f"   {r['implementation']:17s} top1={r['top1']} ({r['top1_logit']:.4f}) top2={r['top2']} "
                  f"({r['top2_logit']:.4f}) margin={r['margin']:.4f} | {r['candidate_logits']} | "
                  f"L2 to A={r['l2_to_fp32_A']:.3f} B={r['l2_to_fp32_B']:.3f}")
with (OUT / "m1_benchmark_batch.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# ---------------------------------------------------------------- stage 2: other batches, base rates
print(f"\n== stage 2: {SWEEP} batches of 16 sequences at other stream offsets ==", flush=True)
stride = (stream.numel() - 16 * (LENGTH + 1)) // max(SWEEP - 1, 1)
rows = []
for j in range(SWEEP):
    start = j * stride
    ids = batch_at(start)
    cache, outputs, repeatable = run_batch(ids, repeats=2)
    ref_a, _, ref_b = references(ids, cache)
    margin_b = ref_b.topk(2).values
    for name in BF16_NAMES:
        o = outputs[name]
        for b in range(16):
            rows.append(dict(batch=j, start=start, sequence=b, implementation=name, repeatable=repeatable[name],
                             agrees_eager=bool(o[b].argmax() == outputs["eager"][b].argmax()),
                             agrees_fp32_A=bool(o[b].argmax() == ref_a[b].argmax()),
                             agrees_fp32_B=bool(o[b].argmax() == ref_b[b].argmax()),
                             l2_to_fp32_A=float((o[b] - ref_a[b]).norm()), l2_to_fp32_B=float((o[b] - ref_b[b]).norm()),
                             max_abs_to_fp32_B=float((o[b] - ref_b[b]).abs().max()),
                             max_abs_to_eager=float((o[b] - outputs["eager"][b]).abs().max()),
                             fp32_B_margin=float(margin_b[b, 0] - margin_b[b, 1])))
    print("batch", j, "done", flush=True)
with (OUT / "m1_sweep.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{'implementation':17s} n  repeatable  !=eager  !=fp32_A  !=fp32_B  meanL2_A  meanL2_B  medL2_B  p95L2_B  maxL2_B  max|d B|")
for name in BF16_NAMES:
    r = [x for x in rows if x["implementation"] == name]
    l2b = torch.tensor([x["l2_to_fp32_B"] for x in r])
    l2a = torch.tensor([x["l2_to_fp32_A"] for x in r])
    print(f"{name:17s} {len(r)} {all(x['repeatable'] for x in r)!s:10s} {sum(not x['agrees_eager'] for x in r):7d} "
          f"{sum(not x['agrees_fp32_A'] for x in r):9d} {sum(not x['agrees_fp32_B'] for x in r):9d} "
          f"{float(l2a.mean()):9.3f} {float(l2b.mean()):9.3f} {float(l2b.median()):8.3f} "
          f"{float(l2b.quantile(0.95)):8.3f} {float(l2b.max()):8.3f} {max(x['max_abs_to_fp32_B'] for x in r):.3f}")
flips = [x for x in rows if not x["agrees_fp32_B"]]
print("fp32_B margin of sequences flipped vs fp32_B: ",
      sorted(set((x["batch"], x["sequence"], round(x["fp32_B_margin"], 4)) for x in flips))[:80])
