"""Random stress of the fork's checkpoint ops across segment boundaries: CUDA against CPU.

Runs with the source-built PyTorch fork. Every case draws a shape (tokens up
to several 65,536-token segments, top-k, experts, window), a route with a
random skew (uniform, a few hot experts, or one expert taking every token)
and compares, bitwise, the CUDA and CPU results of _moe_checkpoint_route,
both _moe_checkpoint_permute maps, _moe_checkpoint_combine and the expert
gradient of its backward (the probability gradient, a bfloat16 dot product
whose summation order differs by device, is compared with a tolerance). The
CPU maps are also checked against a stable sort. Writes one CSV row per case.
"""

import argparse
import csv
import random
from pathlib import Path

import torch
from torch.nn import _moe_routing as moe


def draw(rng, generator):
    experts = rng.choice((2, 8, 32, 64, 256))
    top_k = rng.choice([k for k in (1, 2, 4, 8, 32) if k <= experts])
    window = rng.choice((32, 64, 128, 256, 512))
    tokens = rng.choice((65535, 65536, 65537, 70000, 131072, 131073, 196608, rng.randrange(65537, 200000)))
    skew = rng.choice(("uniform", "hot", "one_expert"))
    scores = torch.rand(tokens, experts, generator=generator)
    if skew == "hot":
        scores[:, : max(1, experts // 8)] += 0.5
    elif skew == "one_expert":
        scores[:, rng.randrange(experts)] += 2.0
    return experts, top_k, window, tokens, skew, scores.topk(top_k).indices.int()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    rows = []
    for case in range(args.cases):
        experts, top_k, window, tokens, skew, ids = draw(rng, generator)
        probs = torch.rand(tokens, top_k, generator=generator).to(torch.bfloat16)
        y = torch.randn(tokens * top_k, args.hidden, generator=generator).to(torch.bfloat16)
        cpu = moe.checkpoint_route(ids, experts, window_tokens=window)
        gpu = moe.checkpoint_route(ids.cuda(), experts, window_tokens=window)
        order = torch.sort(ids.reshape(-1), stable=True).indices
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel())
        checks = dict(
            offsets=torch.equal(cpu.offsets, gpu.offsets.cpu()),
            checkpoints=torch.equal(cpu.checkpoints, gpu.checkpoints.cpu()),
            cpu_gather_is_stable_sort=torch.equal(moe.checkpoint_permute(ids, cpu).long(), order // top_k),
            cpu_inverse_is_stable_sort=torch.equal(moe.checkpoint_permute(ids, cpu, expert_order=False).long(), inverse),
            gather=torch.equal(moe.checkpoint_permute(ids, cpu), moe.checkpoint_permute(ids.cuda(), gpu).cpu()),
            inverse=torch.equal(moe.checkpoint_permute(ids, cpu, expert_order=False),
                                moe.checkpoint_permute(ids.cuda(), gpu, expert_order=False).cpu()),
            combine=torch.equal(moe.checkpoint_combine(y, ids, probs, cpu).view(torch.int16),
                                moe.checkpoint_combine(y.cuda(), ids.cuda(), probs.cuda(), gpu).cpu().view(torch.int16)),
        )
        grad = torch.randn(tokens, args.hidden, generator=generator).to(torch.bfloat16)
        backward = torch.ops.aten._moe_checkpoint_combine_backward
        cpu_dy, cpu_dp = backward(grad, y, ids, probs, cpu.offsets, cpu.checkpoints, window, [True, True])
        gpu_dy, gpu_dp = backward(grad.cuda(), y.cuda(), ids.cuda(), probs.cuda(), gpu.offsets, gpu.checkpoints,
                                  window, [True, True])
        checks["backward_expert_output"] = torch.equal(cpu_dy.view(torch.int16), gpu_dy.cpu().view(torch.int16))
        checks["backward_probs_close"] = torch.allclose(cpu_dp.float(), gpu_dp.cpu().float(), rtol=2e-2, atol=2e-2)
        rows.append(dict(case=case, tokens=tokens, top_k=top_k, experts=experts, window=window, skew=skew,
                         segments=(tokens + 65535) // 65536, checkpoint_rows=cpu.checkpoints.shape[0], **checks,
                         passed=all(checks.values())))
        print(rows[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not r["passed"]]
    print(f"{len(rows)} cases, {len(failed)} failed")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
