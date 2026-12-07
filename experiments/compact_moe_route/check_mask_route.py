"""Check the order-free mask route against expert-sorted stable maps on CUDA."""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route.id_entropy import load_granite
from experiments.compact_moe_route.mask_route import combine_mask_route, expand_mask_route, prepare_mask_route
from experiments.compact_moe_route.order_free_sets import stable_rows


def reference(ids, probs, experts, window_tokens):
    ids, probs = ids.cpu().long(), probs.cpu()
    sorted_ids, perm = ids.sort(1)
    sorted_probs = probs.gather(1, perm)
    rows, gather = stable_rows(sorted_ids, experts)
    masks = torch.zeros(ids.shape[0], dtype=torch.int64)
    masks.scatter_add_(0, torch.arange(ids.shape[0]).repeat_interleave(ids.shape[1]), (1 << ids.reshape(-1)))
    masks = masks.to(torch.int32)  # wraps expert 31 to the sign bit
    counts = torch.zeros(-(-ids.shape[0] // window_tokens), experts, dtype=torch.long)
    counts.index_put_(((torch.arange(ids.shape[0]) // window_tokens)[:, None].expand_as(ids).reshape(-1), ids.reshape(-1)),
                      torch.ones(ids.numel(), dtype=torch.long), accumulate=True)
    running = counts.cumsum(0)
    return masks, sorted_probs, running[-1].cumsum(0).int(), running[:-1].int(), rows, gather


def combine_reference(source, rows, probs):
    acc = torch.zeros(rows.shape[0], source.shape[1], dtype=torch.float32, device=source.device)
    for i in range(rows.shape[1]):
        acc = torch.addcmul(acc, source[rows[:, i]].float(), probs[:, i, None].float())
    return acc.to(source.dtype)


def check(ids, probs, experts, window_tokens, hidden, generator):
    route = prepare_mask_route(ids, probs, experts, window_tokens=window_tokens)
    masks, sorted_probs, ends, checkpoints, rows, gather = reference(ids, probs, experts, window_tokens)
    result = {
        "masks": torch.equal(route.masks.cpu(), masks),
        "probs": torch.equal(route.probs.cpu(), sorted_probs),
        "offsets": torch.equal(route.offsets.cpu(), ends),
        "checkpoints": torch.equal(route.checkpoints.cpu().int(), checkpoints),
        "gather_map": torch.equal(expand_mask_route(route, expert_order=True).cpu().long(), gather),
        "slot_rows": torch.equal(expand_mask_route(route, expert_order=False).cpu().long(), rows.reshape(-1)),
    }
    source = torch.randn(ids.numel(), hidden, generator=generator).to(device=ids.device, dtype=torch.bfloat16)
    out = combine_mask_route(source, route)
    ref = combine_reference(source, rows.to(ids.device), route.probs)
    result["combine_bitwise"] = torch.equal(out, ref)
    result["combine_mismatch_fraction"] = (out != ref).float().mean().item()
    result["combine_max_abs"] = (out.float() - ref.float()).abs().max().item()
    result["metadata_bytes"] = route.masks.nbytes + route.offsets.nbytes + route.checkpoints.nbytes
    return result


def synthetic(tokens, experts, top_k, clustered, generator):
    scores = torch.rand(tokens, experts, generator=generator)
    if clustered:
        favored = torch.arange(tokens)[:, None] // 128 * 3 + torch.arange(top_k + 1)
        scores.scatter_add_(1, favored % experts, torch.full(favored.shape, 4.0))
    probs, ids = scores.topk(top_k, dim=1)
    return ids.int(), probs.softmax(-1).half()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path)
    parser.add_argument("--hidden", type=int, default=256)
    args = parser.parse_args()
    g = torch.Generator().manual_seed(0)
    cases = []
    if args.granite:
        for model, layer, part, ids, experts, probs in load_granite(args.granite, with_probs=True):
            for w in (128, 512):
                cases.append((f"{model}/{part}/{layer}", ids, probs, experts, w))
    for tokens, experts, top_k in ((1, 1, 1), (33, 8, 2), (511, 32, 8), (513, 32, 8), (4099, 16, 4), (65536, 32, 1)):
        for clustered in (False, True):
            ids, probs = synthetic(tokens, experts, top_k, clustered, g)
            for w in (32, 512):
                cases.append((f"synthetic/{tokens}x{experts}x{top_k}/{'clustered' if clustered else 'uniform'}", ids, probs, experts, w))
    rows = []
    for name, ids, probs, experts, w in cases:
        r = check(ids.cuda().contiguous(), probs.cuda(), experts, w, args.hidden, g)
        rows.append({"case": name, "tokens": ids.shape[0], "experts": experts, "top_k": ids.shape[1], "window": w, **r})
        print(rows[-1], flush=True)
    # CUDA Graph replay with changing router outputs.
    ids, probs = synthetic(2048, 32, 8, False, g)
    ids, probs = ids.cuda(), probs.cuda()
    source = torch.randn(ids.numel(), args.hidden, device="cuda", dtype=torch.bfloat16)
    prepare_mask_route(ids, probs, 32, window_tokens=128)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route = prepare_mask_route(ids, probs, 32, window_tokens=128)
        gather = expand_mask_route(route, expert_order=True)
        out = combine_mask_route(source, route)
    for seed, clustered in ((1, False), (2, True), (3, False)):
        new_ids, new_probs = synthetic(2048, 32, 8, clustered, torch.Generator().manual_seed(seed))
        ids.copy_(new_ids)
        probs.copy_(new_probs)
        graph.replay()
        masks, sorted_probs, ends, checkpoints, ref_rows, ref_gather = reference(ids, probs, 32, 128)
        ok = (torch.equal(gather.cpu().long(), ref_gather) and torch.equal(route.offsets.cpu(), ends)
              and torch.equal(out, combine_reference(source, ref_rows.cuda(), route.probs)))
        rows.append({"case": f"graph-replay/{seed}", "tokens": 2048, "experts": 32, "top_k": 8, "window": 128,
                     "gather_map": ok, "combine_bitwise": ok})
        print(rows[-1], flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
