"""Whole MoE layer with the ATen checkpoint ops against stored sort maps.

Runs with the source-built PyTorch fork only (no Triton). Every method does
the same work on the same router output: build its route, gather the expert
inputs, run the gate/up and down grouped GEMMs (torch.nn.functional.grouped_mm,
bfloat16) and reduce the expert rows back to token order.

  sorted_maps_gather   stable sort, int64 gather and inverse maps kept,
                       reduction = gather (tokens, top_k, hidden) and sum
  sorted_maps_int32    same with both maps narrowed to int32
  sorted_maps_scatter  stable sort, gather map and sorted probabilities kept,
                       reduction = index_add_ in expert-major order
  aten_checkpoint      _moe_checkpoint_route / permute / combine

Reported per case: paired whole-layer and route-only (no GEMM) times, the
bytes each method keeps between preparation and the reduction, the peak
allocation of one layer above its inputs and weights, and whether the output
equals the slot-order FP32 reference bitwise. With --split the int32 and
index_add_ baselines give way to two hybrids, ATen routing with the stock
gathered sum and the stock sort with the ATen combine, which separate the
gain of the routing ops from the gain of the fused reduction. On the fork's
moe-map-combine-experiment branch (which adds torch._moe_map_combine, the
same fused combine reading a stored int32 inverse map) --split instead
compares stored maps + fused combine with the checkpoint ops. --split partition
keeps the fused map combine fixed and varies how the maps are built: stable
sort, unstable sort of a unique key, one-hot running counts, checkpoint ops.
--split transformers takes transformers' own grouped_mm experts path (bfloat16
weights and sum, no FP32 cast) as the baseline of every ratio. Expert weights are random with
the model's shapes; routes and probabilities are the real ones (Qwen has no
probabilities in its trace and gets softmax values).
"""

import argparse
import csv
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn import _moe_routing as moe


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return out.replace(", ", "/")


def sort_maps(ids, experts, narrow):
    flat = ids.reshape(-1)
    values, order = torch.sort(flat, stable=True)
    gather = order // ids.shape[1]
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(order.numel(), device=order.device)
    offsets = expert_ends(values, experts)
    if narrow:
        gather, inverse = gather.int(), inverse.int()
    return offsets, gather, inverse, order


def expert_ends(sorted_ids, experts):
    """Expert end offsets from sorted IDs. torch.bincount would cost a host sync (about 170 us) per call."""
    bounds = torch.arange(1, experts + 1, device=sorted_ids.device, dtype=sorted_ids.dtype)
    return torch.searchsorted(sorted_ids, bounds).to(torch.int32)


def methods(x, ids, probs, gate_up, down, experts, window, split=False):
    tokens, top_k = ids.shape
    hidden = x.shape[1]

    def experts_out(rows, offsets, gemm):
        if not gemm:
            return rows
        gate, up = F.grouped_mm(rows, gate_up, offs=offsets).chunk(2, dim=1)
        return F.grouped_mm(F.silu(gate) * up, down, offs=offsets)

    def sorted_gather(gemm=True, narrow=False):
        offsets, gather, inverse, _ = sort_maps(ids, experts, narrow)
        kept = offsets.nbytes + gather.nbytes + inverse.nbytes
        y = experts_out(x.index_select(0, gather), offsets, gemm)
        picked = y.index_select(0, inverse).view(tokens, top_k, hidden)
        return (picked.float() * probs.float().unsqueeze(-1)).sum(1).to(x.dtype), kept

    def sorted_scatter(gemm=True):
        offsets, gather, _, order = sort_maps(ids, experts, False)
        weights = probs.reshape(-1)[order]
        del order
        kept = offsets.nbytes + gather.nbytes + weights.nbytes
        y = experts_out(x.index_select(0, gather), offsets, gemm)
        out = torch.zeros(tokens, hidden, dtype=torch.float32, device=x.device)
        out.index_add_(0, gather, y.float() * weights.float().unsqueeze(-1))
        return out.to(x.dtype), kept

    def checkpoint(gemm=True):
        route = moe.checkpoint_route(ids, experts, window_tokens=window)
        kept = route.offsets.nbytes + route.checkpoints.nbytes
        gather = moe.checkpoint_permute(ids, route, expert_order=True)
        rows = x.index_select(0, gather)
        del gather
        y = experts_out(rows, route.offsets, gemm)
        return moe.checkpoint_combine(y, ids, probs, route), kept

    def checkpoint_route_stock_sum(gemm=True):
        """ATen route and maps, stock reduction: what the routing ops alone change."""
        route = moe.checkpoint_route(ids, experts, window_tokens=window)
        gather = moe.checkpoint_permute(ids, route, expert_order=True)
        inverse = moe.checkpoint_permute(ids, route, expert_order=False)
        kept = route.offsets.nbytes + inverse.nbytes
        rows = x.index_select(0, gather)
        del gather
        y = experts_out(rows, route.offsets, gemm)
        picked = y.index_select(0, inverse).view(tokens, top_k, hidden)
        return (picked.float() * probs.float().unsqueeze(-1)).sum(1).to(x.dtype), kept

    def sorted_route_fused_combine(gemm=True):
        """Stock sort for the gather map, ATen fused combine: what the reduction alone changes."""
        offsets, gather, _, _ = sort_maps(ids, experts, True)
        rows = x.index_select(0, gather)
        del gather
        y = experts_out(rows, offsets, gemm)
        route = moe.checkpoint_route(ids, experts, window_tokens=window)
        kept = route.offsets.nbytes + route.checkpoints.nbytes
        return moe.checkpoint_combine(y, ids, probs, route), kept

    def sorted_maps_map_combine(gemm=True):
        """Stored int32 maps from the stock sort, fused combine reading the inverse map."""
        offsets, gather, inverse, _ = sort_maps(ids, experts, True)
        kept = offsets.nbytes + gather.nbytes + inverse.nbytes
        y = experts_out(x.index_select(0, gather), offsets, gemm)
        return torch._moe_map_combine(y, inverse.view(tokens, top_k), probs), kept

    def aten_maps_map_combine(gemm=True):
        """Both maps from the checkpoint ops (no sort), kept, fused combine reading the inverse map."""
        route = moe.checkpoint_route(ids, experts, window_tokens=window)
        gather = moe.checkpoint_permute(ids, route, expert_order=True)
        inverse = moe.checkpoint_permute(ids, route, expert_order=False)
        kept = route.offsets.nbytes + gather.nbytes + inverse.nbytes
        y = experts_out(x.index_select(0, gather), route.offsets, gemm)
        return torch._moe_map_combine(y, inverse.view(tokens, top_k), probs), kept

    def cumsum_maps(narrow_counts):
        """Stable partition from stock ops without a sort: rank = running count of the route's expert."""
        flat = ids.reshape(-1).long()
        onehot = F.one_hot(flat, experts).to(torch.int32 if not narrow_counts else torch.int16)
        rank = onehot.cumsum(0, dtype=torch.int32).gather(1, flat.unsqueeze(1)).squeeze(1) - 1
        counts = onehot.sum(0, dtype=torch.int32)
        offsets = counts.cumsum(0, dtype=torch.int32)
        inverse = (offsets - counts)[flat] + rank
        gather = torch.empty_like(inverse)
        gather[inverse.long()] = torch.arange(flat.numel(), device=flat.device, dtype=torch.int32) // top_k
        return offsets, gather, inverse

    def cumsum_maps_map_combine(gemm=True):
        offsets, gather, inverse = cumsum_maps(False)
        kept = offsets.nbytes + gather.nbytes + inverse.nbytes
        y = experts_out(x.index_select(0, gather), offsets, gemm)
        return torch._moe_map_combine(y, inverse.view(tokens, top_k), probs), kept

    def keysort_maps_map_combine(gemm=True):
        """Unstable sort of the unique key id * routes + position, which is stable by construction."""
        flat = ids.reshape(-1).long()
        routes = flat.numel()
        keys = torch.sort(flat * routes + torch.arange(routes, device=flat.device)).values
        order = keys % routes
        offsets = expert_ends(keys // routes, experts)
        gather = (order // top_k).int()
        inverse = torch.empty(routes, dtype=torch.int32, device=flat.device)
        inverse[order] = torch.arange(routes, device=flat.device, dtype=torch.int32)
        del order, keys
        kept = offsets.nbytes + gather.nbytes + inverse.nbytes
        y = experts_out(x.index_select(0, gather), offsets, gemm)
        return torch._moe_map_combine(y, inverse.view(tokens, top_k), probs), kept

    def transformers_grouped(gemm=True):
        """transformers 5.22.2 grouped_mm_experts_forward, step for step: unstable sort, histc offsets,
        weights multiplied into the expert rows, inverse gather, reshape and sum, all in the input dtype."""
        flat = ids.reshape(-1)
        sorted_ids, perm = torch.sort(flat)
        rows = x[perm // top_k]
        weights = probs.reshape(-1)[perm]
        offsets = torch.cumsum(torch.histc(sorted_ids.int(), bins=experts, min=0, max=experts - 1), dim=0,
                               dtype=torch.int32)
        kept = offsets.nbytes + perm.nbytes + weights.nbytes
        y = experts_out(rows, offsets, gemm)
        weighted = y * weights.unsqueeze(-1)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.size(0), device=perm.device)
        return weighted[inverse].view(tokens, top_k, hidden).sum(dim=1).to(x.dtype), kept

    if split == "transformers":
        return {
            "sorted_maps_gather": sorted_gather,
            "transformers_grouped_mm": transformers_grouped,
            "sorted_maps_map_combine": sorted_maps_map_combine,
            "aten_maps_map_combine": aten_maps_map_combine,
            "aten_checkpoint": checkpoint,
        }
    if split == "partition":
        return {
            "sorted_maps_gather": sorted_gather,
            "sorted_maps_map_combine": sorted_maps_map_combine,
            "keysort_maps_map_combine": keysort_maps_map_combine,
            "cumsum_maps_map_combine": cumsum_maps_map_combine,
            "aten_maps_map_combine": aten_maps_map_combine,
            "aten_checkpoint": checkpoint,
        }
    if split and hasattr(torch, "_moe_map_combine"):
        return {
            "sorted_maps_gather": sorted_gather,
            "sorted_maps_map_combine": sorted_maps_map_combine,
            "aten_maps_map_combine": aten_maps_map_combine,
            "sorted_route_aten_combine": sorted_route_fused_combine,
            "aten_checkpoint": checkpoint,
        }
    if split:
        return {
            "sorted_maps_gather": sorted_gather,
            "aten_route_stock_sum": checkpoint_route_stock_sum,
            "sorted_route_aten_combine": sorted_route_fused_combine,
            "aten_checkpoint": checkpoint,
        }
    return {
        "sorted_maps_gather": sorted_gather,
        "sorted_maps_int32": lambda gemm=True: sorted_gather(gemm, True),
        "sorted_maps_scatter": sorted_scatter,
        "aten_checkpoint": checkpoint,
    }


def reference(x, ids, probs, gate_up, down, experts):
    """Slot-order FP32 accumulation, one slot at a time."""
    offsets, gather, inverse, _ = sort_maps(ids, experts, False)
    gate, up = F.grouped_mm(x.index_select(0, gather), gate_up, offs=offsets).chunk(2, dim=1)
    y = F.grouped_mm(F.silu(gate) * up, down, offs=offsets)
    inverse = inverse.view(ids.shape)
    out = torch.zeros(ids.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for slot in range(ids.shape[1]):
        out += probs[:, slot].float().unsqueeze(-1) * y.index_select(0, inverse[:, slot]).float()
    return out.to(x.dtype)


def timed(call, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e6


def peak(call):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out, kept = call()
    torch.cuda.synchronize()
    value = torch.cuda.max_memory_allocated() - before
    del out
    return value, kept


def real_cases(args):
    """Real layer inputs, routes, probabilities and expert weights dumped from the models (float16 -> bfloat16)."""
    for item in torch.load(args.real_granite, map_location="cpu"):
        yield (item["model"], item["sample"], item["ids"], item["probs"], item["gate_up"].shape[0],
               item["a"], item["gate_up"], item["down"])
    qwen = torch.load(args.real_qwen, map_location="cpu")
    for item in qwen["batches"]:
        yield (item["model"], f"{item['sample']}_{item['ids'].shape[0]}", item["ids"], item["probs"],
               qwen["gate_up"].shape[0], item["a"], qwen["gate_up"], qwen["down"])


def cases(args):
    if args.real_granite:
        yield from real_cases(args)
        return
    for model, sample, ids, probs, experts, hidden, inner in synthetic_cases(args):
        g = torch.Generator(device="cuda").manual_seed(3)
        x = torch.randn(ids.shape[0], hidden, device="cuda", dtype=torch.bfloat16, generator=g)
        gate_up = torch.randn(experts, hidden, 2 * inner, device="cuda", dtype=torch.bfloat16, generator=g) / hidden ** 0.5
        down = torch.randn(experts, inner, hidden, device="cuda", dtype=torch.bfloat16, generator=g) / inner ** 0.5
        yield model, sample, ids, probs, experts, x, gate_up, down


def synthetic_cases(args):
    data = torch.load(args.granite, map_location="cpu")
    for split in ("development", "validation"):
        for layer in (0, 11, 23):
            ids, probs = data["batches"][f"{split}/prefill-2048"][layer]
            ids = ids.reshape(-1, ids.shape[-1])
            yield "granite", f"{split}{layer}", ids.int(), probs.reshape(ids.shape), data["experts"], 1024, 512
    layers = torch.tensor([json.loads(line)["layers"] for line in args.qwen.read_text().splitlines()], dtype=torch.int32)
    for layer in (0, 19, 39):
        for tokens in (2048, 12288):
            ids = layers[64:64 + tokens, layer].contiguous()
            g = torch.Generator().manual_seed(layer)
            probs = (torch.randn(tokens, 256, generator=g) * 1.5).softmax(-1).sort(1, descending=True).values
            yield "qwen36", f"layer{layer}", ids, probs[:, :ids.shape[1]].contiguous(), 256, 1024, 256
    # Beyond one 65,536-token segment: the trace's layers one after another, smaller hidden size to fit 10 GB.
    stream = layers.permute(1, 0, 2).reshape(-1, layers.shape[-1])
    for tokens in args.large_tokens:
        ids = stream[:tokens].contiguous()
        g = torch.Generator().manual_seed(tokens)
        probs = (torch.randn(tokens, 16, generator=g) * 1.5).softmax(-1).sort(1, descending=True).values
        yield "qwen36", f"layers_concat_{tokens}", ids, probs[:, :ids.shape[1]].contiguous(), 256, *args.large_shape


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--real-granite", type=Path, help="dump of real Granite layers (with --real-qwen)")
    parser.add_argument("--real-qwen", type=Path, help="dump of real Qwen layer-19 weights and batches")
    parser.add_argument("--large-tokens", type=int, nargs="*", default=[],
                        help="extra batches above 65,536 tokens (needs the segmented ops)")
    parser.add_argument("--large-shape", type=int, nargs=2, default=[256, 128], metavar=("HIDDEN", "INNER"),
                        help="expert shape of the --large-tokens batches (256 128 fits 10 GB)")
    parser.add_argument("--only-large", action="store_true", help="skip the 2,048 and 12,288-token cases")
    parser.add_argument("--split", nargs="?", const=True, default=False, choices=("partition", "transformers"),
                        help="replace the int32 and index_add_ baselines with hybrids that swap one half each; "
                             "'partition' compares stock ways to build the maps under the fused map combine")
    parser.add_argument("--truncate", type=int, nargs="*", default=[],
                        help="run each case on its first N tokens only (decode-sized batches)")
    args = parser.parse_args()
    rows = []
    selected = (case for case in cases(args) if not args.only_large or case[1].startswith("layers_concat_"))
    if args.truncate:
        selected = [(model, f"{sample}_first{n}", ids[:n], probs[:n], experts, x[:n], gate_up, down)
                    for model, sample, ids, probs, experts, x, gate_up, down in selected for n in args.truncate
                    if n <= ids.shape[0]]
    for model, sample, ids, probs, experts, x, gate_up, down in selected:
        ids, probs = ids.cuda().contiguous(), probs.cuda().to(torch.bfloat16).contiguous()
        tokens, top_k = ids.shape
        x, gate_up, down = (t.cuda().to(torch.bfloat16).contiguous() for t in (x, gate_up, down))
        hidden, inner = x.shape[1], down.shape[1]
        calls = methods(x, ids, probs, gate_up, down, experts, args.window, args.split)
        expected = reference(x, ids, probs, gate_up, down, experts)
        names = list(calls)
        for name in names:  # warm up
            calls[name]()
            calls[name](gemm=False)
        samples = {(name, gemm): [] for name in names for gemm in (True, False)}
        order = list(samples)
        rng = random.Random(11)
        start = telemetry()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name, gemm in order:
                samples[name, gemm].append(timed(lambda: calls[name](gemm=gemm), args.repeats))
        end = telemetry()
        base_name = "transformers_grouped_mm" if args.split == "transformers" else "sorted_maps_gather"
        base = samples[base_name, True]
        base_route = samples[base_name, False]
        weights = gate_up.nbytes + down.nbytes
        for name in names:
            layer_peak, kept = peak(calls[name])
            route_peak, _ = peak(lambda: calls[name](gemm=False))
            out, _ = calls[name]()
            layer = samples[name, True]
            route = samples[name, False]
            rows.append(dict(
                model=model, sample=sample, tokens=tokens, experts=experts, top_k=top_k, hidden=hidden, inner=inner,
                window=args.window, weights="real" if args.real_granite else "random", method=name,
                bitwise_reference=torch.equal(out.view(torch.int16), expected.view(torch.int16)),
                max_abs_diff=float((out.float() - expected.float()).abs().max()),
                kept_bytes=kept, layer_peak_bytes=layer_peak, route_only_peak_bytes=route_peak,
                weight_bytes=weights, kept_share_of_layer_peak=kept / layer_peak,
                kept_share_of_weights=kept / weights,
                layer_us=statistics.median(layer),
                layer_ratio=statistics.median(a / b for a, b in zip(layer, base)),
                layer_q1=statistics.quantiles([a / b for a, b in zip(layer, base)], n=4)[0],
                layer_q3=statistics.quantiles([a / b for a, b in zip(layer, base)], n=4)[2],
                route_us=statistics.median(route),
                route_ratio=statistics.median(a / b for a, b in zip(route, base_route)),
                route_share_of_layer=statistics.median(route) / statistics.median(layer),
                gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
        del x, gate_up, down, calls, expected
        torch.cuda.empty_cache()
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
