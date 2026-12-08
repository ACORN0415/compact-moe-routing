"""Checkpoint routes beyond 65,536 tokens: correctness, bytes and paired timing.

Large batches are built from real routing decisions: the Qwen trace's layers
concatenated one after another, and all Granite layers of both splits. Small
real inputs with forced short segments and an all-tokens-same-experts input
cover the segment boundaries and the uint16 range. Timing is paired per round
against mixed arrays (int32 above 65,536 routes); the other controls are run
where their preparation accepts the size and their maps are exact.
"""

import argparse
import csv
import json
import random
import statistics
import subprocess
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route import packed_checkpoint_route, segmented_checkpoint_route as seg
from experiments.compact_moe_route.bench_checkpoint import peak_bytes
from experiments.compact_moe_route.bench_checkpoint_route import preparations, stable_maps
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing, maps
from experiments.compact_moe_route.bitmap_route import combine_bitmap
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from experiments.compact_moe_route.id_entropy import load_granite
from moe_forward import combine


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return out.replace(", ", "/")


def cases(qwen, granite):
    layers = torch.tensor([json.loads(line)["layers"] for line in qwen.read_text().splitlines()], dtype=torch.int32)
    stream = layers.permute(1, 0, 2).reshape(-1, layers.shape[-1])  # layer after layer
    for tokens in (65536, 131072, 262144):
        yield "qwen36", f"layers_concat_{tokens}", stream[:tokens].contiguous(), 256, 512, 65536, True
    # Eight segments where one would do: what the extra base load costs against the plain route.
    yield "qwen36", "layers_concat_65536_seg8192", stream[:65536].contiguous(), 256, 512, 8192, True
    # Density inputs at two segments: uniform and skewed (Zipf-weighted) top-k draws.
    for experts, top_k in ((8, 2), (64, 2), (32, 8), (256, 8), (256, 32)):
        for skew in (False, True):
            g = torch.Generator().manual_seed(experts * 100 + top_k)
            scores = torch.rand(131072, experts, generator=g)
            if skew:
                scores = scores.log() * torch.arange(1, experts + 1).float()  # Gumbel-style: expert e weighted 1/e
            ids = scores.topk(top_k, 1).indices.int().contiguous()
            yield "synthetic", f"{'zipf' if skew else 'uniform'}_{experts}x{top_k}_131072", ids, experts, 512, 65536, True
    parts = [ids for _, _, _, ids, _ in load_granite(granite)]
    experts = next(iter(load_granite(granite)))[4]
    yield "granite", f"layers_concat_{sum(len(p) for p in parts)}", torch.cat(parts).contiguous(), experts, 512, 65536, True
    same = torch.arange(8, dtype=torch.int32).repeat(131072, 1)
    yield "synthetic", "same_experts_131072", same, 32, 512, 65536, False
    yield "synthetic", "same_experts_131072_w32", same, 32, 32, 65536, False
    # Forced short segments on standard sizes.
    yield "qwen36", "layer19_12288_seg2048", layers[64:64 + 12288, 19].contiguous(), 256, 512, 2048, False
    yield "qwen36", "layer19_12288_seg1024_w128", layers[64:64 + 12288, 19].contiguous(), 256, 128, 1024, False
    yield "qwen36", "layer0_13000_seg512", layers[:13000, 0].contiguous(), 256, 512, 512, False
    yield "granite", "dev0_2048_seg512", parts[0].contiguous(), experts, 512, 512, False
    yield "granite", "dev0_2048_one_segment", parts[0].contiguous(), experts, 512, 65536, False
    yield "synthetic", "single_token", torch.tensor([[3, 1, 2, 0]], dtype=torch.int32), 5, 512, 65536, False


def paired(calls, rounds, repeats, seed):
    timers = {name: capture_batched_timing(call, repeats) for name, call in calls.items()}
    samples = {name: [] for name in timers}
    rng = random.Random(seed)
    for _ in range(rounds):
        order = list(timers)
        rng.shuffle(order)
        for name in order:
            samples[name].append(timers[name]())
    base = samples["mixed_arrays"]
    out = {}
    for name, values in samples.items():
        ratios = sorted(v / b for v, b in zip(values, base))
        out[name] = (statistics.median(values), statistics.median(ratios), ratios[len(ratios) // 4],
                     ratios[3 * len(ratios) // 4])
    return out


def route_bytes(route):
    return sum(t.nbytes for t in route if isinstance(t, torch.Tensor))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--only", help="run only samples whose name contains this text")
    args = parser.parse_args()
    rows = []
    for model, sample, ids, experts, window, segment_tokens, timed in cases(args.qwen, args.granite):
        if args.only and args.only not in sample:
            continue
        ids = ids.cuda().contiguous()
        tokens, top_k = ids.shape
        g = torch.Generator(device="cuda").manual_seed(17)
        probs = torch.rand(ids.shape, device="cuda", generator=g).half()
        source = torch.randn(ids.numel(), args.hidden, device="cuda", dtype=torch.float16, generator=g)
        expected = stable_maps(ids, experts)
        reference = combine(source, expected[2], probs, token_tiles=True)
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")

        prepares, selects, ranks, combines, sizes, exact = {}, {}, {}, {}, {}, {}
        prepares["segmented"] = partial(seg.prepare, ids, experts, window_tokens=window, segment_tokens=segment_tokens)
        route = prepares["segmented"]()
        sizes["segmented"] = seg.resident_bytes(route)
        selects["segmented"] = partial(seg.expand, ids, route, out, expert_order=True)
        ranks["segmented"] = partial(seg.expand, ids, route, out, expert_order=False)
        combines["segmented"] = partial(seg.combine, source, ids, probs, route)
        exact["segmented"] = dict(
            offsets=torch.equal(route.offsets, expected[0]),
            fc1=torch.equal(selects["segmented"](), expected[1]),
            rank=torch.equal(ranks["segmented"](), expected[2]),
            combine=torch.equal(combines["segmented"]().view(torch.int16), reference.view(torch.int16)))
        segments = 1 if route.bases is None else route.bases.shape[0] + 1
        if timed and seg.default_window(top_k) != window:  # the window chosen from top-k alone
            auto = seg.prepare(ids, experts, window_tokens=None, segment_tokens=segment_tokens)
            name = f"segmented_auto_w{auto.window_tokens}"
            prepares[name] = partial(seg.prepare, ids, experts, window_tokens=None, segment_tokens=segment_tokens)
            sizes[name] = seg.resident_bytes(auto)
            selects[name] = partial(seg.expand, ids, auto, out, expert_order=True)
            ranks[name] = partial(seg.expand, ids, auto, out, expert_order=False)
            combines[name] = partial(seg.combine, source, ids, probs, auto)
            exact[name] = dict(offsets=torch.equal(auto.offsets, expected[0]),
                               fc1=torch.equal(selects[name](), expected[1]),
                               rank=torch.equal(ranks[name](), expected[2]),
                               combine=torch.equal(combines[name]().view(torch.int16), reference.view(torch.int16)))
        if tokens <= 65536 and window in (32, 64, 128, 256, 512):
            plain = prepare_checkpoints(ids, experts, window_tokens=window)
            prepares["checkpoint_plain"] = partial(prepare_checkpoints, ids, experts, window_tokens=window)
            sizes["checkpoint_plain"] = plain.offsets.nbytes + plain.checkpoints.nbytes
            selects["checkpoint_plain"] = partial(expand_checkpoints, ids, plain, out, expert_order=True, tile_tokens="auto")
            ranks["checkpoint_plain"] = partial(expand_checkpoints, ids, plain, out, expert_order=False, tile_tokens="auto")
            combines["checkpoint_plain"] = partial(combine_checkpoints, source, ids, probs, plain)
            exact["checkpoint_plain"] = dict(
                offsets=torch.equal(plain.offsets, expected[0]),
                fc1=torch.equal(selects["checkpoint_plain"](), expected[1]),
                rank=torch.equal(ranks["checkpoint_plain"](), expected[2]),
                combine=torch.equal(combines["checkpoint_plain"]().view(torch.int16), reference.view(torch.int16)))
            if segments == 1:  # one segment stores exactly the plain route
                exact["segmented"]["same_as_plain"] = torch.equal(route.checkpoints, plain.checkpoints)
        if timed and tokens > 65536 and window in (32, 64, 128, 256, 512):
            # Two simpler ways past 65,536 tokens: int32 running counts, with borrowed or bit-packed IDs.
            wide = seg.prepare(ids, experts, window_tokens=window, wide=True)
            words, packed = packed_checkpoint_route.prepare_packed_checkpoints(ids, experts, window_tokens=window)
            prepares["checkpoint_int32"] = partial(seg.prepare, ids, experts, window_tokens=window, wide=True)
            prepares["packed_ids_int32"] = partial(packed_checkpoint_route.prepare_packed_checkpoints, ids, experts,
                                                   window_tokens=window)
            sizes["checkpoint_int32"] = seg.resident_bytes(wide)
            sizes["packed_ids_int32"] = packed_checkpoint_route.resident_bytes(words, packed)
            selects["checkpoint_int32"] = partial(seg.expand, ids, wide, out, expert_order=True)
            ranks["checkpoint_int32"] = partial(seg.expand, ids, wide, out, expert_order=False)
            combines["checkpoint_int32"] = partial(seg.combine, source, ids, probs, wide)
            selects["packed_ids_int32"] = partial(packed_checkpoint_route.expand_packed, words, packed, out, tokens,
                                                  top_k, expert_order=True)
            ranks["packed_ids_int32"] = partial(packed_checkpoint_route.expand_packed, words, packed, out, tokens,
                                                top_k, expert_order=False)
            combines["packed_ids_int32"] = partial(packed_checkpoint_route.combine_packed, source, words, probs, packed)
            for name in ("checkpoint_int32", "packed_ids_int32"):
                exact[name] = dict(fc1=torch.equal(selects[name](), expected[1]),
                                   rank=torch.equal(ranks[name](), expected[2]),
                                   combine=torch.equal(combines[name]().view(torch.int16), reference.view(torch.int16)))
            exact["checkpoint_int32"]["offsets"] = torch.equal(wide.offsets, expected[0])
            exact["packed_ids_int32"]["offsets"] = torch.equal(packed.offsets, expected[0])
        unsupported = {}
        if timed:
            controls = preparations(ids, experts, (window,))
            narrow = ids.to(torch.uint8)
            for name in ("mixed_arrays", "sampled_bidir", "cutoff_rounded", "cutoff_ef16"):
                try:
                    control = controls[name]()
                    select, rank = maps(narrow if name == "sampled_bidir" else ids, control)
                    if name == "mixed_arrays":
                        merge = partial(combine, source, control.inverse, probs, token_tiles=True)
                    elif name == "sampled_bidir":
                        merge = partial(combine_bitmap, source, narrow, probs, control)
                    else:
                        merge = partial(combine_bitmap, source, ids if control.uses_router_ids else None, probs,
                                        control, schedule="parallel_ranks")
                    checks = dict(offsets=True, fc1=torch.equal(select().int(), expected[1]),
                                  rank=torch.equal(rank().int(), expected[2]),
                                  combine=torch.equal(merge().view(torch.int16), reference.view(torch.int16)))
                    if not all(checks.values()):
                        raise ValueError("inexact: " + ",".join(k for k, v in checks.items() if not v))
                except Exception as error:  # the control does not handle this size
                    unsupported[name] = f"{type(error).__name__}: {str(error)[:80]}"
                    torch.cuda.synchronize()
                    continue
                prepares[name], selects[name], ranks[name], combines[name] = controls[name], select, rank, merge
                sizes[name] = route_bytes(control) + (narrow.nbytes if name == "sampled_bidir" else 0)
                exact[name] = checks
            for stage in (prepares, selects, ranks, combines):
                stage["mixed_arrays#control"] = stage["mixed_arrays"]
            sizes["mixed_arrays#control"], exact["mixed_arrays#control"] = sizes["mixed_arrays"], exact["mixed_arrays"]
            start = telemetry()
            timing = {stage: paired(calls, args.rounds, args.repeats, seed)
                      for seed, (stage, calls) in enumerate((("prepare", prepares), ("select", selects),
                                                             ("rank", ranks), ("combine", combines)))}
            end = telemetry()
        for name in prepares:
            row = dict(model=model, sample=sample, tokens=tokens, experts=experts, top_k=top_k, window=window,
                       segment_tokens=segment_tokens, segments=segments, method=name,
                       all_equal=all(exact[name].values()), resident_bytes=sizes[name],
                       # IDs the route still needs from the router, as UInt8 (0 if it holds or replaces them)
                       borrowed_id_bytes=0 if name.startswith(("mixed", "packed")) else ids.numel(),
                       prepare_peak_bytes=peak_bytes(prepares[name]))
            for stage in ("prepare", "select", "rank", "combine"):
                values = timing[stage][name] if timed else ("",) * 4
                row.update({f"{stage}_us": values[0], f"{stage}_ratio": values[1], f"{stage}_q1": values[2],
                            f"{stage}_q3": values[3]})
            row.update(gpu_start=start if timed else "", gpu_end=end if timed else "", note="")
            rows.append(row)
            print(row, flush=True)
        for name, why in unsupported.items():
            row = dict.fromkeys(rows[-1], "")
            row.update(model=model, sample=sample, tokens=tokens, experts=experts, top_k=top_k, window=window,
                       method=name, all_equal="unsupported", note=why)
            rows.append(row)
            print(row, flush=True)
        del source, reference, probs, prepares, selects, ranks, combines
        torch.cuda.empty_cache()
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(r["all_equal"] is False for r in rows))


if __name__ == "__main__":
    main()
