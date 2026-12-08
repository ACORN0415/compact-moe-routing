"""Whole MoE layer at large batches: stored mixed arrays against segmented checkpoints.

Both sides use the same tuned kernels (grouped GEMMs with gathered inputs,
fused combine), so this isolates what the route format costs or saves in a
layer once the batch is large enough for the sort to matter. Real Granite
expert weights (three layers) and real Granite routes concatenated across
layers; the layer inputs are random because no capture of that size exists.
Outputs must be bitwise equal.
"""

import argparse
import csv
from pathlib import Path

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route import segmented_checkpoint_route as seg
from experiments.compact_moe_route.bench_segmented_checkpoints import paired, telemetry
from experiments.compact_moe_route.id_entropy import load_granite
from moe_forward import combine, prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True, help="routes from capture.py")
    parser.add_argument("--weights", type=Path, required=True, help="dump of dump_real_layers.py")
    parser.add_argument("--tokens", type=int, nargs="+", default=[16384, 65536, 98304])
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    stream = torch.cat([ids for _, _, _, ids, _ in load_granite(args.granite)]).contiguous()
    layers = {item["sample"]: item for item in torch.load(args.weights, map_location="cpu")
              if item["sample"].startswith("development")}
    rows = []
    for sample, item in layers.items():
        gate_up, down = item["gate_up"].cuda(), item["down"].cuda()
        experts = gate_up.shape[0]
        for tokens in args.tokens:
            ids = stream[:tokens].contiguous().cuda()
            g = torch.Generator(device="cuda").manual_seed(tokens)
            a = torch.randn(tokens, gate_up.shape[1], device="cuda", dtype=torch.float16, generator=g)
            probs = torch.rand(ids.shape, device="cuda", generator=g).half()
            probs /= probs.float().sum(1, keepdim=True).half()
            fc1 = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
            plain = torch.empty(ids.numel(), down.shape[2], device="cuda", dtype=torch.float16)

            def experts_out(offsets, token_ids):
                activated = grouped_gemm_direct(a, gate_up, offsets, token_ids=token_ids, swiglu=True)
                return grouped_gemm_direct(activated, down, offsets)

            def mixed(gemm=True):
                route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
                source = experts_out(route.offsets, route.tokens) if gemm else plain
                return combine(source, route.inverse, probs, token_tiles=True)

            def segmented(gemm=True):
                route = seg.prepare(ids, experts, window_tokens=None)
                seg.expand(ids, route, fc1, expert_order=True)
                source = experts_out(route.offsets, fc1) if gemm else plain
                return seg.combine(source, ids, probs, route)

            calls = {"mixed_arrays": mixed, "mixed_arrays#control": mixed, "segmented": segmented}
            try:
                reference = mixed()
                equal = bool(torch.equal(segmented().view(torch.int16), reference.view(torch.int16)))
                del reference
                start = telemetry()
                whole = paired(calls, args.rounds, 2, 5)
                route_only = paired({name: (lambda call=call: call(False)) for name, call in calls.items()},
                                    args.rounds, 2, 7)
                end = telemetry()
            except torch.OutOfMemoryError as error:
                print(sample, tokens, "skipped:", str(error)[:60], flush=True)
                torch.cuda.empty_cache()
                continue
            mixed_bytes = sum(t.nbytes for t in prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
                              if isinstance(t, torch.Tensor))
            sizes = {"mixed_arrays": mixed_bytes, "mixed_arrays#control": mixed_bytes,
                     "segmented": seg.resident_bytes(seg.prepare(ids, experts, window_tokens=None))}
            for name in calls:
                rows.append(dict(sample=sample, tokens=tokens, experts=experts, top_k=ids.shape[1],
                                 hidden=a.shape[1], method=name, bitwise_equal=equal, resident_bytes=sizes[name],
                                 layer_us=whole[name][0], layer_ratio=whole[name][1], layer_q1=whole[name][2],
                                 layer_q3=whole[name][3], route_us=route_only[name][0],
                                 route_ratio=route_only[name][1], route_q1=route_only[name][2],
                                 route_q3=route_only[name][3],
                                 route_share_of_layer=route_only[name][0] / whole[name][0],
                                 gpu_start=start, gpu_end=end))
                print(rows[-1], flush=True)
            del a, probs, fc1, plain
            torch.cuda.empty_cache()
        del gate_up, down
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(not r["bitwise_equal"] for r in rows))


if __name__ == "__main__":
    main()
