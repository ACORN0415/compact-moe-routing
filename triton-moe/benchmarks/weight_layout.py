"""Does the grouped GEMM read transformers' (experts, out, in) weights as fast as a copy in (experts, in, out)?

The research forward benchmark (bench_triton_model.py) copied each layer's
weights once into (experts, in, out) before timing; the package reads the
parameters in place through a transposed view, which training needs anyway.
This times both GEMMs of a layer on both layouts in paired shuffled rounds
(random weights and routes; the two layouts return the same bits).

    python benchmarks/weight_layout.py OUTPUT_DIR [--hidden 1024 --intermediate 512 --experts 32 --top-k 8]
"""

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from triton_moe import _kernels as K


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="*", default=[128, 512, 2048, 4096])
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    g = torch.Generator().manual_seed(0)
    gate_up = (torch.randn(args.experts, 2 * args.intermediate, args.hidden, generator=g) / args.hidden**0.5).cuda().bfloat16()
    down = (torch.randn(args.experts, args.hidden, args.intermediate, generator=g) / args.intermediate**0.5).cuda().bfloat16()
    weights = {"view": (gate_up.transpose(1, 2), down.transpose(1, 2))}
    weights["copy"] = tuple(w.contiguous() for w in weights["view"])
    rows = []
    for tokens in args.tokens:
        hidden = torch.randn(tokens, args.hidden, generator=g).cuda().bfloat16()
        ids = torch.rand(tokens, args.experts, generator=g).topk(args.top_k, dim=1).indices.cuda()
        route = K.prepare_route(ids, args.experts)
        activated = K.grouped_gemm(hidden, weights["view"][0], route.offsets, token_ids=route.tokens, swiglu=True)
        runs = {}
        for layout, (first, second) in weights.items():
            runs["first", layout] = lambda first=first: K.grouped_gemm(hidden, first, route.offsets, token_ids=route.tokens, swiglu=True)
            runs["second", layout] = lambda second=second: K.grouped_gemm(activated, second, route.offsets)
        same = all(torch.equal(runs[stage, "view"](), runs[stage, "copy"]()) for stage in ("first", "second"))
        samples = {name: [] for name in runs}
        order = list(runs)
        rng = random.Random(11)
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                torch.cuda.synchronize()
                begin = time.perf_counter()
                for _ in range(args.repeats):
                    runs[name]()
                torch.cuda.synchronize()
                samples[name].append((time.perf_counter() - begin) / args.repeats * 1e6)
        for stage in ("first", "second"):
            ratios = [a / b for a, b in zip(samples[stage, "view"], samples[stage, "copy"])]
            q = statistics.quantiles(ratios, n=4)
            rows.append(dict(tokens=tokens, rows=tokens * args.top_k, gemm=stage, same_bits=same,
                             view_us=statistics.median(samples[stage, "view"]), copy_us=statistics.median(samples[stage, "copy"]),
                             view_to_copy=statistics.median(ratios), q1=q[0], q3=q[2]))
            print(rows[-1], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "weight-layout.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = dict(vars(args), output=str(args.output), command=" ".join(sys.argv), torch=torch.__version__, gpu=torch.cuda.get_device_name())
    (args.output / "weight-layout.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
