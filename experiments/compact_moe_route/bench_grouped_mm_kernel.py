"""One grouped GEMM call on this GPU: torch's grouped_mm, a loop of torch.mm, and the Triton kernel.

Sections 56 and 60 attribute most of the speed-up over transformers to the
grouped GEMM itself. This times the single call (plus padded_bmm, the stock
one-call alternative that pads every expert to the largest group), forward and (for the two
autograd-capable paths plus the Triton pair) the backward that produces both
the input and the weight gradient, on real Granite routes cut to the given
token counts. Weights are (experts, in, out) for torch and for the loop, and
the Triton forward reads the same tensor.
"""

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import torch

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.triton_train_layer import grouped_weight_grad


def loop_mm(rows, weight, ends):
    out = torch.empty(rows.shape[0], weight.shape[2], device=rows.device, dtype=rows.dtype)
    start = 0
    for expert, end in enumerate(ends):
        if end > start:
            torch.mm(rows[start:end], weight[expert], out=out[start:end])
        start = end
    return out


def padded_bmm(rows, weight, expert_of_row, offsets):
    """Stock one-call alternative: pad every expert to the largest group and use torch.bmm."""
    experts = weight.shape[0]
    starts = offsets - offsets.diff(prepend=offsets.new_zeros(1))
    rank = torch.arange(rows.shape[0], device=rows.device) - starts[expert_of_row]
    width = int((offsets.diff(prepend=offsets.new_zeros(1))).max())  # host sync, as a real implementation would pay
    padded = rows.new_zeros(experts, width, rows.shape[1])
    padded[expert_of_row, rank] = rows
    return torch.bmm(padded, weight)[expert_of_row, rank]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--route", type=Path, required=True, help="tensor of expert IDs (layers, tokens, top_k) or (tokens, top_k)")
    parser.add_argument("--tokens", type=int, nargs="*", default=[1, 16, 128, 512, 2048])
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--out", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    route = torch.load(args.route)
    route = route["expert_ids"] if isinstance(route, dict) and "expert_ids" in route else route
    route = route.reshape(-1, route.shape[-2], route.shape[-1])[0].cuda().long()
    torch.manual_seed(0)
    weight = (torch.randn(args.experts, args.hidden, args.out, device="cuda") / args.hidden**0.5).to(torch.bfloat16)
    weight_out_in = weight.transpose(1, 2).contiguous()
    rows_csv = []
    for tokens in args.tokens:
        ids = route[:tokens].reshape(-1).sort().values
        offsets = torch.searchsorted(ids, torch.arange(args.experts, device="cuda"), right=True).int()
        ends = offsets.tolist()
        rows = torch.randn(ids.numel(), args.hidden, device="cuda").to(torch.bfloat16)
        grad = torch.randn(ids.numel(), args.out, device="cuda").to(torch.bfloat16)

        def autograd_step(function):
            def run():
                x = rows.detach().requires_grad_()
                w = weight.detach().requires_grad_()
                return torch.autograd.grad(function(x, w), (x, w), grad)
            return run

        def triton_step():
            out = grouped_gemm_direct(rows, weight, offsets)
            return out, grouped_gemm_direct(grad, weight_out_in, offsets), grouped_weight_grad(grad, rows, offsets)

        methods = {
            "torch_grouped_mm forward": lambda: torch.nn.functional.grouped_mm(rows, weight, offs=offsets),
            "loop_mm forward": lambda: loop_mm(rows, weight, ends),
            "padded_bmm forward": lambda: padded_bmm(rows, weight, ids, offsets),
            "triton forward": lambda: grouped_gemm_direct(rows, weight, offsets),
            "torch_grouped_mm forward+backward": autograd_step(lambda x, w: torch.nn.functional.grouped_mm(x, w, offs=offsets)),
            "loop_mm forward+backward": autograd_step(lambda x, w: torch.cat(
                [x[a:b] @ w[e] for e, (a, b) in enumerate(zip([0] + ends[:-1], ends)) if b > a])),
            "padded_bmm forward+backward": autograd_step(lambda x, w: padded_bmm(x, w, ids, offsets)),
            "triton forward+backward": triton_step,
        }
        reference = methods["loop_mm forward"]().float()
        errors = {name: float((methods[name]().float() - reference).abs().max()) for name in methods if name.endswith(" forward")}
        samples = {name: [] for name in methods}
        order = list(methods)
        rng = random.Random(11)
        for name in order:
            methods[name]()
        for _ in range(args.rounds):
            rng.shuffle(order)
            for name in order:
                torch.cuda.synchronize()
                begin = time.perf_counter()
                for _ in range(args.repeats):
                    methods[name]()
                torch.cuda.synchronize()
                samples[name].append((time.perf_counter() - begin) / args.repeats * 1e6)
        for name in methods:
            kind = name.split(" ", 1)[1]
            ratios = [a / b for a, b in zip(samples[name], samples[f"torch_grouped_mm {kind}"])]
            rows_csv.append(dict(tokens=tokens, rows=ids.numel(), experts_hit=int((offsets.diff(prepend=offsets.new_zeros(1)) > 0).sum()),
                                 largest_group=int(offsets.diff(prepend=offsets.new_zeros(1)).max()),
                                 method=name.split(" ")[0], kind=kind, call_us=statistics.median(samples[name]),
                                 ratio_to_torch=statistics.median(ratios), q1=statistics.quantiles(ratios, n=4)[0],
                                 q3=statistics.quantiles(ratios, n=4)[2], max_abs_diff_to_loop=errors.get(name, ""),
                                 torch=torch.__version__, gpu=torch.cuda.get_device_name()))
            print(rows_csv[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        writer.writeheader()
        writer.writerows(rows_csv)


if __name__ == "__main__":
    main()
