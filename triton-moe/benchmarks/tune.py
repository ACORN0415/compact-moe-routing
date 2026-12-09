"""Where does one experts layer spend its time, and do other kernel options run faster on this GPU?

    profile  every kernel call of a forward and a backward, timed alone on real
             layer inputs, next to the whole layer and transformers' grouped_mm
    sweep    one call site under a list of candidate options, in paired shuffled
             rounds; reports each candidate's time as a ratio to the current one

Inputs are the dumped real layers (Granite: 32 experts, hidden 1024; Qwen: 256
experts, hidden 2048). Times are medians over rounds; every round visits the
candidates in a fresh shuffled order and the first rounds are dropped. host_us
is the time until the calls returned, before the GPU finished them.

    python benchmarks/tune.py OUTPUT profile --real-granite G.pt --real-qwen Q.pt
    python benchmarks/tune.py OUTPUT sweep --site gemm_fused --grid BLOCK_M=32,64,128 BLOCK_K=32,64 ...
"""

import argparse
import csv
import itertools
import json
import random
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import torch

import triton_moe
from triton_moe import _kernels as K

GEMM_SITES = ("gemm_fused", "gemm_projected", "gemm_down", "gemm_grad_down", "gemm_grad_gate_up")
SITES = GEMM_SITES + ("weight_grad_down", "weight_grad_gate_up", "combine", "combine_ones", "combine_backward",
                      "swiglu", "swiglu_backward", "route")


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    compilers = subprocess.run(["pgrep", "-c", "cc1plus|nvcc"], capture_output=True, text=True).stdout.strip()
    return f"{out.replace(', ', '/')} compilers={compilers}"


def load_cases(args):
    """Yield (model, tokens, hidden, ids, probs, gate_up, down) with weights in transformers' (experts, out, in) layout."""
    sources = []
    if "granite" in args.models:
        items = torch.load(args.real_granite, map_location="cpu")
        sources.append(("granite", torch.cat([i["a"] for i in items[:3]]), torch.cat([i["ids"] for i in items[:3]]),
                        torch.cat([i["probs"] for i in items[:3]]), items[0]["gate_up"], items[0]["down"]))
    if "qwen" in args.models:
        qwen = torch.load(args.real_qwen, map_location="cpu")
        item = qwen["batches"][2]
        sources.append(("qwen", item["a"], item["ids"], item["probs"], qwen["gate_up"], qwen["down"]))
    for model, a, ids, probs, gate_up, down in sources:
        w1, w2 = (w.cuda().to(torch.bfloat16).transpose(1, 2).contiguous().requires_grad_() for w in (gate_up, down))
        for tokens in args.tokens:
            yield (model, tokens, a[:tokens].cuda().to(torch.bfloat16).requires_grad_(), ids[:tokens].cuda().long(),
                   probs[:tokens].cuda().to(torch.bfloat16).requires_grad_(), w1, w2)
        del w1, w2
        torch.cuda.empty_cache()


def site_calls(hidden, ids, probs, gate_up, down):
    """name -> function(tile) running that call site alone on this layer's real intermediates."""
    hidden, probs, gate_up, down = (t.detach() for t in (hidden, probs, gate_up, down))
    route = K.prepare_route(ids, gate_up.shape[0])
    up_view, down_view = gate_up.transpose(1, 2), down.transpose(1, 2)
    projected = K.grouped_gemm(hidden, up_view, route.offsets, token_ids=route.tokens)
    activated = K.swiglu_from_projected(projected)
    expert_output = K.grouped_gemm(activated, down_view, route.offsets)
    grad_output = torch.randn(hidden.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(0)).to(hidden.dtype)
    grad_expert, _ = K.combine_backward(grad_output, expert_output, route.inverse, probs)
    grad_activated = K.grouped_gemm(grad_expert, down, route.offsets)
    grad_projected = K.swiglu_backward(projected, grad_activated)
    grad_rows = K.grouped_gemm(grad_projected, gate_up, route.offsets)
    ones = torch.ones_like(probs)
    return dict(
        route=lambda tile=None: K.prepare_route(ids, gate_up.shape[0]),
        gemm_fused=lambda tile=None: K.grouped_gemm(hidden, up_view, route.offsets, token_ids=route.tokens, swiglu=True, tile=tile),
        gemm_projected=lambda tile=None: K.grouped_gemm(hidden, up_view, route.offsets, token_ids=route.tokens, tile=tile),
        gemm_down=lambda tile=None: K.grouped_gemm(activated, down_view, route.offsets, tile=tile),
        gemm_grad_down=lambda tile=None: K.grouped_gemm(grad_expert, down, route.offsets, tile=tile),
        gemm_grad_gate_up=lambda tile=None: K.grouped_gemm(grad_projected, gate_up, route.offsets, tile=tile),
        weight_grad_down=lambda tile=None: K.grouped_weight_grad(grad_expert, activated, route.offsets, tile=tile),
        weight_grad_gate_up=lambda tile=None: K.grouped_weight_grad(grad_projected, hidden, route.offsets, token_ids=route.tokens, tile=tile),
        combine=lambda tile=None: K.combine(expert_output, route.inverse, probs, tile=tile),
        combine_ones=lambda tile=None: K.combine(grad_rows, route.inverse, ones, tile=tile),
        combine_backward=lambda tile=None: K.combine_backward(grad_output, expert_output, route.inverse, probs, tile=tile),
        swiglu=lambda tile=None: K.swiglu_from_projected(projected, tile=tile),
        swiglu_backward=lambda tile=None: K.swiglu_backward(projected, grad_activated, tile=tile),
    )


def grouped_mm_module(gate_up, down):
    from transformers.integrations import moe as hf_moe

    module = types.SimpleNamespace(
        num_experts=gate_up.shape[0], has_gate=True, has_bias=False, is_transposed=False, _is_expert_parallel=False,
        has_post_expert_norm=False, gate_up_proj=gate_up, down_proj=down, act_fn=torch.nn.functional.silu)
    module._apply_gate = lambda x: hf_moe._default_apply_gate(module, x)
    return lambda hidden, ids, probs: hf_moe.grouped_mm_experts_forward(module, hidden, ids, probs)


def layer_calls(hidden, ids, probs, gate_up, down):
    """Whole-layer forward (no graph) and training step (forward + backward to every leaf), package and grouped_mm."""
    baseline = grouped_mm_module(gate_up, down)
    leaves = (hidden, probs, gate_up, down)
    target = torch.randn(hidden.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(0)).to(hidden.dtype)

    def forward(function):
        with torch.no_grad():
            return function()

    def step(function):
        for leaf in leaves:
            leaf.grad = None
        (function() * target).sum().backward()

    package = lambda keep="output": triton_moe.experts_forward(hidden, gate_up, down, ids, probs, keep=keep)  # noqa: E731
    return {
        "layer_forward": lambda: forward(package),
        "layer_forward_grouped_mm": lambda: forward(lambda: baseline(hidden, ids, probs)),
        "layer_step": lambda: step(package),
        "layer_step_none": lambda: step(lambda: package("none")),
        "layer_step_projected": lambda: step(lambda: package("projected")),
        "layer_step_grouped_mm": lambda: step(lambda: baseline(hidden, ids, probs)),
    }


def paired(runs, rounds, repeats, drop=3):
    """runs: name -> callable. Per-round microseconds per call (total, host) in shuffled order; the first drop rounds are discarded."""
    total = {name: [] for name in runs}
    host = {name: [] for name in runs}
    order = list(runs)
    rng = random.Random(11)
    for index in range(rounds + drop):
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for _ in range(repeats):
                runs[name]()
            returned = time.perf_counter()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if index >= drop:
                total[name].append((end - begin) / repeats * 1e6)
                host[name].append((returned - begin) / repeats * 1e6)
    return total, host


def quartiles(values):
    q = statistics.quantiles(values, n=4)
    return q[0], q[2]


def repeats_for(function, budget_us, low=2, high=200):
    function()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    once = (time.perf_counter() - begin) / 3 * 1e6
    return int(max(low, min(high, budget_us / max(once, 1.0))))


def profile(args):
    rows = []
    for model, tokens, hidden, ids, probs, gate_up, down in load_cases(args):
        runs = dict(site_calls(hidden, ids, probs, gate_up, down))
        runs.update(layer_calls(hidden, ids, probs, gate_up, down))
        for name in list(runs):  # compile and warm up, then give each call the same time budget
            runs[name]()
        counts = {name: repeats_for(function, args.budget_us) for name, function in runs.items()}
        timed = {name: (lambda f=function, n=counts[name]: [f() for _ in range(n)] and None) for name, function in runs.items()}
        start = telemetry()
        total, host = paired(timed, args.rounds, 1)
        end = telemetry()
        for name in runs:
            us = [t / counts[name] for t in total[name]]
            q1, q3 = quartiles(us)
            rows.append(dict(model=model, tokens=tokens, rows=ids.numel(), call=name, us=statistics.median(us), q1=q1, q3=q3,
                             host_us=statistics.median(host[name]) / counts[name], repeats=counts[name], gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
        del runs, timed
    return rows


def candidates(args):
    base = dict(K.tuning(torch.device("cuda", torch.cuda.current_device()))[args.site.replace("gemm_grad_down", "gemm_grad").replace(
        "gemm_grad_gate_up", "gemm_grad").replace("combine_ones", "combine").replace("swiglu_backward", "swiglu")])
    keys, values = [], []
    for item in args.grid:
        key, _, options = item.partition("=")
        keys.append(key)
        values.append([int(v) for v in options.split(",")])
    out = {"current": base}
    for combo in itertools.product(*values):
        tile = dict(base, **dict(zip(keys, combo)))
        if tile != base:
            out[" ".join(f"{k}={v}" for k, v in zip(keys, combo))] = tile
    return out


def sweep(args):
    tiles = candidates(args)
    rows = []
    for model, tokens, hidden, ids, probs, gate_up, down in load_cases(args):
        call = site_calls(hidden, ids, probs, gate_up, down)[args.site]
        reference = call(tiles["current"])
        reference = reference[0] if isinstance(reference, tuple) else reference
        runs, close = {}, {}
        for name, tile in tiles.items():
            try:
                result = call(tile)
                torch.cuda.synchronize()
            except Exception as error:  # a tile the compiler or the GPU rejects
                print(f"skip {name}: {type(error).__name__}: {str(error)[:120]}", flush=True)
                continue
            result = result[0] if isinstance(result, tuple) else result
            close[name] = float((result.float() - reference.float()).abs().max()) if torch.is_floating_point(result) else 0.0
            runs[name] = lambda tile=tile: call(tile)
        count = repeats_for(runs["current"], args.budget_us)
        start = telemetry()
        total, _ = paired(runs, args.rounds, count)
        end = telemetry()
        for name in runs:
            ratios = [a / b for a, b in zip(total[name], total["current"])]
            q1, q3 = quartiles(ratios)
            rows.append(dict(site=args.site, model=model, tokens=tokens, candidate=name, us=statistics.median(total[name]),
                             to_current=statistics.median(ratios), q1=q1, q3=q3, max_abs_difference=close[name],
                             options=json.dumps(tiles[name]), repeats=count, gpu_start=start, gpu_end=end))
        best = sorted((r for r in rows if r["model"] == model and r["tokens"] == tokens), key=lambda r: r["to_current"])[:6]
        for r in best:
            print(f"{model} {tokens} {args.site}: {r['candidate']:<60} {r['us']:9.1f} us  {r['to_current']:.3f} ({r['q1']:.3f}-{r['q3']:.3f})", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("part", choices=("profile", "sweep"))
    parser.add_argument("--real-granite", type=Path)
    parser.add_argument("--real-qwen", type=Path)
    parser.add_argument("--models", nargs="*", default=["granite", "qwen"])
    parser.add_argument("--tokens", type=int, nargs="*", default=[128, 512, 2048, 4096])
    parser.add_argument("--site", choices=SITES)
    parser.add_argument("--grid", nargs="*", default=[], help="KEY=v1,v2 ... ; the product is swept")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--budget-us", type=float, default=20000, help="time per candidate per round")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    rows = profile(args) if args.part == "profile" else sweep(args)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.part + (f"-{args.site}" if args.site else "") + (f"-{args.tag}" if args.tag else "")
    with (args.output / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(command=" ".join(sys.argv), torch=torch.__version__, triton=__import__("triton").__version__,
                    gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                    tuning=K.tuning(torch.device("cuda", torch.cuda.current_device())),
                    commit=subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip())
    (args.output / f"{stem}.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
