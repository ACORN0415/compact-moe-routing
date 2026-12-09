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
import gc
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


def host_speed():
    """Milliseconds for a fixed pure-Python loop: the host's speed at this moment (the CPU clock is not constant on a desktop)."""
    begin = time.perf_counter()
    total = 0
    for i in range(200000):
        total += i
    return (time.perf_counter() - begin) * 1e3


class HostGate:
    """Keeps samples off a slow host.

    On the machine this was written on (i9-13900K, intel_pstate powersave) a
    process that mostly waits for the GPU is clocked down to 800 MHz, a 7x
    slower host. Host-bound calls (kernel launches, all of grouped_mm) then
    take several times longer while GPU time does not change, so ratios move
    with the clock. before() runs a short pure-Python probe before every
    sample, which by itself keeps the clock up; when the probe is slow anyway
    it lets the machine rest until it is fast again and reports the pause, so
    the caller can discard the first call after it.
    """

    def __init__(self, slow=1.5, rest=3.0, limit=240.0):
        self.fast = min(host_speed() for _ in range(5))
        self.slow, self.rest, self.limit = slow, rest, limit
        self.pauses, self.paused_seconds, self.gave_up = 0, 0.0, 0

    def is_slow(self):
        return min(host_speed() for _ in range(3)) > self.slow * self.fast

    def before(self):
        """True if the host had to rest (the next call should be thrown away)."""
        if not self.is_slow():
            return False
        torch.cuda.synchronize()
        begin = time.perf_counter()
        while time.perf_counter() - begin < self.limit:
            time.sleep(self.rest)
            if not self.is_slow():
                break
        else:
            self.gave_up += 1
        self.pauses += 1
        self.paused_seconds += time.perf_counter() - begin
        return True

    def report(self):
        return f"host_fast_loop={self.fast:.1f}ms pauses={self.pauses} paused={self.paused_seconds:.0f}s gave_up={self.gave_up}"


GATE = None


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    compilers = subprocess.run(["pgrep", "-c", "cc1plus|nvcc"], capture_output=True, text=True).stdout.strip()
    cpu = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[36])
    frequency = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    mhz = int(frequency.read_text()) // 1000 if frequency.exists() else 0
    return f"{out.replace(', ', '/')} compilers={compilers} cpu{cpu}@{mhz}MHz loop={host_speed():.1f}ms"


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


class Cycle:
    """Hands out a layer's weights from several copies in turn.

    The RTX 4090 has a 72 MB L2 cache and a Granite layer's gate/up weights
    are 64 MB: a call repeated on the same weights reads them from the cache
    and runs up to 2.5 times faster than the same call inside a model, where
    every layer brings its own weights. Cycling through copies keeps the
    weights as cold as they are there.
    """

    def __init__(self, weight, copies):
        self.items = [weight] + [weight.detach().clone() for _ in range(copies - 1)]
        self.views = [w.transpose(1, 2) for w in self.items]
        self.index = 0

    def next(self, view=False):
        self.index = (self.index + 1) % len(self.items)
        return (self.views if view else self.items)[self.index]


def site_calls(hidden, ids, probs, gate_up, down, copies=1):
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
    w1, w2 = Cycle(gate_up, copies), Cycle(down, copies)
    calls = dict(
        route=lambda tile=None: K.prepare_route(ids, gate_up.shape[0], tile=tile),
        gemm_fused=lambda tile=None: K.grouped_gemm(hidden, w1.next(True), route.offsets, token_ids=route.tokens, swiglu=True, tile=tile),
        gemm_projected=lambda tile=None: K.grouped_gemm(hidden, w1.next(True), route.offsets, token_ids=route.tokens, tile=tile),
        gemm_down=lambda tile=None: K.grouped_gemm(activated, w2.next(True), route.offsets, tile=tile),
        gemm_grad_down=lambda tile=None: K.grouped_gemm(grad_expert, w2.next(), route.offsets, tile=tile),
        gemm_grad_gate_up=lambda tile=None: K.grouped_gemm(grad_projected, w1.next(), route.offsets, tile=tile),
        weight_grad_down=lambda tile=None: K.grouped_weight_grad(grad_expert, activated, route.offsets, tile=tile),
        weight_grad_gate_up=lambda tile=None: K.grouped_weight_grad(grad_projected, hidden, route.offsets, token_ids=route.tokens, tile=tile),
        combine=lambda tile=None: K.combine(expert_output, route.inverse, probs, tile=tile),
        combine_ones=lambda tile=None: K.combine(grad_rows, route.inverse, ones, tile=tile),
        combine_backward=lambda tile=None: K.combine_backward(grad_output, expert_output, route.inverse, probs, tile=tile),
        swiglu=lambda tile=None: K.swiglu_from_projected(projected, tile=tile),
        swiglu_backward=lambda tile=None: K.swiglu_backward(projected, grad_activated, tile=tile),
    )
    sites = K.tuning(hidden.device)
    renamed = dict(combine_ones="combine", swiglu_backward="swiglu")
    # Without a tile every call uses its own site's options, as the layer does.
    return {name: (lambda tile=None, call=call, own=sites[renamed.get(name, name)]: call(tile or own)) for name, call in calls.items()}


def grouped_mm_module(gate_up, down):
    from transformers.integrations import moe as hf_moe

    module = types.SimpleNamespace(
        num_experts=gate_up.shape[0], has_gate=True, has_bias=False, is_transposed=False, _is_expert_parallel=False,
        has_post_expert_norm=False, gate_up_proj=gate_up, down_proj=down, act_fn=torch.nn.functional.silu)
    module._apply_gate = lambda x: hf_moe._default_apply_gate(module, x)
    return lambda hidden, ids, probs: hf_moe.grouped_mm_experts_forward(module, hidden, ids, probs)


def layer_calls(hidden, ids, probs, gate_up, down, copies=1, variants=None):
    """Whole-layer forward (no graph) and training step (forward + backward to every leaf), package and grouped_mm."""
    layers = [(gate_up, down)] + [(gate_up.detach().clone().requires_grad_(), down.detach().clone().requires_grad_())
                                  for _ in range(copies - 1)]
    baselines = [grouped_mm_module(*weights) for weights in layers]
    target = torch.randn(hidden.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(0)).to(hidden.dtype)
    turn = [0]

    def use(options):
        if options is not None:
            K._tuning_cache[hidden.device.index] = options

    def forward(baseline, options=None):
        use(options)
        turn[0] = index = (turn[0] + 1) % copies
        with torch.no_grad():
            if baseline:
                return baselines[index](hidden, ids, probs)
            return triton_moe.experts_forward(hidden, *layers[index], ids, probs)

    def step(keep, options=None):
        use(options)
        turn[0] = index = (turn[0] + 1) % copies
        leaves = (hidden, probs, *layers[index])
        for leaf in leaves:
            leaf.grad = None
        out = baselines[index](hidden, ids, probs) if keep is None else triton_moe.experts_forward(hidden, *layers[index], ids, probs, keep=keep)
        (out * target).sum().backward()

    if variants:  # the same layer under several option sets, to compare them in one process
        runs = {"layer_forward_grouped_mm": lambda: forward(True), "layer_step_grouped_mm": lambda: step(None)}
        for name, options in variants.items():
            runs[f"layer_forward@{name}"] = lambda options=options: forward(False, options)
            for keep in ("output", "none", "projected"):
                runs[f"layer_step_{keep}@{name}"] = lambda keep=keep, options=options: step(keep, options)
        return runs
    return {
        "layer_forward": lambda: forward(False),
        "layer_forward_grouped_mm": lambda: forward(True),
        "layer_step": lambda: step("output"),
        "layer_step_none": lambda: step("none"),
        "layer_step_projected": lambda: step("projected"),
        "layer_step_grouped_mm": lambda: step(None),
    }


def paired(runs, rounds, repeats, drop=3):
    """runs: name -> callable; repeats: calls per sample, one number or name -> number.

    Per-round microseconds per call (total, host) in shuffled order; the first drop rounds are discarded.
    """
    if not isinstance(repeats, dict):
        repeats = dict.fromkeys(runs, repeats)
    total = {name: [] for name in runs}
    host = {name: [] for name in runs}
    order = list(runs)
    rng = random.Random(11)
    for index in range(rounds + drop):
        rng.shuffle(order)
        for name in order:
            if GATE is not None and GATE.before():
                runs[name]()  # the first call after a rest is not a sample
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for _ in range(repeats[name]):
                runs[name]()
            returned = time.perf_counter()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if index >= drop:
                total[name].append((end - begin) / repeats[name] * 1e6)
                host[name].append((returned - begin) / repeats[name] * 1e6)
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
        if args.variants:
            runs = layer_calls(hidden, ids, probs, gate_up, down, args.copies[model], args.variants)
        else:
            runs = dict(site_calls(hidden, ids, probs, gate_up, down, args.copies[model]))
            runs.update(layer_calls(hidden, ids, probs, gate_up, down, args.copies[model]))
        for name in list(runs):  # compile and warm up, then give each call the same time budget
            runs[name]()
        counts = {name: repeats_for(function, args.budget_us) for name, function in runs.items()}
        start = telemetry()
        total, host = paired(runs, args.rounds, counts)
        end = telemetry()
        for name in runs:
            q1, q3 = quartiles(total[name])
            rows.append(dict(model=model, tokens=tokens, rows=ids.numel(), call=name, us=statistics.median(total[name]), q1=q1, q3=q3,
                             host_us=statistics.median(host[name]), repeats=counts[name],
                             reserved_mb=torch.cuda.memory_reserved() >> 20, gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
        del runs
        hidden.grad = probs.grad = gate_up.grad = down.grad = None
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def candidates(args):
    site = dict(combine_ones="combine", swiglu_backward="swiglu").get(args.site, args.site)
    base = dict(K.tuning(torch.device("cuda", torch.cuda.current_device()))[site])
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
        call = site_calls(hidden, ids, probs, gate_up, down, args.copies[model])[args.site]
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
    parser.add_argument("--variants", nargs="*", default=[],
                        help='profile only: compare whole-layer times under "base", "device" or NAME=FILE.json ({site: options} over BASE_TUNING)')
    parser.add_argument("--weight-copies", type=int, default=4,
                        help="copies of Granite's weights to cycle through, so they are not read from the L2 cache (Qwen's exceed it)")
    parser.add_argument("--no-gate", action="store_true", help="do not pause while the host is throttled")
    args = parser.parse_args()
    args.copies = dict(granite=args.weight_copies, qwen=1)
    device = torch.device("cuda", torch.cuda.current_device())
    variants = {}
    for item in args.variants:
        name, _, path = item.partition("=")
        variants[name] = ({**K.BASE_TUNING, **json.loads(Path(path).read_text())} if path
                          else dict(K.BASE_TUNING) if name == "base" else dict(K.tuning(device)))
    args.variants = variants
    global GATE
    if not args.no_gate:
        GATE = HostGate()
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
                    host_gate=GATE.report() if GATE else "off", tuning=K.tuning(torch.device("cuda", torch.cuda.current_device())),
                    commit=subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip())
    (args.output / f"{stem}.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
