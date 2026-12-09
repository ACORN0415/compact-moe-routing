"""Is the package as fast as the research layer it was extracted from, and does it return the same bits?

Runs the research implementation (experiments/compact_moe_route/triton_train_layer.py
and the forward of bench_triton_model.py) and triton_moe in one process, in
paired shuffled rounds, and reports the package's time as a ratio to the
research code's. transformers' grouped_mm is timed in the same rounds so the
ratios can be placed next to the recorded benchmarks. Absolute times on a
desktop GPU move with whatever else uses it; the paired ratio is the result.

    --part model-train    Granite training step (forward, loss, backward), every keep mode
    --part model-forward  Granite forward under inference_mode
    --part layer          one experts layer on dumped real weights, forward plus backward

Run from a checkout of the repository; results go to OUTPUT/<part>.csv with
the settings in OUTPUT/<part>.json.
"""

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from transformers.integrations import moe as hf_moe  # noqa: E402

import triton_moe  # noqa: E402
import triton_moe.hf  # noqa: E402
from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct  # noqa: E402
from experiments.compact_moe_route import triton_train_layer as research  # noqa: E402
from moe_forward import combine, prepare_route  # noqa: E402

KEEPS = triton_moe.KEEP_MODES


def telemetry():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    compilers = subprocess.run(["pgrep", "-c", "cc1plus|nvcc"], capture_output=True, text=True).stdout.strip()
    return f"{out.replace(', ', '/')} compilers={compilers}"


def research_forward(self, hidden_states, top_k_index, top_k_weights):
    """bench_triton_model.py's triton_mixed: weights copied once into (experts, in, out) layout."""
    if not hasattr(self, "_triton_gate_up"):
        self._triton_gate_up = self.gate_up_proj.detach().transpose(1, 2).contiguous()
        self._triton_down = self.down_proj.detach().transpose(1, 2).contiguous()
    route = prepare_route(top_k_index.int(), self.num_experts, kernel_sort=True, index_layout="mixed")
    activated = grouped_gemm_direct(hidden_states, self._triton_gate_up, route.offsets, token_ids=route.tokens, swiglu=True)
    return combine(grouped_gemm_direct(activated, self._triton_down, route.offsets), route.inverse, top_k_weights, token_tiles=True)


def research_train(keep):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return research.FusedExperts.apply(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights, keep)
    return forward


def paired(runs, rounds, repeats):
    """runs: name -> callable. Returns name -> list of per-round milliseconds, every round in a fresh shuffled order."""
    samples = {name: [] for name in runs}
    order = list(runs)
    rng = random.Random(11)
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for _ in range(repeats):
                runs[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - begin) / repeats * 1e3)
    return samples


def summary(samples, name, base):
    ratios = [a / b for a, b in zip(samples[name], samples[base])]
    q = statistics.quantiles(ratios, n=4)
    return dict(ms=statistics.median(samples[name]), ratio=statistics.median(ratios), q1=q[0], q3=q[2])


def same_bits(a, b):
    """One character per compared tensor, 1 for bitwise equal. In the model parts the tensors are the

    loss (or the logits) and then, for a training step, the gate/up and down gradients of the first,
    middle and last layer. Gradients below the last layer come through the backward of the layers
    above them, which did not repeat its own bits in this model whatever the experts were (grouped_mm
    included), so only the leading and the last two characters can be expected to be 1.
    """
    return "".join(str(int(torch.equal(x, y))) for x, y in zip(a, b))


def model_parts(args, train):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model.train() if train else model.eval()
    stream = torch.load(args.tokens).cuda()
    if train:
        for keep in KEEPS:
            hf_moe.ALL_EXPERTS_FUNCTIONS.register(f"research_{keep}", research_train(keep))
            triton_moe.hf.register(f"package_{keep}", keep=keep)
        pairs = [(f"research_{keep}", f"package_{keep}") for keep in KEEPS]
    else:
        hf_moe.ALL_EXPERTS_FUNCTIONS.register("research_forward", research_forward)
        triton_moe.hf.register("package_forward")
        pairs = [("research_forward", "package_forward")]
    layers = model.model.layers
    probes = [layers[index].block_sparse_moe.experts for index in (0, len(layers) // 2, len(layers) - 1)]

    def step(ids):
        if not train:
            with torch.inference_mode():
                return [model(ids, use_cache=False).logits]
        model.zero_grad(set_to_none=False)
        loss = model(ids, labels=ids, use_cache=False).loss
        loss.backward()
        return [loss.detach()] + [p.grad.clone() for e in probes for p in (e.gate_up_proj, e.down_proj)]

    if train:
        step(stream[:64].view(1, 64))
    rows = []
    for shape in args.shapes:
        batch, length = map(int, shape.split("x"))
        ids = stream[: batch * length].view(batch, length)
        names = ["grouped_mm"] + [name for pair in pairs for name in pair]
        facts, again = {}, {}
        for name in names:
            model.set_experts_implementation(name)
            step(ids)
            facts[name] = step(ids)
        for name in names:  # a second pass: does an implementation repeat its own bits inside this model?
            model.set_experts_implementation(name)
            again[name] = step(ids)

        def runner(name):
            def run():
                model.set_experts_implementation(name)
                step(ids)
            return run

        start = telemetry()
        samples = paired({name: runner(name) for name in names}, args.rounds, args.repeats)
        end = telemetry()
        for old, new in pairs:
            rows.append(dict(part="model-train" if train else "model-forward", case=shape, research=old, package=new,
                             same_bits=same_bits(facts[old], facts[new]),
                             research_repeats_itself=same_bits(facts[old], again[old]), package_repeats_itself=same_bits(facts[new], again[new]),
                             grouped_mm_repeats_itself=same_bits(facts["grouped_mm"], again["grouped_mm"]),
                             research_ms=statistics.median(samples[old]), package_ms=statistics.median(samples[new]),
                             **{f"package_to_research_{k}": v for k, v in summary(samples, new, old).items() if k != "ms"},
                             grouped_mm_ms=statistics.median(samples["grouped_mm"]),
                             research_to_grouped_mm=summary(samples, old, "grouped_mm")["ratio"],
                             package_to_grouped_mm=summary(samples, new, "grouped_mm")["ratio"],
                             gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
    return rows


def layer_part(args):
    rows = []
    dumps = []
    if "granite" in args.models:
        for item in torch.load(args.real_granite, map_location="cpu")[:args.samples]:
            dumps.append((item["model"], item["sample"], item["a"], item["ids"], item["probs"], item["gate_up"], item["down"]))
    if "qwen36" in args.models:
        qwen = torch.load(args.real_qwen, map_location="cpu")
        for item in qwen["batches"][:args.samples]:
            dumps.append((item["model"], item["sample"], item["a"], item["ids"], item["probs"], qwen["gate_up"], qwen["down"]))
    cached = (None, None)
    for model, sample, a, ids, probs, gate_up, down in dumps:
        if cached[0] is not gate_up:  # dumps are (experts, in, out) float16
            del cached
            torch.cuda.empty_cache()
            cached = (gate_up, [w.cuda().to(torch.bfloat16).transpose(1, 2).contiguous().requires_grad_() for w in (gate_up, down)])
        w1, w2 = cached[1]
        for tokens in args.tokens_per_layer:
            hidden = a[:tokens].cuda().to(torch.bfloat16).requires_grad_()
            index = ids[:tokens].cuda().long()
            weight = probs[:tokens].cuda().to(torch.bfloat16).requires_grad_()
            target = torch.randn(tokens, hidden.shape[1], device="cuda", generator=torch.Generator("cuda").manual_seed(0)).to(torch.bfloat16)
            leaves = (hidden, weight, w1, w2)

            def step(function):
                for leaf in leaves:
                    leaf.grad = None
                out = function()
                (out * target).sum().backward()
                return [out.detach()] + [leaf.grad for leaf in leaves]

            runs = {}
            for keep in KEEPS:
                runs[f"research_{keep}"] = lambda keep=keep: step(lambda: research.FusedExperts.apply(hidden, w1, w2, index, weight, keep))
                runs[f"package_{keep}"] = lambda keep=keep: step(lambda: triton_moe.experts_forward(hidden, w1, w2, index, weight, keep=keep))
            bits = {}
            for keep in KEEPS:
                runs[f"research_{keep}"](), runs[f"package_{keep}"]()
                bits[keep] = same_bits([t.clone() for t in runs[f"research_{keep}"]()], runs[f"package_{keep}"]())
            start = telemetry()
            samples = paired(runs, args.rounds, args.repeats)
            end = telemetry()
            for keep in KEEPS:
                old, new = f"research_{keep}", f"package_{keep}"
                rows.append(dict(part="layer", case=f"{model} sample {sample} {tokens} tokens {w1.shape[0]} experts", research=old, package=new,
                                 same_bits=bits[keep], research_ms=statistics.median(samples[old]), package_ms=statistics.median(samples[new]),
                                 **{f"package_to_research_{k}": v for k, v in summary(samples, new, old).items() if k != "ms"},
                                 gpu_start=start, gpu_end=end))
                print(rows[-1], flush=True)
            del hidden, index, weight, target, leaves, runs
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="directory for <part>.csv and <part>.json")
    parser.add_argument("--part", choices=("model-train", "model-forward", "layer"), required=True)
    parser.add_argument("--model", type=Path, help="Granite checkpoint directory")
    parser.add_argument("--tokens", type=Path, help="1-D tensor of token IDs")
    parser.add_argument("--shapes", nargs="*", default=["1x512"])
    parser.add_argument("--real-granite", type=Path)
    parser.add_argument("--real-qwen", type=Path)
    parser.add_argument("--models", nargs="*", default=["granite"])
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--tokens-per-layer", type=int, nargs="*", default=[512, 2048])
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rows = layer_part(args) if args.part == "layer" else model_parts(args, args.part == "model-train")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.part}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(command=" ".join(sys.argv), torch=torch.__version__, triton=__import__("triton").__version__,
                    gpu=torch.cuda.get_device_name(), triton_moe=triton_moe.__version__,
                    commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    (args.output / f"{args.part}.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
