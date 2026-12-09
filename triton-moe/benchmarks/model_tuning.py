"""Do other kernel options make the whole Granite model faster, not just one layer?

Times the model under transformers' grouped_mm, under the package with
BASE_TUNING (the RTX 3080 options) and under one or more candidate option
sets, in one process and in paired shuffled rounds:

    --part forward   model(ids) under inference_mode
    --part train     forward, loss and backward (keep as given)

A candidate is NAME=FILE.json holding {site: options} that replaces sites of
BASE_TUNING; "device" is what the package selects for this GPU by itself.
Every row gives the candidate's time as a ratio to grouped_mm and to "base"
with quartiles over the rounds, and whether its result has the bits of base.

    python benchmarks/model_tuning.py OUTPUT --part forward --model GRANITE --tokens TOKENS.pt \\
        --shapes 1x128 1x512 1x2048 8x512 --variants device
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune  # noqa: E402

import triton_moe  # noqa: E402
import triton_moe.hf  # noqa: E402
from triton_moe import _kernels as K  # noqa: E402


def register(name, options, keep):
    from transformers.integrations import moe as hf_moe

    inner = triton_moe.hf.make_experts_forward(keep)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        K._tuning_cache[hidden_states.device.index] = options  # backward of this step reads the same entry
        return inner(self, hidden_states, top_k_index, top_k_weights)

    hf_moe.ALL_EXPERTS_FUNCTIONS.register(name, forward)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--part", choices=("forward", "train"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--shapes", nargs="*", default=["1x128", "1x512", "1x2048", "8x512"])
    parser.add_argument("--variants", nargs="*", default=["device"], help='"device" or NAME=FILE.json')
    parser.add_argument("--keep", default=triton_moe.DEFAULT_KEEP, choices=triton_moe.KEEP_MODES)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-gate", action="store_true", help="do not probe the host before every sample")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    train = args.part == "train"
    model.train() if train else model.eval()
    stream = torch.load(args.tokens).cuda()
    device = torch.device("cuda", torch.cuda.current_device())
    options = {"base": dict(K.BASE_TUNING)}
    for item in args.variants:
        name, _, path = item.partition("=")
        options[name] = dict(K.tuning(device)) if not path else {**K.BASE_TUNING, **json.loads(Path(path).read_text())}
    for name, tiles in options.items():
        register(name, tiles, args.keep)
    names = ["grouped_mm", *options]
    layers = model.model.layers
    probes = [layers[index].block_sparse_moe.experts for index in (0, len(layers) - 1)]

    def step(ids):
        if not train:
            with torch.inference_mode():
                return [model(ids, use_cache=False).logits]
        model.zero_grad(set_to_none=False)
        loss = model(ids, labels=ids, use_cache=False).loss
        loss.backward()
        return [loss.detach()] + [p.grad.clone() for e in probes for p in (e.gate_up_proj, e.down_proj)]

    if not args.no_gate:
        tune.GATE = tune.HostGate()
    rows = []
    for shape in args.shapes:
        batch, length = map(int, shape.split("x"))
        ids = stream[: batch * length].view(batch, length)
        facts = {}
        for name in names:
            model.set_experts_implementation(name)
            step(ids)
            facts[name] = step(ids)

        def runner(name):
            def run():
                model.set_experts_implementation(name)
                step(ids)
            return run

        start = tune.telemetry()
        total, host = tune.paired({name: runner(name) for name in names}, args.rounds, args.repeats)
        end = tune.telemetry()
        for name in names[1:]:
            row = dict(part=args.part, keep=args.keep if train else "", case=shape, variant=name,
                       ms=statistics.median(total[name]) / 1e3, host_ms=statistics.median(host[name]) / 1e3,
                       grouped_mm_ms=statistics.median(total["grouped_mm"]) / 1e3, base_ms=statistics.median(total["base"]) / 1e3)
            for reference in ("grouped_mm", "base"):
                ratios = [a / b for a, b in zip(total[name], total[reference])]
                q1, q3 = tune.quartiles(ratios)
                row.update({f"to_{reference}": statistics.median(ratios), f"to_{reference}_q1": q1, f"to_{reference}_q3": q3})
            row.update(same_bits_as_base="".join(str(int(torch.equal(a, b))) for a, b in zip(facts[name], facts["base"])),
                       max_abs_difference_to_base=max(float((a.float() - b.float()).abs().max()) for a, b in zip(facts[name], facts["base"])),
                       gpu_start=start, gpu_end=end)
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("gpu")}, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"model-{args.part}" + (f"-{args.tag}" if args.tag else "")
    with (args.output / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(command=" ".join(sys.argv), torch=torch.__version__, triton=__import__("triton").__version__,
                    gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()), options=options,
                    host_gate=tune.GATE.report() if tune.GATE else "off",
                    commit=subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip())
    (args.output / f"{stem}.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
