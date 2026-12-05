"""Measure index-width effects with checkpoint weights and captured MoE inputs."""

import argparse
import csv
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.claude_grouped_gemm.grouped_gemm import DEFAULT_CONFIG, grouped_gemm_direct
from experiments.compact_moe_route.bench import bytes_used, capture, check_equal, time_graphs
from granite_prepare import benchmark_provenance
from moe_forward import combine, moe_forward, prepare_route


LAYOUTS = ("int32", "mixed")
WINDOWS = {"development": 0, "validation": 3072}
LENGTHS = (32, 128, 512, 2048)


def capture_checkpoint(model_path, corpus, windows=WINDOWS, lengths=LENGTHS, *, decode_batches=False):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, local_files_only=True,
        attn_implementation="sdpa", experts_implementation="eager",
    ).eval().cuda()
    block_name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model.config.model_type]
    layers = model.model.layers
    indices = (0, len(layers) // 2, len(layers) - 1)
    weights = {}
    pending = {}
    hooks = []

    def recorder(layer):
        def record(_module, inputs, output):
            # These are the precise inputs to and output from HF's expert module.
            a, ids, probabilities = inputs
            pending[layer] = tuple(t.contiguous() for t in (a, ids, probabilities, output))
        return record

    for layer in indices:
        experts = getattr(layers[layer], block_name).experts
        weights[layer] = (experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2))
        hooks.append(experts.register_forward_hook(recorder(layer)))

    text = "\n\n".join(pq.read_table(corpus, columns=["text"])["text"].to_pylist())
    prompt_length = 128
    required_length = max(lengths) * prompt_length if decode_batches else max(lengths)
    input_ids = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=max(windows.values()) + required_length).input_ids.cuda()
    batches = {}
    for split, offset in windows.items():
        for length in lengths:
            if decode_batches:
                sequence = input_ids[:, offset:offset + length * prompt_length].reshape(length, prompt_length)
                prompt = model(sequence, use_cache=True, logits_to_keep=1)
                token = prompt.logits[:, -1].argmax(-1, keepdim=True)
                pending.clear()
                model(token, past_key_values=prompt.past_key_values, use_cache=True, logits_to_keep=1)
                batches[split, length] = pending.copy()
                pending.clear()
                del prompt
                continue
            sequence = input_ids[:, offset:offset + length]
            if sequence.shape[-1] != length:
                raise ValueError("Corpus must provide enough tokens for both windows")
            result = model(sequence, use_cache=length == 128, logits_to_keep=1)
            batches[split, length] = pending.copy()
            pending.clear()
            if length == 128:
                token = result.logits[:, -1].argmax(-1, keepdim=True)
                model(token, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
                batches[split, 1] = pending.copy()
                pending.clear()
    for hook in hooks:
        hook.remove()
    return model.config.model_type, weights, batches


def peak_bytes(call):
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - resident
    del result
    return peak


def assert_bitwise_equal(actual, expected):
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)


def error(actual, expected):
    diff = actual.float() - expected.float()
    max_abs = diff.abs().max().item()
    relative_l2 = (diff.norm() / expected.float().norm().clamp_min(1e-12)).item()
    if not (math.isfinite(max_abs) and math.isfinite(relative_l2)):
        raise ValueError("Non-finite expert output or reference")
    return max_abs, relative_l2


def study_pair(weights, cases, seeds):
    gate_up, down = weights
    a, ids, probs = (t.clone() for t in cases["development"][:3])
    experts = gate_up.shape[0]

    def prepare(layout):
        return prepare_route(ids, experts, kernel_sort=True, index_layout=layout)

    def expert_rows(route):
        activated = grouped_gemm_direct(a, gate_up, route.offsets, token_ids=route.tokens, swiglu=True)
        return grouped_gemm_direct(activated, down, route.offsets)

    def forward(route):
        return moe_forward(a, gate_up, down, ids, probs, route=route, fused_swiglu=True)

    def total(layout):
        return forward(prepare(layout))

    prepared = {layout: prepare(layout) for layout in LAYOUTS}
    source = expert_rows(prepared["int32"])
    # Both isolated combine graphs read exactly the same real down-projection rows.
    calls = {
        layout: {
            "prepare": lambda layout=layout: prepare(layout),
            "expert": lambda layout=layout: expert_rows(prepared[layout]),
            "combine": lambda layout=layout: combine(source, prepared[layout].inverse, probs),
            "total": lambda layout=layout: total(layout),
        } for layout in LAYOUTS
    }
    graphs = {stage: {layout: capture(calls[layout][stage]) for layout in LAYOUTS}
              for stage in calls["int32"]}

    for split, (activation, expert_ids, probabilities, hf_output) in cases.items():
        a.copy_(activation)
        ids.copy_(expert_ids)
        probs.copy_(probabilities)
        reference_route = prepare("int32")
        reference_output = forward(reference_route)
        for layout in LAYOUTS:
            graph, route = graphs["prepare"][layout]
            graph.replay()
            check_equal(reference_route, route)
            # Update the stable buffers referenced by the expert and combine graphs.
            for dst, src in zip(prepared[layout][:3], route[:3], strict=True):
                dst.copy_(src)
        for graph, _ in graphs["expert"].values():
            graph.replay()
        wide_rows = graphs["expert"]["int32"][1]
        assert_bitwise_equal(graphs["expert"]["mixed"][1], wide_rows)
        source.copy_(wide_rows)
        for stage in ("combine", "total"):
            for graph, output in graphs[stage].values():
                graph.replay()
                assert_bitwise_equal(output, reference_output)

        peaks = {layout: {stage: peak_bytes(call) for stage, call in calls[layout].items()}
                 for layout in LAYOUTS}
        hf_max_abs, hf_relative_l2 = error(reference_output, hf_output)
        _, top_k = ids.shape
        for seed in seeds:
            timings = {
                stage: time_graphs({layout: graph for layout, (graph, _) in pair.items()}, seed + i)
                for i, (stage, pair) in enumerate(graphs.items())
            }
            for layout in LAYOUTS:
                route = prepared[layout]
                yield {
                    "split": split, "seed": seed, "tokens": a.shape[0],
                    "top_k": top_k, "experts": experts, "hidden": a.shape[1], "intermediate": down.shape[1],
                    "layout": layout, "metadata_bytes": bytes_used(route),
                    "token_index_bytes": route.tokens.element_size(),
                    "inverse_index_bytes": route.inverse.element_size(),
                    **{f"{stage}_peak_bytes": peak for stage, peak in peaks[layout].items()},
                    **{f"{stage}_us": times[layout] for stage, times in timings.items()},
                    "expert_bitwise_equal_int32": True, "combine_bitwise_equal_int32": True,
                    "total_bitwise_equal_int32": True, "max_abs_vs_int32": 0, "relative_l2_vs_int32": 0,
                    "max_abs_vs_hf": hf_max_abs, "relative_l2_vs_hf": hf_relative_l2,
                }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--tokens", type=int, nargs="+", choices=(1, *LENGTHS), default=(1, *LENGTHS))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model_type, weights, batches = capture_checkpoint(args.model, args.corpus)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    provenance = benchmark_provenance(args.model, args.corpus)
    provenance.update({
        "model_type": model_type, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "dtype": "float16", "expert_tiles": DEFAULT_CONFIG,
        "experts_implementation": "eager", "attention_implementation": "sdpa", "seeds": list(args.seeds),
        "measured_tokens": sorted(set(args.tokens)),
    })
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    with args.output.open("w", newline="") as file:
        writer = None
        for size in sorted(set(args.tokens)):
            for layer, layer_weights in weights.items():
                cases = {split: batches[split, size][layer] for split in WINDOWS}
                for measured in study_pair(layer_weights, cases, args.seeds):
                    row = {"model_type": model_type, "layer": layer, **measured}
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                file.flush()
                print(f"{model_type} {size} tokens, layer {layer}", flush=True)


if __name__ == "__main__":
    main()
