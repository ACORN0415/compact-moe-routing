"""Test batched expert-entry normalization on actual FP16 decode inputs."""

import argparse
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace import time_graphs
from experiments.compact_moe_route.bench_serving_workspace import advance, prefill
from experiments.compact_moe_route.decode_expert_entry import batch_expert_entry
from experiments.compact_moe_route.decode_router_selection import singleton_router_logits
from experiments.compact_moe_route.fused_router_selection import Selector


def collect(model, tokens, layers, offset, lengths):
    captured = defaultdict(lambda: defaultdict(list))
    handles = []
    hidden_size = model.config.hidden_size

    def append(key, index, value):
        if value.shape == (1, 1, hidden_size):
            captured[index][key].append(value.detach().clone())

    for index, layer in layers.items():
        def hidden(_module, args, kwargs, index=index):
            append("hidden", index, args[0] if args else kwargs["hidden_states"])

        def attention(_module, _args, output, index=index):
            append("attention", index, output[0])

        handles.append(layer.register_forward_pre_hook(hidden, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(attention))

    try:
        for position, length in zip(accumulate((offset, *lengths)), lengths):
            state, _ = prefill(model, prompt_batch(tokens, position, length, 1))
            advance(model, state)
            del state
    finally:
        for handle in handles:
            handle.remove()
    assert all(len(rows) == len(lengths) for layer in captured.values() for rows in layer.values())
    return captured


def exact_rows(left, right):
    return int((left.contiguous().view(torch.uint8) ==
                right.contiguous().view(torch.uint8)).flatten(1).all(dim=-1).sum())


def weigh(layer, router, selector, original, alternate, offset, index, width, granite, repeats):
    hidden, attention = ([x.clone() for x in original[kind][:width]] for kind in ("hidden", "attention"))

    def operations(mode, through_router=False):
        if mode == "singleton":
            residuals = [x + (y * layer.residual_multiplier if granite else y)
                         for x, y in zip(hidden, attention, strict=True)]
            rows = [layer.post_attention_layernorm(x).flatten(0, 1) for x in residuals]
            activation_bank = torch.cat(rows)
        else:
            residuals, activation_bank = batch_expert_entry(
                layer, hidden, attention, granite=granite, batch_residual=mode == "batch_entry",
            )
            rows = activation_bank.split(1)
        if through_router:
            logits = singleton_router_logits(rows, router)
            ids, probabilities = selector(logits, granite, False)
            return residuals, activation_bank, logits, ids, probabilities
        return residuals, activation_bank

    def compare(outputs, reference):
        actual = (torch.cat(outputs[0]), *outputs[1:])
        expected = (torch.cat(reference[0]), *reference[1:])
        return tuple(exact_rows(left, right) for left, right in zip(expected, actual, strict=True))

    methods = ("singleton", "batch_norm", "batch_entry")
    rows = []
    for through_router in (False, True):
        graphs = {mode: capture(lambda mode=mode: operations(mode, through_router)) for mode in methods}
        graphs["singleton_repeat"] = graphs["singleton"]
        audits = defaultdict(list)
        for source in (original, alternate, original):
            for kind, buffers in (("hidden", hidden), ("attention", attention)):
                for dst, src in zip(buffers, source[kind][:width], strict=True):
                    dst.copy_(src)
            reference = operations("singleton", through_router)
            for mode in methods:
                graph, outputs = graphs[mode]
                for tensor in (*outputs[0], *outputs[1:]):
                    tensor.fill_(0)
                graph.replay()
                audits[mode].append(compare(outputs, reference))
        audits["singleton_repeat"] = audits["singleton"]
        for block in range(repeats):
            times = time_graphs(graphs, 1402 + block, 1, 64)
            for mode, elapsed in times.items():
                fields = [sum(a) for a in zip(*audits[mode], strict=True)]
                rows.append(dict(offset=offset, layer=index, width=width, method=mode,
                                 through_router=int(through_router), block=block, gpu_us=elapsed,
                                 replay_rows=3*width, exact_residuals=fields[0], exact_activation=fields[1],
                                 exact_gate=fields[2] if through_router else "",
                                 exact_ids=fields[3] if through_router else "",
                                 exact_probabilities=fields[4] if through_router else ""))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("selector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", nargs=2, type=int, default=(174080, 217088))
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    lengths = (256, 384, 512, 640, 896, 1024, 1280, 1536)
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + sum(lengths))
    ExpertPath(model, False)
    granite = model.config.model_type == "granitemoe"
    model_layers = model.model.layers
    layers = {i: model_layers[i] for i in (0, len(model_layers)//2, len(model_layers)-1)}
    pairs = [collect(model, tokens, layers, offset, lengths) for offset in args.offsets]
    selector = Selector(args.selector)
    timings = []
    for position, (offset, capture_data) in enumerate(zip(args.offsets, pairs, strict=True)):
        for index, layer in layers.items():
            router = layer.block_sparse_moe.router if granite else layer.mlp.gate
            for width in (1, 2, 4, 6, 8):
                timings.extend(weigh(layer, router, selector, capture_data[index], pairs[1-position][index],
                                     offset, index, width, granite, args.repeats))
    write_csv(args.output, timings)


if __name__ == "__main__":
    main()
