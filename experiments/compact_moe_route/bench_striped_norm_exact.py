"""Check exact FP16 routing after producing RMSNorm one token window at a time."""

import argparse
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import prefill


def route_outputs(granite, router, normalized):
    if granite:
        ids, probabilities, _ = router(normalized)
    else:
        _, probabilities, ids = router(normalized)
    return ids, probabilities


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--chunks", type=int, nargs="+", default=(512, 568, 768, 832, 960))
    parser.add_argument("--offsets", type=int, nargs=2, default=(163840, 232448))
    args = parser.parse_args()
    if min(*args.chunks, args.tokens) < 1 or min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < args.tokens:
        parser.error("Use positive shapes and disjoint inputs")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + args.tokens)
    ExpertPath(model, False)
    decoder = LayerwiseDecoder(model, 16)
    measurements = []
    offset = None

    def probe(layer_index, block):
        router = block.router if decoder.granite else block.gate

        def check(norm, values, full):
            (residual,) = values
            full = full.flatten(0, 1)
            full_ids, full_prob = route_outputs(decoder.granite, router, full)
            for chunk in args.chunks:
                for first in range(0, args.tokens, chunk):
                    stop = min(first + chunk, args.tokens)
                    window = norm.forward(residual[:, first:stop]).flatten(0, 1)
                    ids, prob = route_outputs(decoder.granite, router, window)
                    norm_diff = torch.count_nonzero(window != full[first:stop]).item()
                    id_diff = torch.count_nonzero(ids != full_ids[first:stop]).item()
                    prob_diff = torch.count_nonzero(prob != full_prob[first:stop]).item()
                    measurements.append(dict(model=model.config.model_type, offset=offset, layer=layer_index,
                                             chunk=chunk, first=first, stop=stop,
                                             norm_differences=norm_diff, id_differences=id_diff,
                                             probability_differences=prob_diff))
        return check

    hooks = [layer.post_attention_layernorm.register_forward_hook(probe(index, block))
             for index, (layer, block, _) in enumerate(decoder.layers)]
    try:
        for offset in args.offsets:
            prefill(model, prompt_batch(corpus, offset, args.tokens, 1))
    finally:
        for hook in hooks:
            hook.remove()
    write_csv(args.output, measurements)


if __name__ == "__main__":
    main()
