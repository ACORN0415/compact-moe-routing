"""Dump real layer inputs, routes, probabilities and expert weights for bench_aten_layer --real-*.

Runs in the Triton/Transformers environment; the dumps are then read by the
source-built PyTorch fork, which has neither. Granite: three layers of both
WikiText splits at 2,048 tokens. Qwen: layer-19 weights with trace routes
(random inputs and softmax probabilities, as in bench_full_layer).
"""

import argparse
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_checkpoint import capture_checkpoint
from experiments.compact_moe_route.bench_full_layer import qwen_batches


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("granite_model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("granite_output", type=Path)
    parser.add_argument("--qwen-trace", type=Path)
    parser.add_argument("--qwen-weights", type=Path, help="tensor cache of bench_qwen_tree_layer")
    parser.add_argument("--qwen-output", type=Path)
    args = parser.parse_args()
    _, weights, batches = capture_checkpoint(args.granite_model, args.corpus, sizes=(2048,))
    out = []
    for (split, _), layers in batches.items():
        for layer, (a, ids, probs, _) in layers.items():
            gate_up, down = weights[layer]
            out.append(dict(model="granite", sample=f"{split}{layer}", a=a.cpu(), ids=ids.int().cpu(), probs=probs.cpu(),
                            gate_up=gate_up.cpu().contiguous(), down=down.cpu().contiguous()))
    torch.save(out, args.granite_output)
    if args.qwen_trace:
        del weights, batches
        torch.cuda.empty_cache()
        items = []
        for name, length, layer, a, ids, probs, _, gate_up, down in qwen_batches(
                args.qwen_trace, args.qwen_weights, (2048, 12288), (64, 800)):
            items.append(dict(model="qwen36", sample=f"{name}_layer{layer}", a=a.cpu(), ids=ids.cpu(), probs=probs.cpu()))
        torch.save(dict(batches=items, gate_up=gate_up.cpu(), down=down.cpu()), args.qwen_output)


if __name__ == "__main__":
    main()
