"""Compare the RTX 4090 workspace code and the output arena on one GPU.

Run from the temporary tree assembled in the comparison README.
"""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route.assignment_order import assignment_forward
from experiments.compact_moe_route.bench import capture, time_graphs
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint, peak_bytes
from experiments.compact_moe_route.bench_workspace import candidate_options, run_workspace
from experiments.compact_moe_route.output_arena import arena_forward


REMOTE_METHODS = (
    "ordered", "columns-256", "local-128", "local-16",
    "columns-256+local-24+blockm-16", "columns-256+local-32+blockm-16",
    "columns-256+local-36+blockm-16", "columns-256+local-32+blockm-32",
    "columns-256+local-32", "columns-256+tokens-40+blockm-16",
)
METHODS = ("arena", "arena-external", "arena-16m", "fixed-42-panel", *REMOTE_METHODS)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    windows = {"development": 0, "validation": 3072}
    _, weights, cases = capture_checkpoint(args.model, args.corpus, windows, (2048,))
    torch.cuda.empty_cache()

    with args.output.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("layer", "split", "method", "peak_bytes", "gpu_us", "bitwise_equal"))
        for layer, (up, down) in weights.items():
            a, ids, probabilities = (tensor.clone() for tensor in cases["development", 2048][layer][:3])

            def call(method):
                common = (a, up, down, ids, probabilities)
                if method == "arena":
                    return arena_forward(*common, tail=16, layout="hybrid", panel_width=256)
                if method == "arena-external":
                    return arena_forward(*common, tail=16, layout="hybridext", panel_width=256)
                if method == "arena-16m":
                    return arena_forward(*common, tail=16, layout="hybrid", panel_width=256,
                                         config={"BLOCK_M": 16})
                if method == "fixed-42-panel":
                    return arena_forward(*common, tail=42, layout="fixed", panel_width=256)
                return run_workspace(a, ids, probabilities, (up, down), layout="mixed",
                                     **candidate_options(method))

            graphs = {method: capture(lambda: call(method)) for method in METHODS}
            for split in windows:
                actual = cases[split, 2048][layer][:3]
                for dst, src in zip((a, ids, probabilities), actual, strict=True):
                    dst.copy_(src)
                reference = assignment_forward(a, up, down, ids, probabilities)
                for graph, output in graphs.values():
                    graph.replay()
                    assert_bitwise_equal(output, reference)
                peaks = {method: peak_bytes(lambda: call(method)) for method in METHODS}
                timings = time_graphs({method: pair[0] for method, pair in graphs.items()}, 35,
                                      batches=5, replays=4)
                writer.writerows((layer, split, method, peaks[method], timings[method], True)
                                 for method in METHODS)
                file.flush()
                print(layer, split, flush=True)


if __name__ == "__main__":
    main()
