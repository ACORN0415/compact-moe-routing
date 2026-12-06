"""Compare the installed vLLM CUDA selector on frozen FP16 checkpoint gate scores."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from random import Random

import torch
import vllm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
from fused_router_selection import Selector


def pytorch_selection(scores, top_k, granite):
    if granite:
        values, ids = scores.float().topk(top_k, dim=-1)
        probabilities = values.softmax(dim=-1)
    else:
        probabilities, ids = scores.softmax(dtype=torch.float32, dim=-1).topk(top_k, dim=-1)
    return ids, probabilities.to(torch.float16)


def capture(call):
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = call()
    return graph, outputs


def profile(fixture, width, blocks, selector):
    scores = torch.tensor(fixture["scores_bits"][:width], device="cuda", dtype=torch.int16).view(torch.float16)
    expected_ids = torch.tensor(fixture["ids"][:width], device="cuda")
    expected_bits = torch.tensor(fixture["probability_bits"][:width], device="cuda", dtype=torch.int16)
    top_k = fixture["top_k"]
    granite = fixture["granite"]
    placeholder = scores.new_empty((width, 1))

    def singleton():
        outputs = [pytorch_selection(row, top_k, granite) for row in scores.split(1)]
        return tuple(torch.cat(parts) for parts in zip(*outputs, strict=True))

    def vllm_selection():
        weights, ids = fused_topk(placeholder, scores, top_k, renormalize=granite)
        return ids, weights.to(torch.float16)

    graphs = {
        "torch_singleton": capture(singleton),
        "torch_batch": capture(lambda: pytorch_selection(scores, top_k, granite)),
        "vllm_fused": capture(vllm_selection),
        "exact_fused": capture(lambda: selector(scores, granite, False)),
    }
    graphs["torch_batch_repeat"] = graphs["torch_batch"]
    exact = {}
    for label, (graph, (ids, weights)) in graphs.items():
        graph.replay()
        ordered = (expected_ids == ids).all(dim=-1)
        probabilities = (expected_bits == weights.contiguous().view(torch.int16)).all(dim=-1)
        same_set = (torch.sort(expected_ids).values == torch.sort(ids).values).all(dim=-1)
        exact[label] = (int(ordered.sum()), int(probabilities.sum()), int(same_set.sum()),
                        int((ordered & probabilities).sum()))
    identity = {key: fixture[key] for key in ("offset", "layer", "case")}
    for block in range(blocks):
        order = list(graphs)
        rng = Random(193 + block)
        rng.shuffle(order)
        for label in order:
            graph = graphs[label][0]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(32):
                graph.replay()
            end.record()
            end.synchronize()
            ids, probability, same_set, both = exact[label]
            yield dict(**identity, width=width, block=block, method=label,
                       gpu_us=start.elapsed_time(end) * 1000 / 32,
                       exact_ordered_ids=ids, exact_probability_bits=probability,
                       exact_id_set=same_set, exact_order_and_probabilities=both,
                       torch=torch.__version__, vllm=vllm.__version__)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    args = parser.parse_args()
    with gzip.open(args.fixture, "rt") as handle:
        fixtures = json.load(handle)
    selector = Selector(args.library)
    measured = (item for item in fixtures if item["case"] in ("real", "all_equal", "softmax_rounding"))
    rows = [record for item in measured for width in (1, 2, 4, 6, 8)
            for record in profile(item, width, args.blocks, selector)]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
