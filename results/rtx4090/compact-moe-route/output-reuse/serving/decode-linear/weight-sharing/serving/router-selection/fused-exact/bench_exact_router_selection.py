"""Verify the CUDA selector against the pinned FP16 checkpoint routing arithmetic."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from random import Random

import torch

from fused_router_selection import Selector


def reference(scores, granite):
    if granite:
        values, ids = scores.float().topk(8, dim=-1)
        probabilities = values.softmax(dim=-1)
    else:
        probabilities, ids = scores.softmax(dim=-1, dtype=torch.float32).topk(8, dim=-1)
    return ids, probabilities.to(scores.dtype)


def verify(name, method, scores, expect, result, diagnostics):
    id_equal = (expect[0] == result[0]).all(dim=-1)
    reference_weights = expect[1].contiguous().view(torch.int16)
    observed_weights = result[1].contiguous().view(torch.int16)
    weight_equal = (reference_weights == observed_weights).all(dim=-1)
    both = id_equal & weight_equal
    failed = torch.nonzero(~both).flatten()
    if failed.numel():
        index = int(failed[0])
        diagnostics.append(dict(case=name, method=method, row=index,
            input_bits=scores[index].cpu().view(torch.int16).tolist(),
            expected_ids=expect[0][index].cpu().tolist(), observed_ids=result[0][index].cpu().tolist(),
            expected_weight_bits=reference_weights[index].cpu().tolist(),
            observed_weight_bits=observed_weights[index].cpu().tolist()))
    return dict(case=name, method=method, rows=len(scores), exact_ids=int(id_equal.sum()),
                exact_weights=int(weight_equal.sum()), exact_both=int(both.sum()))


def capture(call):
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def frozen_replay(selector, first, second, granite, compact, diagnostics):
    buffer = first.clone()
    graph, outputs = capture(lambda: selector(buffer, granite, compact))
    for index, change in enumerate((first, second, first)):
        buffer.copy_(change)
        outputs[0].fill_(-1)
        outputs[1].fill_(float("nan"))
        graph.replay()
        yield verify(f"graph_replay_{index}", "short" if compact else "padded", change,
                     reference(change, granite), outputs, diagnostics)


def timing(selector, scores, granite, blocks, metadata):
    graphs = {"torch_batch": capture(lambda: reference(scores, granite)),
              "fused_padded": capture(lambda: selector(scores, granite, False)),
              "fused_short": capture(lambda: selector(scores, granite, True))}
    graphs["torch_batch_repeat"] = graphs["torch_batch"]
    for label, (graph, output) in graphs.items():
        graph.replay()
        native = reference(scores, granite)
        assert torch.equal(native[0], output[0]), label
        assert torch.equal(native[1].view(torch.int16), output[1].view(torch.int16)), label
    for block in range(blocks):
        order = list(graphs)
        Random(713 + block).shuffle(order)
        for label in order:
            graph = graphs[label][0]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(64):
                graph.replay()
            end.record()
            end.synchronize()
            yield dict(**metadata, width=len(scores), block=block, method=label,
                       gpu_us=start.elapsed_time(end)*1000/64)


def synthetic(experts):
    shape = (4096, experts)
    torch.cuda.manual_seed(7421 + experts)
    bits = torch.randint(0, 65536, shape, dtype=torch.int32, device="cuda").to(torch.int16)
    decoded = bits.view(torch.float16)
    finite = torch.where(decoded.isfinite(), decoded, 0)
    near_zero = (torch.randint(-128, 128, shape, device="cuda").float()*2.0**-24).half()
    ties = torch.randint(-5, 6, shape, device="cuda").half()
    template = torch.randn(shape, device="cuda")
    yield "fp16_bit_patterns", finite
    yield "subnormal_fp16_scores", near_zero
    yield "quantized_ties", ties
    for scale in (0.25, 1.0, 6.0, 24.0):
        yield f"normal_{scale}", (template*scale).half()
    edges = torch.zeros((8, experts), device="cuda", dtype=torch.float16)
    edges[0] = float("inf")
    edges[1] = -float("inf")
    edges[2] = float("nan")
    edges[3, 0] = float("inf")
    edges[4, -1] = -float("inf")
    edges[5, :3] = float("nan")
    edges[6, ::2] = float("inf")
    edges[7, ::2] = -float("inf")
    yield "nonfinite", edges


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blocks", type=int, default=6)
    args = parser.parse_args()
    selector = Selector(args.library)
    with gzip.open(args.fixture, "rt") as handle:
        fixtures = json.load(handle)
    granite = fixtures[0]["granite"]
    experts = len(fixtures[0]["scores_bits"][0])
    timings, correctness, normalized, diagnostics, replay_rows = [], [], [], [], []
    for record in fixtures:
        scores = torch.tensor(record["scores_bits"], device="cuda", dtype=torch.int16).view(torch.float16)
        expect = (torch.tensor(record["ids"], device="cuda"),
                  torch.tensor(record["probability_bits"], dtype=torch.int16, device="cuda").view(torch.float16))
        metadata = {key:record[key] for key in ("offset","layer","case")}
        name = record["case"]
        torch_reference = reference(scores, granite)
        correctness.append({**metadata, **verify(name, "torch_batch", scores, expect, torch_reference, diagnostics)})
        for compact in (False, True):
            method = "fused_short" if compact else "fused_padded"
            correctness.append({**metadata, **verify(name, method, scores, expect,
                                selector(scores, granite, compact), diagnostics)})
        if record["case"] == "real":
            replay_rows.append(scores)
    for label, scores in synthetic(experts):
        expect = reference(scores, granite)
        for compact in (False, True):
            method = "fused_short" if compact else "fused_padded"
            correctness.append(verify(label, method, scores, expect, selector(scores, granite, compact), diagnostics))
        if not granite:
            expected = scores.softmax(dim=-1, dtype=torch.float32)
            actual = selector.normalized(scores)
            exact = expected.view(torch.int32) == actual.view(torch.int32)
            normalized.append(dict(case=label, elements=exact.numel(), exact_fp32_elements=int(exact.sum())))
    for compact in (False, True):
        correctness.extend(frozen_replay(selector, replay_rows[0], replay_rows[-1], granite, compact, diagnostics))

    write(args.output.with_suffix(".exact.csv"), correctness)
    write(args.output.with_suffix(".normalized.csv"), normalized)
    args.output.with_suffix(".mismatches.json").write_text(json.dumps(diagnostics, separators=(",",":"))+"\n")
    if any(r["exact_both"] != r["rows"] for r in correctness):
        raise RuntimeError("Selector verification failed; see exact rows and mismatch records")
    if any(r["exact_fp32_elements"] != r["elements"] for r in normalized):
        raise RuntimeError("FP32 normalization verification failed; see the normalization results")
    for record in fixtures:
        if record["case"] != "real":
            continue
        scores = torch.tensor(record["scores_bits"], device="cuda", dtype=torch.int16).view(torch.float16)
        for width in (1,2,4,6,8):
            timings.extend(timing(selector, scores[:width], granite, args.blocks,
                                  {key:record[key] for key in ("offset","layer")}))
    write(args.output, timings)


if __name__ == "__main__":
    main()
