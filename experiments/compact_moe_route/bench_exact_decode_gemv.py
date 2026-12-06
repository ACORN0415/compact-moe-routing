"""Time row-shared GEMV with the measured Ada singleton reduction order."""

import argparse
from itertools import accumulate
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.compact_moe_route.bench_decode_linear import PROJECTIONS, QKV, measure, snapshot
from experiments.compact_moe_route.bench_decode_workspace import load_inputs
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.exact_decode_gemv import DecodeProjections


def numerical_edges(model, devices, sizes, layouts, tiles):
    shapes = {tuple(getattr(layer.self_attn, name).weight.shape)
              for layer in model.model.layers[:1] for name in PROJECTIONS}
    for width, hidden in sorted(shapes):
        weights = torch.empty((width, hidden), dtype=model.dtype, device=model.device)
        i = torch.arange(hidden, device=model.device)
        weights.copy_(((i % 7) - 3).to(weights.dtype))
        weights[0].fill_(-0.)
        weights[1].fill_(0.)
        weights[2].fill_(65504.)
        weights[3].fill_(2. ** -24)
        weights[4].copy_(torch.where(i % 2 == 0, 4096., -4096.))
        inputs = torch.empty((8, 1, hidden), dtype=model.dtype, device=model.device)
        inputs[0].fill_(-0.)
        inputs[1].fill_(0.)
        inputs[2].fill_(2. ** -24)
        inputs[3].fill_(-2. ** -24)
        inputs[4].fill_(1.)
        inputs[5].fill_(4096.)
        inputs[6].copy_(torch.where(i % 3 == 0, 2. ** -13, -2. ** -14))
        inputs[7].copy_(torch.where(i % 2 == 0, 1. + 2. ** -10, -1.))
        expected = torch.cat([F.linear(item.unsqueeze(0), weights) for item in inputs], dim=0)
        pointers = torch.tensor([item.data_ptr() for item in inputs], dtype=torch.int64, device=model.device)
        result = torch.empty_like(expected)
        for layout in layouts:
            source = (None, pointers) if layout == "pointers" else (inputs, None)
            for rows in sizes:
                for tile in tiles:
                    devices.apply(weights, *source, result, rows, tile)
                    changed = (result.view(torch.int16) != expected.view(torch.int16)).sum(dim=(1, 2))
                    for index, mismatch in enumerate(changed.tolist()):
                        yield dict(hidden=hidden, columns=width, policy=f"{layout}-{rows}-{tile}",
                                   case=index, elements=width, mismatch=mismatch)


def compare(entries, devices, batch, layouts, sizes, outputs, repeats, seed):
    # One pointer table or input blob is sufficient for projections sharing the same input.
    groups, weights = {}, []
    for key, module, data in entries:
        if module.bias is not None or not module.weight.is_contiguous():
            raise ValueError("Use a verified contiguous bias-free FP16 projection")
        if key not in groups:
            operands = tuple(data)
            packed = torch.cat(operands, dim=0)
            pointers = torch.tensor([item.data_ptr() for item in operands],
                                    device=packed.device, dtype=torch.int64)
            groups[key] = operands, packed, pointers
        weights.append((key, module))
    reference = tuple(module(item) for key, module in weights for item in groups[key][0])

    def individual():
        return tuple(module(item) for key, module in weights for item in groups[key][0])

    def prepare(layout, rows, per_block):
        sinks = [torch.empty((batch, 1, module.out_features), device=module.weight.device, dtype=torch.float16)
                 for _, module in weights]

        def run():
            if layout == "gather":
                for operands, packed, _ in groups.values():
                    torch.cat(operands, dim=0, out=packed)
            results = []
            for (key, module), sink in zip(weights, sinks, strict=True):
                _, packed, pointers = groups[key]
                args = (None, pointers) if layout == "pointers" else (packed, None)
                results.append(devices.apply(module.weight, *args, sink, rows, per_block))
            return tuple(results)

        return run

    calls = {"individual": individual}
    for layout in layouts:
        for rows in sizes:
            if rows > batch:
                continue
            for per_block in outputs:
                calls[f"{layout}-{rows}-{per_block}"] = prepare(layout, rows, per_block)
    packed_bytes = sum(packed.nbytes for _, packed, _ in groups.values())
    pointer_bytes = sum(pointers.nbytes for _, _, pointers in groups.values())
    stream = torch.cuda.Stream()
    for sample in measure(calls, stream, repeats, seed, reference, packed_bytes, pointer_bytes):
        if sample["policy"].startswith("pointers-"):
            sample["pointer_table_bytes"] = pointer_bytes
        yield sample


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, default=(208896, 252928))
    parser.add_argument("--lengths", type=int, nargs="+", default=(384, 512, 658, 873, 1117, 1734, 2096, 2652))
    parser.add_argument("--batches", type=int, nargs="+", default=(2, 4, 8))
    parser.add_argument("--rows", type=int, nargs="+", choices=(1, 2, 4, 8), default=(1, 2, 4, 8))
    parser.add_argument("--tiles", type=int, nargs="+", choices=(4, 8), default=(4, 8))
    parser.add_argument("--layouts", nargs="+", choices=("pointers", "gather"), default=("pointers", "gather"))
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--edges-only", action="store_true", help="Check numerical edge cases without timing")
    args = parser.parse_args()
    if (torch.cuda.get_device_capability() != (8, 9) or max(args.batches) > len(args.lengths)
            or min(args.batches) < 2 or args.repeats < 1 or min(args.lengths) < 1 or min(args.offsets) < 0
            or abs(args.offsets[0]-args.offsets[1]) < sum(args.lengths)):
        parser.error("Use the tested Ada GPU and disjoint positive text windows")
    devices = DecodeProjections(args.library)
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets)+sum(args.lengths))
    ExpertPath(model, False)
    edge_cases = list(numerical_edges(model, devices, args.rows, args.layouts, args.tiles))
    write_csv(args.output if args.edges_only else args.output.with_suffix(".edges.csv"), edge_cases)
    if args.edges_only:
        return
    indices = (0, model.config.num_hidden_layers//2, model.config.num_hidden_layers-1)
    results = []
    for offset in args.offsets:
        positions = tuple(accumulate((offset, *args.lengths[:-1])))
        snapshots = snapshot(model, corpus, indices, args.lengths, positions)
        for index in indices:
            for projection in QKV[1:]:
                assert all(torch.equal(a, b) for a, b in zip(snapshots[index, QKV[0]],
                                                           snapshots[index, projection], strict=True))
        for batch in args.batches:
            cases = [(name, [(indices[1], getattr(model.model.layers[indices[1]].self_attn, name),
                              snapshots[indices[1], name][:batch])]) for name in PROJECTIONS]
            cases.append(("qkv_rotating", [
                (index, getattr(model.model.layers[index].self_attn, name), snapshots[index, QKV[0]][:batch])
                for index in indices for name in QKV]))
            for name, entries in cases:
                data = compare(entries, devices, batch, args.layouts, args.rows, args.tiles, args.repeats, seed=offset+batch)
                for row in data:
                    results.append(dict(model=model.config.model_type, hidden=model.config.hidden_size,
                                        offset=offset, batch=batch, projection=name, **row))
    write_csv(args.output, results)


if __name__ == "__main__":
    main()
