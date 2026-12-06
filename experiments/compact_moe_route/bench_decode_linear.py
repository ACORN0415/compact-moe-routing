"""Compare real per-request decode projections with grouped linear calls."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from random import Random

import torch

from experiments.compact_moe_route.blas_gemv_batch import FixedGemvBatch
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_prefix_hidden_kv import event_sample
from experiments.compact_moe_route.bench_serving_workspace import advance, prefill


PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
QKV = PROJECTIONS[:3]


def snapshot(model, corpus, index, lengths, offsets):
    layers = model.model.layers
    inputs = {(layer, name): [] for layer in index for name in PROJECTIONS}
    cohorts = [prefill(model, prompt_batch(corpus, offset, length, 1))[0]
               for offset, length in zip(offsets, lengths, strict=True)]
    with ExitStack() as hooks:
        for key, values in inputs.items():
            layer, name = key
            operation = getattr(layers[layer].self_attn, name)

            def record(module, args, values=values):
                values.append(args[0].detach())

            handle = operation.register_forward_pre_hook(record)
            hooks.callback(handle.remove)
        for cohort in cohorts:
            advance(model, cohort)
    return inputs


def profile_projection(module, individual, stream, repeats, seed):
    if module.bias is not None:
        raise ValueError("Compare bias-free projections so every policy has the same FP16 epilogue")
    count = len(individual)
    expected = tuple(module(item) for item in individual)
    reference = torch.cat(expected, dim=0)
    packed = torch.cat(individual, dim=0)
    batched = module.weight.transpose(0, 1).expand(count, -1, -1)
    pointer_batch = FixedGemvBatch((module.weight,) * count, individual)
    def original():
        return tuple(module(item) for item in individual)

    def dense():
        return module(packed)

    def strided():
        return torch.bmm(packed, batched)

    def gather_strided():
        torch.cat(individual, dim=0, out=packed)
        return strided()

    def gather_dense():
        torch.cat(individual, dim=0, out=packed)
        return dense()

    calls = {"individual": original, "dense": dense, "strided": strided,
             "copy_then_strided": gather_strided, "copy_then_dense": gather_dense,
             "pointer_gemv": pointer_batch}
    yield from measure(calls, stream, repeats, seed, reference, packed.nbytes, pointer_batch.pointers.nbytes)


def profile_rotating_qkv(layers, indices, inputs, batch, stream, repeats, seed):
    entries, shared = [], {}
    for index in indices:
        item = inputs[index, QKV[0]][:batch]
        expected_input = torch.cat(item, dim=0)
        for name in QKV[1:]:
            assert torch.equal(torch.cat(inputs[index, name][:batch], dim=0), expected_input)
        shared[index] = item, expected_input
        entries.extend((index, getattr(layers[index].self_attn, name)) for name in QKV)
    widths = {index: {} for index in indices}
    for index, module in entries:
        if module.bias is not None:
            raise ValueError("Use bias-free QKV projections")
        widths[index].setdefault(module.out_features, []).append(module)
    launches = []
    for index, grouped in widths.items():
        item, _ = shared[index]
        for modules in grouped.values():
            weights = tuple(module.weight for module in modules for _ in item)
            launches.append(FixedGemvBatch(weights, tuple(item) * len(modules)))
    reference = tuple(module(item) for index, module in entries for item in shared[index][0])

    def by_weight():
        return tuple(module(item) for index, module in entries for item in shared[index][0])

    def by_request():
        results = {}
        for index, grouped in widths.items():
            for position, item in enumerate(shared[index][0]):
                for modules in grouped.values():
                    for module in modules:
                        results[index, module, position] = module(item)
        return tuple(results[index, module, position] for index, module in entries for position in range(batch))

    def gather_dense():
        for original, packed in shared.values():
            torch.cat(original, dim=0, out=packed)
        return tuple(module(shared[index][1]) for index, module in entries)

    def pointers():
        return tuple(gemv() for gemv in launches)

    # Dictionary insertion order preserves Q, K, V because equal output widths first occur at Q or K.
    calls = {"individual": by_request, "projection_major": by_weight,
             "copy_then_dense": gather_dense, "pointer_gemv": pointers}
    yield from measure(calls, stream, repeats, seed, reference,
                       sum(packed.nbytes for _, packed in shared.values()),
                       sum(gemv.pointers.nbytes for gemv in launches))


def measure(calls, stream, repeats, seed, reference, packed_bytes, pointer_bytes):
    def flatten(result):
        if isinstance(result, torch.Tensor):
            return result.reshape(-1)
        return torch.cat([item.reshape(-1) for item in result])

    reference = flatten(reference)
    graphs, observed = {}, {}
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for operation in calls.values():
            operation()
    stream.synchronize()
    for name, operation in calls.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = operation()
        graph.replay()
        graphs[name] = graph
        observed[name] = flatten(output)
    difference = {name: int((value.view(torch.int16) != reference.view(torch.int16)).sum())
                  for name, value in observed.items()}
    assert difference["individual"] == 0
    rng = Random(seed)
    order = list(calls)
    for repeat in range(repeats):
        rng.shuffle(order)
        for position, name in enumerate(order):
            gpu_ms, wall_ms = event_sample(graphs[name])
            yield dict(policy=name, repeat=repeat, position=position, gpu_ms=gpu_ms, wall_ms=wall_ms,
                       elements=reference.numel(), mismatch=difference[name],
                       projected_bytes=reference.nbytes, packed_input_bytes=packed_bytes,
                       pointer_table_bytes=pointer_bytes if name == "pointer_gemv" else 0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offsets", type=int, nargs=2, default=(204800, 247808))
    parser.add_argument("--lengths", type=int, nargs="+", default=(320, 512, 638, 831, 992, 1234, 2048, 2708))
    parser.add_argument("--batches", type=int, nargs="+", default=(2, 4, 8))
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    if (min(args.offsets) < 0 or min(args.lengths) < 1 or args.repeats < 1
            or min(args.batches) < 2 or max(args.batches) > len(args.lengths)
            or abs(args.offsets[0]-args.offsets[1]) < sum(args.lengths)):
        parser.error("Use independent text, positive context lengths and supported batch sizes")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + sum(args.lengths))
    ExpertPath(model, False)
    indices = (0, model.config.num_hidden_layers//2, model.config.num_hidden_layers-1)
    rows = []
    for offset in args.offsets:
        starts = [offset]
        for length in args.lengths[:-1]:
            starts.append(starts[-1]+length)
        inputs = snapshot(model, corpus, indices, args.lengths, starts)
        stream = torch.cuda.Stream()
        for layer, name in inputs:
            module = getattr(model.model.layers[layer].self_attn, name)
            for batch in args.batches:
                for result in profile_projection(module, inputs[layer, name][:batch], stream, args.repeats,
                                                 seed=offset+layer+batch):
                    rows.append(dict(model=model.config.model_type, hidden=model.config.hidden_size,
                                     layer=layer, projection=name, offset=offset, batch=batch, **result))
        for batch in args.batches:
            for result in profile_rotating_qkv(model.model.layers, indices, inputs, batch, stream,
                                               args.repeats, seed=offset+batch):
                rows.append(dict(model=model.config.model_type, hidden=model.config.hidden_size,
                                 layer="rotating", projection="qkv", offset=offset, batch=batch, **result))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
