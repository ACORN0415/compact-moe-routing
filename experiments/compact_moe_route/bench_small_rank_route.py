"""Compare exact compact rank maps against one-CTA sorting on real decode routes."""

import argparse
from pathlib import Path

import torch

from experiments.compact_moe_route.bench import bytes_used, capture, time_graphs
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, peak_bytes
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import advance, prefill
from experiments.compact_moe_route.joint_route import prepare_small_rank_route
from src.moe_forward import moe_forward, prepare_route


def check_maps(expected, actual):
    for reference, candidate in zip(expected[:3], actual[:3], strict=True):
        assert reference.dtype == candidate.dtype and torch.equal(reference, candidate)


def stress_routes():
    generator = torch.Generator(device="cuda").manual_seed(738)
    for batch, fanout, experts in ((1, 1, 1), (1, 8, 32), (17, 3, 7), (32, 8, 64), (64, 8, 64)):
        ids = torch.randint(experts, (batch, fanout), device="cuda", generator=generator)
        graphs = [capture(lambda: prepare_small_rank_route(ids, experts, group=group)) for group in (1, 4)]
        for skewed in (False, True, False):
            if skewed:
                ids.fill_(experts - 1)
            else:
                ids.random_(experts, generator=generator)
            reference = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
            for graph, maps in graphs:
                graph.replay()
                check_maps(reference, maps)


def compare(weights, fixtures, seed):
    up, down = weights
    experts = down.shape[0]
    activation, ids, probs = [tensor.clone() for tensor in fixtures[0]]

    def existing():
        return prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")

    prepared = existing()

    def full(route):
        return moe_forward(activation, up, down, ids, probs, route=route, fused_swiglu=True)

    builders = {"sort": existing, "sort_repeat": existing}
    builders.update({f"rank_group_{group}": lambda group=group: prepare_small_rank_route(ids, experts, group=group)
                     for group in (1, 4)})
    prepare_graphs = {mode: capture(build) for mode, build in builders.items()}
    total_graphs = {mode: capture(lambda: full(build())) for mode, build in builders.items()}
    total_graphs["precomputed"] = capture(lambda: full(prepared))
    prepare_calls = {mode: graph for mode, (graph, _) in prepare_graphs.items()}
    total_calls = {mode: graph for mode, (graph, _) in total_graphs.items()}
    metadata_bytes = bytes_used(prepared)
    for iteration, address in enumerate((0, 1, 0)):
        for target, source in zip((activation, ids, probs), fixtures[address], strict=True):
            target.copy_(source)
        reference = existing()
        expected = full(reference)
        for target, source in zip(prepared[:3], reference[:3], strict=True):
            target.copy_(source)
        for graph, maps in prepare_graphs.values():
            graph.replay()
            check_maps(reference, maps)
        for graph, value in total_graphs.values():
            graph.replay()
            assert_bitwise_equal(value, expected)
        prep = time_graphs(prepare_calls, seed + address)
        total = time_graphs(total_calls, seed + address + 1)
        for mode, timing in total.items():
            yield dict(address=address, iteration=iteration, mode=mode, assignments=ids.numel(), experts=experts,
                       metadata_bytes=metadata_bytes, prepare_peak_bytes=peak_bytes(builders[mode]) if mode in builders else 0,
                       prepare_us=prep.get(mode), experts_with_prepare_us=timing, exact=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=(1, 8, 16, 32, 64))
    parser.add_argument("--offsets", type=int, nargs=2, default=(139264, 208896))
    parser.add_argument("--prefix", type=int, default=64)
    args = parser.parse_args()
    span = max(args.batches) * args.prefix
    if min(args.prefix, *args.batches) < 1 or min(args.offsets) < 0 or abs(args.offsets[1] - args.offsets[0]) < span:
        parser.error("Use positive lengths and disjoint inputs")
    stress_routes()
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if max(args.batches) * model.config.num_experts_per_tok > 512:
        parser.error("At most 512 assignments can enter the rank kernel")
    layers = model.model.layers
    indices = (0, len(layers) // 2, len(layers) - 1)
    block_name = {"granitemoe": "block_sparse_moe", "olmoe": "mlp"}[model.config.model_type]
    weights, hooks, pending = {}, [], {}
    recording = False

    def recorder(layer):
        def record(_module, inputs, _output):
            if recording:
                pending[layer] = tuple(t.contiguous() for t in inputs)
        return record

    for index in indices:
        experts = getattr(layers[index], block_name).experts
        weights[index] = experts.gate_up_proj.transpose(1, 2), experts.down_proj.transpose(1, 2)
        hooks.append(experts.register_forward_hook(recorder(index)))
    rows = []
    for batch in args.batches:
        fixtures = []
        for offset in args.offsets:
            state, _ = prefill(model, prompt_batch(tokens, offset, args.prefix, batch))
            recording = True
            advance(model, state)
            recording = False
            fixtures.append(pending.copy())
            pending.clear()
            del state
        for layer in indices:
            cases = [snapshot[layer] for snapshot in fixtures]
            for row in compare(weights[layer], cases, 702 + layer):
                rows.append(dict(model=model.config.model_type, batch=batch, prefix=args.prefix, layer=layer,
                                 offset=args.offsets[row["address"]], **row))
        print(model.config.model_type, batch, "route maps and FP16 output exact", flush=True)
    for hook in hooks:
        hook.remove()
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
