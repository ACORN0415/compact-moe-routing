"""Measure the route change in an exact one-step batched FP16 model decode."""

import argparse
from pathlib import Path
import random

import torch

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_joint_route_model import MODES, StableRouteExperts
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import advance, Cohort, prefill


def compare(model, path, tokens, offsets, batch, prefix):
    cfg = model.config
    dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    backing = torch.empty((cfg.num_hidden_layers, 2, batch, cfg.num_key_value_heads, prefix + 1, dim),
                          device=model.device, dtype=model.dtype)
    incoming = torch.empty((batch, 1), device=model.device, dtype=torch.long)
    fixtures = []
    path.mode = "existing"
    for offset in offsets:
        state, logits = prefill(model, prompt_batch(tokens, offset, prefix, batch))
        saved = [(layer.keys.cpu(), layer.values.cpu()) for layer in state.cache.layers]
        fixtures.append((state.token.cpu(), saved))
        del state, logits

    def restore(address):
        token, layers = fixtures[address]
        incoming.copy_(token)
        for pair, (keys, values) in zip(backing, layers, strict=True):
            pair[0, ..., :prefix, :].copy_(keys)
            pair[1, ..., :prefix, :].copy_(values)
        backing[..., prefix, :].fill_(float("nan"))

    def forward():
        state = Cohort(incoming, bind_cache(backing, prefix))
        logits = advance(model, state)
        return state, logits

    restore(0)
    memory, graphs = {}, {}
    for mode in MODES:
        path.mode = mode
        warm = forward()
        del warm
        result, stats = measure(forward, mode, False, True)
        memory[mode] = {key: v for key, v in stats.items() if key.endswith("_bytes")}
        del result
    for mode in (MODES if batch % 3 else MODES[::-1]):
        path.mode = mode
        graphs[mode] = capture(forward)
    for iteration, address in enumerate((0, 1, 0)):
        path.mode = "existing"
        restore(address)
        reference = prefill_digest(*forward())
        for graph, output in graphs.values():
            restore(address)
            graph.replay()
            assert prefill_digest(*output) == reference
        if iteration == 2:
            continue
        rng = random.Random(1121 + address)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for sample in range(12):
            modes = list(MODES)
            rng.shuffle(modes)
            for mode in modes:
                graph, _ = graphs[mode]
                start.record()
                for _ in range(8):
                    graph.replay()
                end.record()
                end.synchronize()
                measured = start.elapsed_time(end) * 1000 / 8
                yield dict(batch=batch, prefix=prefix, offset=offsets[address], eager_memory_offset=offsets[0],
                           sample=sample, mode=mode, decode_us=measured, tokens_per_s=batch * 1e6 / measured,
                           route_block=path.tile, assignments=batch * cfg.num_experts_per_tok,
                           same_logits_and_kv=True, **memory[mode])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=(1, 8, 64, 96, 128))
    parser.add_argument("--offsets", type=int, nargs=2, default=(153600, 198656))
    parser.add_argument("--prefix", type=int, default=64)
    parser.add_argument("--block", type=int, choices=(128, 256, 512), default=256)
    args = parser.parse_args()
    span = max(args.batches) * args.prefix
    if (min(args.prefix, *args.batches) <= 0 or min(args.offsets) < 0
            or abs(args.offsets[0] - args.offsets[1]) < span):
        parser.error("Use positive batch and prefix sizes, with disjoint fixtures")
    model, tokens = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if args.prefix + 1 > model.config.max_position_embeddings:
        parser.error("The prefix and decode step must fit the model context")
    path = StableRouteExperts(model, args.block)
    rows = []
    for batch in args.batches:
        rows.extend(dict(model=model.config.model_type, **row)
                    for row in compare(model, path, tokens, args.offsets, batch, args.prefix))
        print(model.config.model_type, batch, "FP16 one-step decode and KV exact", flush=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
