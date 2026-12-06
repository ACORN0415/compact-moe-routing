"""Time complete exact FP16 prefill with expert affinity and retired-input controls."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from random import Random

import torch
import triton

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_model import ExpertPath, measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_output_workspace_model import capture_range
from experiments.compact_moe_route.bench_prefill_affinity_gpu import _write_residual
from experiments.compact_moe_route.bench_serving_joint_experts import LayerwiseDecoder
from experiments.compact_moe_route.bench_serving_workspace import Cohort, prefill
from experiments.compact_moe_route.prefill_affinity_order import AffinityOrder
from experiments.compact_moe_route.retired_norm_workspace import plan_retired_norm, run_retired_norm
from experiments.compact_moe_route.workspace_output import plan_workspace, round_allocation, run_output_workspace


def compare(model, inputs, planner, args):
    cfg = model.config
    decoder = LayerwiseDecoder(model, args.block_m)
    experts, intermediate, hidden = decoder.layers[0][2][1].shape
    tokens = inputs[0].shape[1]
    shape = (tokens, hidden, intermediate, experts, cfg.num_experts_per_tok)
    budget = int(args.budget_mib*2**20)
    full = plan_workspace(*shape, args.panel_cols, budget, reuse=True)
    matched = plan_workspace(*shape, args.panel_cols, budget-round_allocation(2*tokens), reuse=True)
    retired = plan_retired_norm(*shape, min(tokens, 4096//shape[-1]), budget, "prefix")
    prompt = inputs[0].clone()
    heads = cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or hidden//cfg.num_attention_heads
    backing = torch.empty((len(decoder.layers), 2, 1, heads, tokens, head_dim),
                          device=model.device, dtype=model.dtype)
    methods = ["native_full", "native_repeat", "native_split", "retired_prefix", "identity", "affinity"]
    if args.only:
        methods = [args.only]

    def forward(method):
        cohort = Cohort(prompt, bind_cache(backing, 0))
        state = decoder.inputs(cohort)
        ordered = method in ("identity", "affinity")
        order = prompt.new_empty((tokens,), dtype=torch.uint16) if ordered else None
        if method == "identity":
            order.copy_(identity)
        plan = matched if ordered else full
        retired_call = method == "retired_prefix"
        external = backing.new_empty((retired if retired_call else plan).external_elements)
        if retired_call:
            maps = (prompt.new_empty((retired.route_capacity,), dtype=torch.uint16),
                    prompt.new_empty((experts,), dtype=torch.int32),
                    prompt.new_empty((retired.route_capacity,), dtype=torch.uint16))
        for layer, block, weights in decoder.layers:
            residual, (activation, ids, probs) = decoder.route(layer, block, state)
            residual_flat = residual.view(-1, hidden)
            scale = layer.residual_multiplier if decoder.granite else 1.0
            if retired_call:
                run_retired_norm(activation, ids, probs, weights, residual_flat,
                                 retired, args.block_m, scale, external, maps)
            else:
                if method == "affinity":
                    planner(ids, experts, order)
                output = run_output_workspace(activation, ids, probs, weights, plan, args.block_m,
                                              external_scratch=external, token_order=order,
                                              panel_mode="split_width" if method == "native_split" else "planned")
                _write_residual[(triton.cdiv(output.numel(), 256),)](
                    output, residual_flat, order, output.numel(), hidden, scale, 256,
                )
                del output
            state.hidden = residual
        return cohort, decoder.output(state, cohort, last_only=True)

    # The identity staging copy is part of its timing and its source is shared by all arms.
    identity = torch.arange(tokens, device=prompt.device, dtype=torch.int32).to(torch.uint16)

    def restore(address):
        prompt.copy_(inputs[address])
        backing.fill_(float("nan"))

    checks = []
    for address in (0, 1):
        restore(address)
        checks.append(prefill_digest(*prefill(model, prompt, cache=bind_cache(backing, 0))))

    def set_cap():
        if args.native_cap_mib is not None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(args.native_cap_mib * 2**20 / torch.cuda.mem_get_info()[1])

    def check_cap():
        if args.native_cap_mib is not None:
            assert torch.cuda.max_memory_reserved() <= args.native_cap_mib * 2**20

    eager = {}
    for method in methods:
        restore(0)
        result, stat = measure(lambda: forward(method), method, False, True)
        assert prefill_digest(*result) == checks[0]
        eager[method] = {f"eager_{k}": v for k, v in stat.items() if k.endswith("_bytes")}
        del result

    set_cap()
    torch.cuda.reset_peak_memory_stats()
    graphs = {}
    for method in methods:
        restore(0)
        graphs[method] = capture(lambda method=method: forward(method))
    capture_allocated = torch.cuda.max_memory_allocated()
    capture_reserved = torch.cuda.max_memory_reserved()
    check_cap()
    for address in (0, 1, 0):
        for graph, result in graphs.values():
            restore(address)
            graph.replay()
            assert prefill_digest(*result) == checks[address]

    rng = Random(3246)
    before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with capture_range(args.nsight):
        for repeat in range(args.blocks):
            for address in (repeat % 2, 1-repeat % 2):
                order = methods.copy()
                rng.shuffle(order)
                for position, method in enumerate(order):
                    graph, _ = graphs[method]
                    restore(address)
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    label = f"affinity-model/{cfg.model_type}/{args.offsets[address]}/{method}/{repeat}"
                    with torch.cuda.nvtx.range(label) if args.nsight else nullcontext():
                        before.record()
                        graph.replay()
                        after.record()
                        after.synchronize()
                    check_cap()
                    micros = before.elapsed_time(after)*1000
                    yield dict(model=cfg.model_type, tokens=tokens, layers=len(decoder.layers),
                               offset=args.offsets[address], repeat=repeat, position=position, method=method,
                               gpu_us=micros, tokens_per_s=tokens*1e6/micros, exact=1,
                               expert_budget_bytes=budget, configured_native_cap_mib=args.native_cap_mib,
                               capture_allocated_bytes=capture_allocated, capture_reserved_bytes=capture_reserved,
                               replay_base_allocated_bytes=base, replay_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                               replay_peak_reserved_bytes=torch.cuda.max_memory_reserved(), **eager[method])


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("library", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--budget-mib", type=float, required=True)
    cli.add_argument("--panel-cols", type=int, required=True)
    cli.add_argument("--tokens", type=int, default=2048)
    cli.add_argument("--block-m", type=int, choices=(16, 32), default=16)
    cli.add_argument("--offsets", type=int, nargs=2, default=(176128, 245760))
    cli.add_argument("--blocks", type=int, default=5)
    cli.add_argument("--nsight", action="store_true")
    cli.add_argument("--only", choices=("native_full", "native_split", "retired_prefix", "identity", "affinity"))
    cli.add_argument("--native-cap-mib", type=int)
    args = cli.parse_args()
    if args.native_cap_mib is not None and args.only is None:
        cli.error("Pass one method with --only to enforce its independent native reservation cap")
    if min(args.offsets) < 0 or abs(args.offsets[1]-args.offsets[0]) < args.tokens:
        cli.error("Pass two disjoint prompt offsets")
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets)+args.tokens)
    ExpertPath(model, False)
    inputs = [prompt_batch(corpus, offset, args.tokens, 1) for offset in args.offsets]
    planner = AffinityOrder(args.library)
    write_csv(args.output, list(compare(model, inputs, planner, args)))


if __name__ == "__main__":
    main()
