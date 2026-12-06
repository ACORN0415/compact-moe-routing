"""Measure exact KV restoration from prefill activations and pinned host KV."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F
from transformers.models.olmoe.modeling_olmoe import rotate_half

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_decode_workspace import load_inputs, prompt_batch
from experiments.compact_moe_route.bench_kv_graph_capacity import bind_cache, prefill_digest
from experiments.compact_moe_route.bench_model import ExpertPath
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_serving_workspace import Cohort, advance, prefill


def capture(function, stream, *, pool=None):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        function()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, pool=pool):
        function()
    return graph


def store_inputs(layers, snapshots):
    stack = ExitStack()
    for layer, destination in zip(layers, snapshots, strict=True):
        def save(module, args, kwargs, destination=destination):
            destination.copy_(kwargs["hidden_states"])

        handle = layer.self_attn.register_forward_pre_hook(save, with_kwargs=True)
        stack.callback(handle.remove)
    return stack


def pack_projections(layers):
    packed = []
    for layer in layers:
        key, value = layer.self_attn.k_proj, layer.self_attn.v_proj
        if key.bias is not None or value.bias is not None or key.weight.shape != value.weight.shape:
            raise ValueError("Packed restore expects equally sized, bias-free projections")
        weight = torch.cat((key.weight, value.weight), dim=0)
        key.weight, value.weight = (torch.nn.Parameter(view, requires_grad=False) for view in weight.chunk(2))
        packed.append(weight)
    return packed


def rebuild_block(layers, snapshots, rotary, destination, weights=None):
    cos, sin = (tensor.unsqueeze(1) for tensor in rotary)
    dimension = destination.shape[-1]
    for index, (layer, hidden, output) in enumerate(zip(layers, snapshots, destination, strict=True)):
        attention = layer.self_attn
        shape = (*hidden.shape[:-1], -1, dimension)
        if weights is None:
            key, value = attention.k_proj(hidden), attention.v_proj(hidden)
        else:
            key, value = F.linear(hidden, weights[index]).chunk(2, dim=-1)
        if hasattr(attention, "k_norm"):
            key = attention.k_norm(key)
        clip = getattr(attention.config, "clip_qkv", None)
        if clip is not None:
            key.clamp_(-clip, clip)
            value.clamp_(-clip, clip)
        key = key.view(shape).transpose(1, 2)
        output[0].copy_((key * cos) + (rotate_half(key) * sin))
        output[1].copy_(value.view(shape).transpose(1, 2))


def event_sample(graph):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin = perf_counter()
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end), (perf_counter() - begin) * 1000


def sample_address(model, prompt, block, prefix, blocks, offset, budget, packed_weights):
    config = model.config
    layers = model.model.layers
    dimension = model.model.layers[0].self_attn.head_dim
    device, dtype = model.device, model.dtype
    shape = (len(layers), 2, 1, config.num_key_value_heads)
    active = torch.empty((*shape, prefix + block + 2, dimension), device=device, dtype=dtype)
    terminal = active[..., prefix:prefix + block, :]
    hidden_bytes = len(layers) * block * config.hidden_size * active.element_size()
    if prefix:
        state, _ = prefill(model, prompt[:, :prefix])
        for pair, layer in zip(active, state.cache.layers, strict=True):
            pair[0, ..., :prefix, :].copy_(layer.keys)
            pair[1, ..., :prefix, :].copy_(layer.values)
        del state, _
    suffix = prompt[:, prefix:prefix + block].contiguous()
    token = torch.empty((1, 1), device=device, dtype=torch.int64)

    def produce():
        state, _ = prefill(model, suffix, cache=bind_cache(active, prefix))
        token.copy_(state.token)

    produce()
    raw = terminal.contiguous()
    pinned = torch.empty_like(raw, device="cpu", pin_memory=True)
    pinned.copy_(raw)
    expected_token = token.clone()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if budget is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(budget / total, device)
    torch.cuda.reset_peak_memory_stats()
    producer = capture(produce, stream)
    producer_peak = torch.cuda.max_memory_allocated()
    producer_reserved = torch.cuda.max_memory_reserved()
    if budget is not None:
        assert producer_reserved <= budget
    snapshots = torch.empty((len(layers), 1, block, config.hidden_size), device=device, dtype=dtype)
    torch.cuda.reset_peak_memory_stats()
    with store_inputs(layers, snapshots):
        snapshot = capture(produce, stream, pool=producer.pool())
    snapshot_peak = torch.cuda.max_memory_allocated()
    snapshot_reserved = torch.cuda.max_memory_reserved()
    if budget is not None:
        assert snapshot_reserved <= budget
    assert_bitwise_equal(terminal, raw)
    assert torch.equal(token, expected_token)
    assert snapshots.nbytes == hidden_bytes
    position = torch.arange(prefix, prefix + block, device=device).unsqueeze(0)
    rotary = model.model.rotary_emb(snapshots[0], position)
    restored = torch.empty_like(raw)

    def verify_next():
        reference = Cohort(token.clone(), bind_cache(active, prefix + block))
        expected = [prefill_digest(reference, advance(model, reference)) for _ in range(2)]
        terminal.copy_(restored)
        candidate = Cohort(token.clone(), bind_cache(active, prefix + block))
        actual = [prefill_digest(candidate, advance(model, candidate)) for _ in range(2)]
        assert actual == expected

    restore = capture(lambda: rebuild_block(layers, snapshots, rotary, restored), stream)
    repeat = capture(lambda: rebuild_block(layers, snapshots, rotary, restored), stream, pool=restore.pool())
    from_host = capture(lambda: restored.copy_(pinned, non_blocking=True), stream)
    from_device = capture(lambda: restored.copy_(raw), stream)
    operations = {
        "producer_raw": producer,
        "producer_snapshot": snapshot,
        "restore_hidden": restore,
        "restore_hidden_repeat": repeat,
        "reload_pinned_raw": from_host,
        "copy_device_raw": from_device,
    }
    packed = None
    if packed_weights is not None:
        packed = capture(lambda: rebuild_block(layers, snapshots, rotary, restored, packed_weights), stream,
                         pool=restore.pool())
    peak = torch.cuda.max_memory_reserved()
    if budget is not None:
        assert peak <= budget
    if packed is not None:
        restored.fill_(float("nan"))
        packed.replay()
        differing = int((restored.view(torch.int16) != raw.view(torch.int16)).sum())
        print(f"packed_reference prefix={prefix} offset={offset} differing={differing}/{raw.numel()}", flush=True)
        if not differing:
            verify_next()
            operations["restore_hidden_packed"] = packed
    for graph in (restore, repeat, from_host, from_device):
        restored.fill_(float("nan"))
        graph.replay()
        assert_bitwise_equal(restored, raw)
        verify_next()
    rng = Random(619 + offset + prefix)
    order = list(operations)
    samples = []
    for repeat_index in range(blocks):
        rng.shuffle(order)
        for position_index, label in enumerate(order):
            gpu_ms, wall_ms = event_sample(operations[label])
            samples.append(dict(model=config.model_type, hidden_size=config.hidden_size,
                                block=block, prefix=prefix, offset=offset, repeat=repeat_index,
                                position=position_index, policy=label, kv_bytes=raw.nbytes,
                                hidden_bytes=snapshots.nbytes, producer_peak_bytes=producer_peak,
                                producer_reserved_bytes=producer_reserved, snapshot_peak_bytes=snapshot_peak,
                                snapshot_reserved_bytes=snapshot_reserved, all_graph_reserved_bytes=peak,
                                native_cap_bytes=budget, exact=True, gpu_ms=gpu_ms, wall_ms=wall_ms))
    return samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--prefixes", type=int, nargs="+", default=(0, 512))
    parser.add_argument("--offsets", type=int, nargs=2, default=(207872, 253952))
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--cap-mib", type=int)
    parser.add_argument("--pack-kv", action="store_true",
                        help="Compare one K/V GEMM with the original two, sharing the original weight bytes")
    args = parser.parse_args()
    if min(args.prefixes) < 0 or args.block <= 0 or args.repeats <= 0:
        parser.error("Use nonnegative prefixes and positive block and repeat counts")
    span = max(args.prefixes) + args.block
    if min(args.offsets) < 0 or abs(args.offsets[0] - args.offsets[1]) < span:
        parser.error("Use disjoint text windows")
    budget = None if args.cap_mib is None else args.cap_mib * (1 << 20)
    model, corpus = load_inputs(args.model, args.corpus, max(args.offsets) + span)
    if model.config.model_type not in ("olmoe", "granitemoe"):
        parser.error("Use a supported OLMoE or Granite attention implementation")
    if budget is not None and (torch.cuda.get_allocator_backend() != "native" or
                               not 0 < budget <= torch.cuda.get_device_properties(model.device).total_memory):
        parser.error("The inclusive cap requires the native allocator and a supported device memory size")
    ExpertPath(model, False)
    packed_weights = pack_projections(model.model.layers) if args.pack_kv else None
    rows = []
    for prefix in args.prefixes:
        for offset in args.offsets:
            prompt = prompt_batch(corpus, offset, prefix + args.block, 1)
            rows.extend(sample_address(model, prompt, args.block, prefix, args.repeats, offset, budget, packed_weights))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
