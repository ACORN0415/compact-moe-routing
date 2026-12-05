"""Check tile boundaries and changing CUDA Graph routes in the hybrid expert call."""

from itertools import product

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_kv_arena_workspace import KVArena
from experiments.compact_moe_route.bench_prefill_decode_tile_capacity import expert_arms
from experiments.compact_moe_route.bench_serving_hybrid_tiles import budgeted_experts
from experiments.compact_moe_route.hybrid_expert_tiles import hybrid_experts, joint_sorted_inputs


def check(actual, expected):
    for observed, reference in zip(actual, expected, strict=True):
        assert_bitwise_equal(observed, reference)


def check_windowed(primary, decode, weights, skips, separate, stream):
    activation, ids, _ = primary
    layers, capacity, guard = 3, 160, 16
    shape = (layers, 2, 1, 1, capacity, activation.shape[1])
    raw = activation.new_full((layers * 2 * capacity * activation.shape[1] + 2 * guard,), -17)
    storage = raw[guard:-guard].view(shape)
    keys = activation[None, None, :, :]
    scale = 0.21875

    def run(placement, donate):
        arena = KVArena(layers, capacity)
        arena.storage = storage
        results, geometry = [], []
        for index in range(layers):
            for target in arena.layer_storage(index, keys, keys):
                target.fill_(index + 1)
            current = activation.clone(), *primary[1:]
            inputs = tuple(skip.clone() for skip in skips) if donate else skips
            output, plan = budgeted_experts(current, decode, inputs, weights, 32, (48, 96, 128), arena, index,
                                            64 * 1024, placement, mapped=False, virtual=True, scale=scale,
                                            epilogue=True, donate_residual=donate)
            if donate:
                assert all(out.data_ptr() == src.data_ptr() for out, src in zip(output, inputs, strict=True))
            results.append(output)
            geometry.append(plan)
        return results, geometry

    captures = {}
    for placement, donate in product(("borrow", "external", "external_plan"), (False, True)):
        with torch.cuda.stream(stream):
            run(placement, donate)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs, geometry = run(placement, donate)
        captures[placement, donate] = graph, outputs
        expected_geometry = ([(32, 48)] * layers if placement == "external_plan" else
                             [(65, 96), (32, 128), (32, 48)])
        assert geometry == expected_geometry, (placement, geometry)

    for delta in (0, 3, -3):
        with torch.cuda.stream(stream):
            ids.copy_((ids + delta) % weights[0].shape[0])
            expected = tuple(skip + expert * scale
                             for skip, expert in zip(skips, separate(), strict=True))
            for graph, outputs in captures.values():
                raw.fill_(-17)
                graph.replay()
                for result in outputs:
                    check(result, expected)
                assert torch.all(raw[:guard] == -17) and torch.all(raw[-guard:] == -17)
                for index, layer in enumerate(storage):
                    assert torch.all(layer == index + 1)
    stream.synchronize()
    with torch.cuda.stream(stream):
        arena = KVArena(layers, capacity)
        arena.storage = storage
        for index in range(layers):
            arena.layer_storage(index, keys, keys)
        window = 32
        shifted = activation.new_zeros((activation.shape[0] + window, activation.shape[1]))
        current = shifted[:-window], *primary[1:]
        overlaps_next_window = shifted[window:], skips[1]
        try:
            budgeted_experts(current, decode, overlaps_next_window, weights, 32, (48, 96, 128), arena,
                             layers - 1, 64 * 1024, "borrow", mapped=False, virtual=True, scale=scale,
                             epilogue=True, donate_residual=True)
        except ValueError as error:
            assert "disjoint" in str(error)
        else:
            raise AssertionError("Donating into an unread expert window was accepted")
    stream.synchronize()
    print("Adaptive windows and residual donation preserve all rows, live KV and guards", flush=True)


def check_residual_pitches(primary, decode, weights, skips):
    primary = tuple(tensor[-1:] for tensor in primary)
    hidden = primary[0].shape[1]
    guard = 48
    first = primary[0].new_full((1, hidden + 2 * guard), -17)
    second = decode[0].new_full((decode[0].shape[0] + 2, hidden), -17)
    destinations = first[:, guard:-guard], second[1:-1]
    source = skips[0][-1:], skips[1]
    scale = 0.21875
    arms = expert_arms(primary, decode, weights, 32)
    expected = tuple(skip + expert * scale for skip, expert in zip(source, arms["separate_direct"](), strict=True))
    for project, width in product((hybrid_experts, joint_sorted_inputs), (None, 48)):
        for dest, ref in zip(destinations, source, strict=True):
            dest.copy_(ref)
        result = project(primary, decode, weights, 32, residuals=destinations, residual_scale=scale,
                         panel_width=width, donate_residual=True)
        check(result, expected)
        assert torch.all(first[:, :guard] == -17) and torch.all(first[:, -guard:] == -17)
        assert torch.all(second[0] == -17) and torch.all(second[-1] == -17)
    overlapping = decode[0].clone()
    for project in (hybrid_experts, joint_sorted_inputs):
        try:
            project(primary, decode, weights, 32, residuals=(overlapping[:1], overlapping), donate_residual=True)
        except ValueError as error:
            assert "disjoint" in str(error)
        else:
            raise AssertionError("Overlapping donated residual outputs were accepted")
    print("Residual donation preserves separate singleton and batched row pitches", flush=True)


def check_reclaimed_panels(stream):
    rows, batch, hidden, intermediate, experts, top_k = 65, 4, 1024, 64, 16, 8
    a = torch.randn((rows, hidden), device="cuda", dtype=torch.float16)
    d = torch.randn((batch, hidden), device="cuda", dtype=torch.float16)
    weights = (a.new_empty((experts, hidden, 2 * intermediate)).normal_(std=.125),
               a.new_empty((experts, intermediate, hidden)).normal_(std=.125))
    ids = torch.arange(top_k, device=a.device).expand(rows, -1).contiguous()
    d_ids = (ids[:batch] + torch.arange(batch, device=a.device)[:, None]) % experts
    probs = torch.softmax(torch.randn((rows, top_k), device=a.device), -1)
    d_probs = torch.softmax(torch.randn((batch, top_k), device=a.device), -1)
    residuals = torch.randn_like(a), torch.randn_like(d)
    reference = expert_arms((a, ids, probs), (d, d_ids, d_probs), weights, 32)["separate_direct"]
    scale = .21875
    keys = a[:, :16][None, None, :, :]

    def run(width, layers, combine_launch):
        arena = KVArena(layers, rows)
        layer_keys = a[:, :384][None, None, :, :] if layers > 1 else keys
        outputs, plans = [], []
        for index in range(layers):
            for target in arena.layer_storage(index, layer_keys, layer_keys):
                target.fill_(-17)
            result, plan = budgeted_experts((a.clone(), ids, probs), (d.clone(), d_ids, d_probs),
                                            tuple(skip.clone() for skip in residuals), weights, 32, width,
                                            arena, index, 256 * 1024, "borrow", mapped=False, virtual=True, scale=scale,
                                            epilogue=True, donate_residual=True, reuse_input_panel=True,
                                            combine_launch=combine_launch)
            outputs.append(result)
            plans.append(plan)
        return outputs, plans, arena.storage

    stream.wait_stream(torch.cuda.current_stream())
    captures = []
    geometries = ((128, 65, 1, (256, False)), (768, 32, 1, (256, False)),
                  (200, 65, 3, (256, False)), (200, 65, 3, (512, True)), (200, 65, 3, (128, True)))
    for width, expected_window, layers, combine_launch in geometries:
        with torch.cuda.stream(stream):
            run(width, layers, combine_launch)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            observed, plans, storage = run(width, layers, combine_launch)
        assert plans == [(expected_window, width)] * layers
        captures.append((graph, observed, storage))

    for delta in (0, 5, -5):
        with torch.cuda.stream(stream):
            ids.copy_((ids + delta) % experts)
            expected = tuple(skip + result * scale for skip, result in zip(residuals, reference(), strict=True))
            for graph, outputs, storage in captures:
                graph.replay()
                for observed in outputs:
                    check(observed, expected)
                assert torch.all(storage == -17)
    stream.synchronize()
    try:
        hybrid_experts((a, ids, probs), (d[:0], d_ids, d_probs), weights, 32, fill_tail=False,
                       residuals=(residuals[0], residuals[1][:0]), panel_width=128,
                       donate_residual=True, reuse_input_panel=True)
    except ValueError as error:
        assert "decode rows" in str(error)
    else:
        raise AssertionError("Empty decode activation admitted nonempty decode routing")
    arena = KVArena(1, rows)
    arena.layer_storage(0, keys, keys)
    try:
        budgeted_experts((a, ids, probs), (a[32:32 + batch], d_ids, d_probs), residuals, weights, 32,
                         768, arena, 0, 256 * 1024, "borrow", mapped=False, virtual=True,
                         scale=scale, epilogue=True, donate_residual=True, reuse_input_panel=True)
    except ValueError as error:
        assert "disjoint" in str(error)
    else:
        raise AssertionError("Reused decode activation overwrites unread prefill rows")
    aliased_probs = a.view(-1)[:ids.numel()].view_as(ids)
    try:
        hybrid_experts((a, ids, aliased_probs), (d, d_ids, d_probs), weights, 32, compact_grid=True,
                       residuals=residuals, panel_width=128, donate_residual=True, reuse_input_panel=True)
    except ValueError as error:
        assert "disjoint" in str(error)
    else:
        raise AssertionError("FC2 storage overlaps probabilities that are still live")
    print("Consumed normalization buffers support full and split FC2 panels without touching live KV", flush=True)


@torch.inference_mode()
def main():
    torch.manual_seed(21)
    tokens, batch, hidden, intermediate, top_k, experts = 65, 8, 128, 128, 8, 16
    wp = ((experts, hidden, 2 * intermediate), (experts, intermediate, hidden))
    weights = tuple(torch.randn(shape, device="cuda", dtype=torch.float16) / 12 for shape in wp)
    a = torch.randn(tokens, hidden, device="cuda", dtype=torch.float16)
    d = torch.randn(batch, hidden, device="cuda", dtype=torch.float16)
    prefill_ids = torch.arange(top_k, device="cuda").expand(tokens, -1).contiguous()
    decode_ids = (torch.arange(top_k, device="cuda") + torch.arange(batch, device="cuda")[:, None]) % experts
    prefill_probs = torch.softmax(torch.randn(tokens, top_k, device="cuda"), dim=-1)
    decode_probs = torch.softmax(torch.randn(batch, top_k, device="cuda"), dim=-1)
    decode = d, decode_ids, decode_probs

    for block in (16, 32):
        for length in (1, 15, 16, 17, 31, 32, 33, 65):
            arms = expert_arms((a[:length], prefill_ids[:length], prefill_probs[:length]), decode, weights, block,
                               include_mapped=True)
            reference = arms["separate_direct"]()
            for arm in arms.values():
                check(arm(), reference)
        print(f"M={block}: empty experts, exact tile boundaries and spills match FP16", flush=True)

    arms = expert_arms((a, prefill_ids, prefill_probs), decode, weights, 32, include_mapped=True)
    primary = a, prefill_ids, prefill_probs
    skips = torch.randn_like(a), torch.randn_like(d)
    for scale in (1.0, 0.21875):
        reference = tuple(skip + expert * scale for skip, expert in zip(skips, arms["separate_direct"](), strict=True))
        for mapped in (False, True):
            check(joint_sorted_inputs(primary, decode, weights, 32, mapped=mapped, residuals=skips,
                                      residual_scale=scale), reference)
            check(hybrid_experts(primary, decode, weights, 32, compact_grid=True, mapped=mapped, residuals=skips,
                                 residual_scale=scale), reference)
            for width in (48, 96):
                check(joint_sorted_inputs(primary, decode, weights, 32, mapped=mapped, residuals=skips,
                                          residual_scale=scale, panel_width=width), reference)
                check(hybrid_experts(primary, decode, weights, 32, compact_grid=True, mapped=mapped, residuals=skips,
                                     residual_scale=scale, panel_width=width), reference)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    captured = {}
    for name in ("no_cat_fill_tail", "virtual_joint_tiles", "joint_sorted_ids_only",
                 "virtual_joint_tiles_mapped", "joint_sorted_ids_only_mapped"):
        arm = arms[name]
        with torch.cuda.stream(stream):
            for _ in range(3):
                arm()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = arm()
        captured[name] = graph, out

    for change in (0, 5, -5):
        with torch.cuda.stream(stream):
            prefill_ids.copy_((prefill_ids + change) % experts)
            decode_ids.copy_((decode_ids - change) % experts)
            expected = arms["separate_direct"]()
            for graph, out in captured.values():
                graph.replay()
                check(out, expected)
    stream.synchronize()
    print("Separate-pointer joint routes match changed-input graph replays", flush=True)
    check_windowed(primary, decode, weights, skips, arms["separate_direct"], stream)
    check_residual_pitches(primary, decode, weights, skips)
    check_reclaimed_panels(stream)
    print("Column-major combine preserves multiple tiles and partial final panels", flush=True)


if __name__ == "__main__":
    main()
