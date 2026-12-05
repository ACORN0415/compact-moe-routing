"""Check tile boundaries and changing CUDA Graph routes in the hybrid expert call."""

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal
from experiments.compact_moe_route.bench_prefill_decode_tile_capacity import expert_arms
from experiments.compact_moe_route.hybrid_expert_tiles import hybrid_experts, joint_sorted_inputs


def check(actual, expected):
    for observed, reference in zip(actual, expected, strict=True):
        assert_bitwise_equal(observed, reference)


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


if __name__ == "__main__":
    main()
