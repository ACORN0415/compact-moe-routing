"""Backward lookups of the combine for each strictly lossless route.

One call computes grad_source and grad_probs from the upstream gradient. The
mixed-array result is checked against torch autograd (grad_source bitwise,
grad_probs to the probability dtype's precision, because autograd sums in
another order), and
every other format must match the mixed-array result bitwise. Timing uses
the paired method of bench_prob_order.
"""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route import backward_route, packed_checkpoint_route, prob_order_route
from experiments.compact_moe_route.bench import bytes_used
from experiments.compact_moe_route.bench_checkpoint_route import preparations, stable_maps
from experiments.compact_moe_route.bench_prob_order import paired
from experiments.compact_moe_route.bench_routing_storage import maps
from experiments.compact_moe_route.check_prob_order import cases
from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints


def autograd_reference(source, grad_out, inverse, probs):
    tokens, top_k = probs.shape
    s = source.float().requires_grad_()
    p = probs.float().requires_grad_()
    with torch.enable_grad():
        out = (s[inverse.long()].view(tokens, top_k, -1) * p[:, :, None]).sum(1)
        out.backward(grad_out.float())
    return s.grad, p.grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("granite_route", type=Path)
    parser.add_argument("--jetmoe", type=Path)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()
    writer = None
    granite = {f"{s}{l}" for s in ("development", "validation") for l in (0, 11, 23)}
    for model, sample, kind, ids, probs, experts, hidden in cases(args.qwen_trace, args.granite_route, args.jetmoe):
        if kind not in ("real", "softmax") or ids.shape[0] < 2048 or model == "synthetic":
            continue
        if model == "granite" and sample not in granite:
            continue
        hidden = 1024 if model == "granite" else 2048
        with torch.inference_mode():
            ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
            tokens, top_k = ids.shape
            g = torch.Generator(device="cuda").manual_seed(23)
            source = torch.randn(ids.numel(), hidden, device="cuda", dtype=torch.float16, generator=g)
            grad_out = torch.randn(tokens, hidden, device="cuda", dtype=torch.float16, generator=g)
            window = args.window
            prepared = {k: v() for k, v in preparations(ids, experts, (window,)).items()
                        if k in ("mixed_arrays", "sampled_bidir", "cutoff_rounded", "cutoff_ef16")}
            mixed, cutoff = prepared["mixed_arrays"], prepared["cutoff_ef16"]
            narrow = ids.to(torch.uint8)
            checkpoint = prepare_checkpoints(narrow, experts, window_tokens=window)
            words, packed_route = packed_checkpoint_route.prepare_packed_checkpoints(ids, experts, window_tokens=window)
            _, cutoff_rank = maps(ids, cutoff)
            _, rounded_rank = maps(ids, prepared["cutoff_rounded"])
            _, bitmap_rank = maps(narrow, prepared["sampled_bidir"])
            calls = {
                "mixed_arrays": partial(backward_route.backward_inverse, source, grad_out, mixed.inverse, probs),
                "mixed_arrays#control": partial(backward_route.backward_inverse, source, grad_out, mixed.inverse, probs),
                "sampled_bidir": lambda: backward_route.backward_inverse(source, grad_out, bitmap_rank(), probs),
                "cutoff_rounded": lambda: backward_route.backward_inverse(source, grad_out, rounded_rank(), probs),
                "cutoff_ef16": lambda: backward_route.backward_inverse(source, grad_out, cutoff_rank(), probs),
                f"checkpoint_{window}_uint8": partial(backward_route.backward_checkpoints, source, grad_out, narrow, probs,
                                                      checkpoint),
                f"checkpoint_{window}_packed": partial(backward_route.backward_checkpoints, source, grad_out, words, probs,
                                                       packed_route, packed=True),
            }
            resident = {"mixed_arrays": bytes_used(mixed), "mixed_arrays#control": bytes_used(mixed),
                        "cutoff_ef16": bytes_used(cutoff), "cutoff_rounded": bytes_used(prepared["cutoff_rounded"]),
                        "sampled_bidir": bytes_used(prepared["sampled_bidir"]) + narrow.nbytes,
                        f"checkpoint_{window}_uint8": narrow.nbytes + checkpoint.checkpoints.nbytes + checkpoint.offsets.nbytes,
                        f"checkpoint_{window}_packed": packed_checkpoint_route.resident_bytes(words, packed_route)}
            if experts <= 32:
                masked = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window,
                                                                   set_code="mask", tie_bits=True)
                calls["prob_order_mask_ties"] = partial(backward_route.backward_prob_order, source, grad_out, masked)
                resident["prob_order_mask_ties"] = prob_order_route.resident_bytes(masked, allocated=True)
                ranked = prob_order_route.prepare_prob_order_route(ids, probs, experts, window_tokens=window,
                                                                   set_code="ranked", tie_bits=True)
                calls["prob_order_ranked_ties"] = partial(backward_route.backward_prob_order, source, grad_out, ranked)
                resident["prob_order_ranked_ties"] = prob_order_route.resident_bytes(ranked, allocated=True)
            expected_source, expected_probs = calls["mixed_arrays"]()
            for name, call in calls.items():
                got_source, got_probs = call()
                assert torch.equal(got_source.view(torch.int16), expected_source.view(torch.int16)), name
                assert torch.equal(got_probs.view(torch.int16), expected_probs.view(torch.int16)), name
        reference_source, reference_probs = autograd_reference(source, grad_out, stable_maps(ids, experts)[2], probs)
        source_bitwise = torch.equal(reference_source.to(source.dtype).view(torch.int16), expected_source.view(torch.int16))
        probs_error = float(((expected_probs.float() - reference_probs).abs() / reference_probs.abs().clamp_min(1)).max())
        # grad_probs is rounded to the probability dtype (float16 or bfloat16), so allow one unit of its precision.
        assert source_bitwise and probs_error <= torch.finfo(probs.dtype).eps, (source_bitwise, probs_error)
        with torch.inference_mode():
            result = paired(calls, args.rounds, 4, 61)
        for name, (us, ratio, q1, q3) in result.items():
            row = dict(model=model, sample=sample, probabilities=kind, tokens=tokens, experts=experts, top_k=top_k,
                       hidden=hidden, window=window, method=name, resident_bytes=resident[name],
                       matches_mixed_bitwise=True, grad_source_matches_autograd_bitwise=source_bitwise,
                       grad_probs_max_relative_error=probs_error, backward_us=us, ratio=ratio, q1=q1, q3=q3)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()
        del source, grad_out, expected_source, reference_source
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
