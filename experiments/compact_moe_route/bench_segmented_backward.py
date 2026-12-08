"""Backward of the combine beyond 65,536 tokens, with rows recounted from segmented checkpoints.

One call computes grad_source and grad_probs from the upstream gradient.
The baseline reads the stored int32 slot-to-row map of mixed arrays; the
segmented route must match it bitwise. On the smallest case the baseline is
also checked against torch autograd (grad_source bitwise, grad_probs to
half precision because autograd sums in another order).
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route import backward_route, segmented_checkpoint_route as seg
from experiments.compact_moe_route.bench_backward import autograd_reference
from experiments.compact_moe_route.bench_segmented_checkpoints import paired, telemetry
from experiments.compact_moe_route.checkpoint_route import prepare_checkpoints
from experiments.compact_moe_route.id_entropy import load_granite
from moe_forward import prepare_route


def cases(qwen, granite):
    layers = torch.tensor([json.loads(line)["layers"] for line in qwen.read_text().splitlines()], dtype=torch.int32)
    stream = layers.permute(1, 0, 2).reshape(-1, layers.shape[-1])
    yield "qwen36", "layer19_12288_seg2048", layers[64:64 + 12288, 19].contiguous(), 256, 2048
    for tokens in (65536, 131072, 262144):
        yield "qwen36", f"layers_concat_{tokens}", stream[:tokens].contiguous(), 256, 65536
    parts = [ids for _, _, _, ids, _ in load_granite(granite)]
    yield "granite", f"layers_concat_{sum(len(p) for p in parts)}", torch.cat(parts).contiguous(), \
        next(iter(load_granite(granite)))[4], 65536


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    rows = []
    for model, sample, ids, experts, segment_tokens in cases(args.qwen, args.granite):
        ids = ids.cuda().contiguous()
        tokens, top_k = ids.shape
        g = torch.Generator(device="cuda").manual_seed(17)
        probs = torch.rand(ids.shape, device="cuda", generator=g).half()
        source = torch.randn(ids.numel(), args.hidden, device="cuda", dtype=torch.float16, generator=g)
        grad_out = torch.randn(tokens, args.hidden, device="cuda", dtype=torch.float16, generator=g)
        mixed = prepare_route(ids, experts, index_layout="mixed", kernel_sort=True)
        route = seg.prepare(ids, experts, segment_tokens=segment_tokens)
        calls = {"mixed_arrays": partial(backward_route.backward_inverse, source, grad_out, mixed.inverse, probs)}
        calls["mixed_arrays#control"] = calls["mixed_arrays"]
        calls["segmented"] = partial(seg.backward, source, grad_out, ids, probs, route)
        sizes = {"mixed_arrays": sum(t.nbytes for t in mixed if isinstance(t, torch.Tensor)),
                 "segmented": seg.resident_bytes(route)}
        sizes["mixed_arrays#control"] = sizes["mixed_arrays"]
        if tokens <= 65536:
            plain = prepare_checkpoints(ids, experts, window_tokens=512)
            calls["checkpoint_plain"] = partial(backward_route.backward_checkpoints, source, grad_out, ids, probs, plain)
            sizes["checkpoint_plain"] = plain.offsets.nbytes + plain.checkpoints.nbytes
        expected = calls["mixed_arrays"]()
        autograd = ""
        if tokens <= 16384:
            with torch.inference_mode(False):
                want_source, want_probs = autograd_reference(source.clone(), grad_out.clone(), mixed.inverse.clone(),
                                                             probs.clone())
            autograd = bool(torch.equal(expected[0], want_source.half())
                            and torch.allclose(expected[1].float(), want_probs, rtol=2e-3, atol=2e-2))
        equal = {}
        for name, call in calls.items():
            got = call()
            equal[name] = bool(torch.equal(got[0].view(torch.int16), expected[0].view(torch.int16))
                               and torch.equal(got[1].view(torch.int16), expected[1].view(torch.int16)))
            del got
        del expected
        start = telemetry()
        timing = paired(calls, args.rounds, args.repeats, 3)
        end = telemetry()
        for name in calls:
            us, ratio, q1, q3 = timing[name]
            rows.append(dict(model=model, sample=sample, tokens=tokens, experts=experts, top_k=top_k,
                             hidden=args.hidden, segment_tokens=segment_tokens, method=name,
                             bitwise_equal=equal[name], mixed_matches_autograd=autograd, resident_bytes=sizes[name],
                             backward_us=us, backward_ratio=ratio, q1=q1, q3=q3, gpu_start=start, gpu_end=end))
            print(rows[-1], flush=True)
        del source, grad_out, probs, calls
        torch.cuda.empty_cache()
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(not r["bitwise_equal"] for r in rows))


if __name__ == "__main__":
    main()
