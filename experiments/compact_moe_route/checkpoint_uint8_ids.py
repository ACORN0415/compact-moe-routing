"""Time checkpoint lookups that read UInt8 router IDs instead of int32.

Sections 23-26 charge the checkpoint route for UInt8 IDs but time it on the
int32 tensor. This run times both in the same shuffled rounds and reports the
UInt8/int32 ratio per stage. Maps and combine outputs are checked first.
"""

import argparse
import csv
import random
import statistics
import sys
from functools import partial
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_checkpoint_route import stable_maps
from experiments.compact_moe_route.bench_routing_storage import capture_batched_timing
from experiments.compact_moe_route.check_prob_order import cases
from experiments.compact_moe_route.checkpoint_route import combine_checkpoints, expand_checkpoints, prepare_checkpoints
from moe_forward import combine


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("granite_route", type=Path)
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    writer = None
    for model, sample, kind, ids, probs, experts, hidden in cases(args.qwen_trace, args.granite_route):
        if kind not in ("real", "softmax") or ids.shape[0] < 2048:
            continue
        if model == "granite" and sample not in {f"{s}{l}" for s in ("development", "validation") for l in (0, 11, 23)}:
            continue
        hidden = 1024 if model == "granite" else 2048
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        narrow = ids.to(torch.uint8)
        expected = stable_maps(ids, experts)
        source = torch.randn(ids.numel(), hidden, device="cuda", dtype=torch.float16,
                             generator=torch.Generator(device="cuda").manual_seed(17))
        reference = combine(source, expected[2], probs, token_tiles=True)
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        for window in (128, 512):
            stages = {"prepare": {}, "select": {}, "rank": {}, "combine": {}}
            for label, tensor in (("int32", ids), ("uint8", narrow)):
                route = prepare_checkpoints(tensor, experts, window_tokens=window)
                stages["prepare"][label] = partial(prepare_checkpoints, tensor, experts, window_tokens=window)
                stages["select"][label] = partial(expand_checkpoints, tensor, route, out, expert_order=True, tile_tokens="auto")
                stages["rank"][label] = partial(expand_checkpoints, tensor, route, out, expert_order=False, tile_tokens="auto")
                stages["combine"][label] = partial(combine_checkpoints, source, tensor, probs, route)
                assert torch.equal(route.offsets, expected[0])
                assert torch.equal(stages["select"][label](), expected[1])
                assert torch.equal(stages["rank"][label](), expected[2])
                assert torch.equal(stages["combine"][label]().view(torch.int16), reference.view(torch.int16))
            row = dict(model=model, sample=sample, tokens=ids.shape[0], experts=experts, window=window, outputs_equal=True)
            for stage, calls in stages.items():
                timers = {k: capture_batched_timing(v, 8 if stage in ("prepare", "combine") else 32) for k, v in calls.items()}
                samples = {k: [] for k in timers}
                rng = random.Random(61)
                for _ in range(args.rounds):
                    order = list(timers)
                    rng.shuffle(order)
                    for k in order:
                        samples[k].append(timers[k]())
                ratios = sorted(u / i for u, i in zip(samples["uint8"], samples["int32"]))
                row.update({f"{stage}_int32_us": statistics.median(samples["int32"]),
                            f"{stage}_uint8_us": statistics.median(samples["uint8"]),
                            f"{stage}_ratio": statistics.median(ratios),
                            f"{stage}_q1": ratios[len(ratios) // 4], f"{stage}_q3": ratios[3 * len(ratios) // 4]})
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
