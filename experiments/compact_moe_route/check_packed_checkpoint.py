"""Check the checkpoint route that reads bit-packed IDs inside its lookup kernels.

For every case both maps must equal the stable sort and the combine must
equal the slot-order reference bitwise, for 128- and 512-token windows and
for the automatic and the widest lookup tiles.
"""

import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route import packed_checkpoint_route as packed
from experiments.compact_moe_route.bench_checkpoint_route import stable_maps
from experiments.compact_moe_route.check_prob_order import cases
from moe_forward import combine


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--jetmoe", type=Path)
    args = parser.parse_args()
    rows = []
    for model, sample, kind, ids, probs, experts, hidden in cases(args.qwen, args.granite, args.jetmoe):
        if kind not in ("real", "softmax"):
            continue
        ids, probs = ids.cuda().contiguous(), probs.cuda().contiguous()
        tokens, top_k = ids.shape
        expected = stable_maps(ids, experts)
        source = torch.randn(ids.numel(), hidden, device="cuda", dtype=probs.dtype,
                             generator=torch.Generator(device="cuda").manual_seed(17))
        reference = combine(source, expected[2], probs, token_tiles=True)
        out = torch.empty(ids.numel(), dtype=torch.int32, device="cuda")
        for window in (128, 512):
            words, route = packed.prepare_packed_checkpoints(ids, experts, window_tokens=window)
            for tile, word_prefix in [(t, w) for t in ("auto", min(window, 1 << ((1024 // top_k).bit_length() - 1)))
                                      for w in (False, True)]:
                checks = dict(
                    fc1_equal=torch.equal(packed.expand_packed(words, route, out, tokens, top_k, expert_order=True,
                                                               tile_tokens=tile, word_prefix=word_prefix), expected[1]),
                    rank_equal=torch.equal(packed.expand_packed(words, route, out, tokens, top_k, expert_order=False,
                                                                tile_tokens=tile, word_prefix=word_prefix), expected[2]),
                    combine_bitwise=torch.equal(packed.combine_packed(source, words, probs, route, word_prefix=word_prefix)
                                                .view(torch.int16), reference.view(torch.int16)),
                    offsets_equal=torch.equal(route.offsets, expected[0]))
                rows.append(dict(model=model, sample=sample, tokens=tokens, experts=experts, top_k=top_k, window=window,
                                 tile_tokens=tile, word_prefix=word_prefix, id_bits=packed.id_bits(experts),
                                 resident_bytes=packed.resident_bytes(words, route),
                                 uint8_ids_plus_checkpoints=ids.numel() + route.checkpoints.nbytes + route.offsets.nbytes,
                                 **checks, all_equal=all(checks.values())))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows; failures:", sum(not r["all_equal"] for r in rows))


if __name__ == "__main__":
    main()
