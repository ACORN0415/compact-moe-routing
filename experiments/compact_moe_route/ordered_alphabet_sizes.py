"""Sizes of slot-order-preserving ID codes that use each window's active experts.

The checkpoint route reads the router's IDs, so the IDs are its largest
resident part. These codes keep every token's slot order (strictly lossless)
and stay fixed-width inside a window, so any token can be read directly:

  packed      ceil(log2 E) bits per slot (control)
  slot        ceil(log2 a_w) bits per slot, an index into the window's
              a_w active experts
  tuple       ceil(log2 P(a_w, k)) bits per token, the rank of the ordered
              k-tuple of distinct experts among the window's active experts
              (P(a, k) = a! / (a - k)!)

The active set costs one E-bit mask per window. The alphabet window is
independent of the checkpoint window. Bits per assignment are totalled over
all cases; the section-9 count bound for the same window is printed beside
them.
"""

import argparse
import csv
import math
from pathlib import Path

import torch

from experiments.compact_moe_route.adaptive_codes import load_qwen_full, presence
from experiments.compact_moe_route.id_entropy import load_granite


def ceil_log2(n):
    return (n - 1).bit_length() if n > 1 else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--windows", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512])
    args = parser.parse_args()
    rows = []
    for source in (load_qwen_full(args.qwen), load_granite(args.granite)):
        for model, layer, part, ids, experts in source:
            tokens, k = ids.shape
            x = presence(ids, experts)
            for w in args.windows:
                slot = tup = count_bound = 0.0
                active_sum = 0
                windows = -(-tokens // w)
                for start in range(0, tokens, w):
                    n = min(w, tokens - start)
                    a = int(x[start:start + n].any(0).sum())
                    active_sum += a
                    slot += n * k * ceil_log2(a)
                    tup += n * ceil_log2(math.perm(a, k))
                    counts = torch.bincount(ids[start:start + n].reshape(-1).long(), minlength=experts)
                    count_bound += (math.lgamma(n * k + 1) - sum(math.lgamma(c + 1) for c in counts.tolist())) / math.log(2)
                rows.append({"model": model, "layer": layer, "part": part, "tokens": tokens, "experts": experts,
                             "top_k": k, "window": w, "mean_active": active_sum / windows,
                             "packed_bits": tokens * k * ceil_log2(experts), "slot_bits": slot, "tuple_bits": tup,
                             "mask_bits": windows * experts, "count_bound_bits": count_bound})
            print(model, layer, part, flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for model in ("qwen36", "granite"):
        for w in args.windows:
            sel = [r for r in rows if r["model"] == model and r["window"] == w]
            n = sum(r["tokens"] * r["top_k"] for r in sel)
            total = lambda key: sum(r[key] for r in sel) / n
            print(f"{model:8} w={w:4} active {sum(r['mean_active'] for r in sel) / len(sel):6.1f} "
                  f"packed {total('packed_bits'):.3f} slot {total('slot_bits'):.3f} tuple {total('tuple_bits'):.3f} "
                  f"mask {total('mask_bits'):.3f} slot+mask {total('slot_bits') + total('mask_bits'):.3f} "
                  f"tuple+mask {total('tuple_bits') + total('mask_bits'):.3f} count bound {total('count_bound_bits'):.3f}")


if __name__ == "__main__":
    main()
