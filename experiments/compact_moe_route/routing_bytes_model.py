"""Where routing bytes matter: training activations vs. stored routes.

Model 1: bytes autograd keeps per MoE layer for one training step, with a
grouped-GEMM SwiGLU expert block in BF16:
  gathered input   T*k*H*2   (saved for the FC1 weight gradient)
  FC1 output       T*k*2I*2  (gate and up, saved for SwiGLU backward)
  SwiGLU output    T*k*I*2   (saved for the FC2 weight gradient)
  expert output    T*k*H*2   (saved for the probability gradient in combine)
against the routing state each design keeps for backward:
  explicit         int64 gather index (index_select) + int32 slot-to-row map
  checkpoint       uint16 checkpoints + int32 ends; the router IDs are kept by
                   topk's autograd anyway, so they are borrowed
  checkpoint+map   checkpoint plus the int32 gather index saved by indexing x
Router logits, attention and the shared expert are left out. They only make
the routing share smaller.

Model 2: storing routes for every token and layer, as routing replay for RL
does. Routes recorded during rollouts are replayed in training. Bytes per
token per layer for int32 IDs, UInt8 IDs, fixed combinadic ranks (section 12)
and the window alphabet (section 14, measured mean). Checkpoints are not
needed for storage-only routes, because they can be rebuilt on load. The
window alphabet still needs each window's active-expert set, so it adds an
E-bit mask per 512-token window.
"""

import argparse
import csv
import json
import math
from pathlib import Path

MODELS = {
    # hidden, expert intermediate, experts, top_k, layers
    "granite": (1024, 512, 32, 8, 24),
    "qwen36": (2048, 512, 256, 8, 40),
}
# Mean window-alphabet bits per assignment at W512 from window-alphabet.csv (section 14).
ALPHABET_BITS = {"granite": 2.980, "qwen36": 5.679}


def training_rows(tokens, window=512):
    rows = []
    for model, (h, i, e, k, layers) in MODELS.items():
        routes = tokens * k
        activations = routes * (h * 2 + 2 * i * 2 + i * 2 + h * 2)
        windows = -(-tokens // window)
        checkpoint = 2 * e * (windows - 1) + 4 * e
        designs = {"explicit": routes * 8 + routes * 4, "checkpoint": checkpoint, "checkpoint+map": checkpoint + routes * 4}
        for name, nbytes in designs.items():
            rows.append({"model": model, "tokens": tokens, "design": name, "routing_bytes": nbytes,
                         "activation_bytes": activations, "routing_share": nbytes / (nbytes + activations),
                         "per_step_all_layers": nbytes * layers})
    return rows


def replay_rows(tokens):
    rows = []
    for model, (h, i, e, k, layers) in MODELS.items():
        per_token = {"int32": 4 * k, "uint8": k, "combinadic": math.ceil(math.log2(math.comb(e, k))) / 8,
                     "alphabet_w512": ALPHABET_BITS[model] * k / 8 + e / 8 / 512}
        for name, b in per_token.items():
            rows.append({"model": model, "tokens": tokens, "format": name, "bytes_per_token_layer": b,
                         "total_bytes": b * tokens * layers})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[2048, 16384, 65536])
    parser.add_argument("--replay-tokens", type=int, default=10**6)
    args = parser.parse_args()
    rows = [dict(kind="training", **r) for t in args.tokens for r in training_rows(t)]
    rows += [dict(kind="replay", **r) for r in replay_rows(args.replay_tokens)]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
