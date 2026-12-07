"""Decode throughput of segmented route streams in native C++.

Encodes the same streams as segmented_coder.py (Python reference encoder),
writes them with the model to a file, then runs native/route_decoder.cpp
with 1..N threads. One thread per segment group; segments are independent.
The decoder checks its output against the original routes.
"""

import argparse
import csv
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import torch

from experiments.compact_moe_route.adaptive_codes import presence, recent
from experiments.compact_moe_route.id_entropy import load_granite
from experiments.compact_moe_route.route_coder import Encoder
from experiments.compact_moe_route.segmented_codes import prior_table
from experiments.compact_moe_route.segmented_coder import code_segment

HERE = Path(__file__).parent


def export(path, sets, experts, history, top_k, rates, weight, segment):
    streams = []
    for s in range(0, len(sets), segment):
        encoder = Encoder()
        code_segment(sets[s:s + segment], experts, history, top_k, rates, weight, encoder=encoder)
        streams.append(encoder.finish())
    order = sorted(range(experts), key=lambda e: (-rates[e][0], e))
    with open(path, "wb") as f:
        f.write(struct.pack("<6i", experts, history, top_k, len(sets), segment, len(streams)))
        f.write(struct.pack("<d", weight))
        f.write(struct.pack(f"<{experts * (history + 1)}d", *[r for row in rates for r in row]))
        f.write(struct.pack(f"<{experts}i", *order))
        f.write(struct.pack(f"<{len(streams)}i", *map(len, streams)))
        for s in streams:
            f.write(s)
        f.write(struct.pack(f"<{len(sets) * top_k}i", *[e for row in sets for e in row]))
    return sum(map(len, streams)) + 4 * len(streams)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--granite", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True, help="compiled native/route_decoder.cpp")
    parser.add_argument("--segments", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 12])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--weight", type=float, default=64)
    args = parser.parse_args()
    granite = list(load_granite(args.granite))
    cases = [("granite", 2, a, b) for a in granite if a[2] == "development" and a[1] == 11
             for b in granite if b[2] == "validation" and b[1] == 11]
    rows = [json.loads(line)["layers"] for line in args.qwen.read_text().splitlines()]
    layers = torch.tensor(rows, dtype=torch.int16)
    half = layers.shape[0] // 2
    cases.append(("qwen36", 8, ("qwen36", 19, "first", layers[:half, 19].int(), 256),
                  ("qwen36", 19, "second", layers[half:, 19].int(), 256)))
    out = []
    for model, history, train, test in cases:
        experts, k = test[4], test[3].shape[1]
        xa = presence(train[3], experts)
        rates = prior_table(xa, recent(xa, history), history + 1).tolist()
        sets = test[3].sort(1).values.tolist()
        for segment in args.segments:
            with tempfile.NamedTemporaryFile(suffix=".bin") as f:
                nbytes = export(f.name, sets, experts, history, k, rates, args.weight, segment)
                for threads in args.threads:
                    result = json.loads(subprocess.run([str(args.decoder), f.name, str(threads), str(args.repeats)],
                                                       capture_output=True, text=True, check=True).stdout)
                    out.append({"model": model, "layer": test[1], "tokens": len(sets), "segment": segment,
                                "coded_bytes": nbytes, **result,
                                "assignments_per_second": result["tokens_per_second"] * k})
                    print(out[-1], flush=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
