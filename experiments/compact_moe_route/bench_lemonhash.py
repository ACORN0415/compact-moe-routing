"""Replay Qwen routes through the official integer LeMonHash implementation."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


FIELDS = (
    "method", "index_bytes", "resident_index_bytes", "sort_cpu_us",
    "build_cpu_us", "select_cpu_us", "rank_cpu_us", "maps_equal",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(2048, 4096))
    parser.add_argument("--layers", type=int, nargs="+", default=(0, 19, 39))
    parser.add_argument("--offsets", type=int, nargs="+", default=(64,))
    parser.add_argument("--combine-topics", action="store_true")
    args = parser.parse_args()

    digest = hashlib.sha256()
    topics = defaultdict(list)
    with args.trace.open("rb") as raw:
        for line in raw:
            digest.update(line)
            row = json.loads(line)
            topics[row["topic"]].append([row["layers"][layer] for layer in args.layers])
    topic_groups = [(topic, (topic,)) for topic in sorted(topics)]
    if args.combine_topics:
        topic_groups = [("combined", tuple(sorted(topics)))]

    with tempfile.TemporaryDirectory(prefix="moe-lemonhash-") as tmp, args.output.open("w", newline="") as out:
        route = Path(tmp) / "expert_ids.bin"
        fields = ("trace_sha256", "topic", "offset", "tokens", "layer", "experts", "top_k", *FIELDS)
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for label, topic_group in topic_groups:
            for offset in args.offsets:
                for length in args.tokens:
                    segments = [topics[topic][offset:offset + length] for topic in topic_group]
                    if offset < 0 or length < 1 or any(len(seg) != length for seg in segments):
                        raise ValueError(f"Invalid trace window for {label}")
                    for layer_index, layer_id in enumerate(args.layers):
                        payload = bytes(expert for segment in segments for token in segment for expert in token[layer_index])
                        if len(payload) != length * len(segments) * 8:
                            raise ValueError("Expected Qwen's eight expert IDs per token")
                        route.write_bytes(payload)
                        rows = subprocess.run(
                            [str(args.executable.resolve()), str(route), "256", "8"],
                            check=True, text=True, stdout=subprocess.PIPE,
                        ).stdout.splitlines()
                        for line in rows:
                            measured = dict(zip(FIELDS, next(csv.reader([line])), strict=True))
                            writer.writerow(dict(trace_sha256=digest.hexdigest(), topic=label, offset=offset,
                                                 tokens=length * len(segments), layer=layer_id, experts=256, top_k=8,
                                                 **measured))


if __name__ == "__main__":
    main()
