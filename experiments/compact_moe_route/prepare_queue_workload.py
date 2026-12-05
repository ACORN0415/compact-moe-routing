"""Export the exact WikiText prompt IDs and output quotas for an engine comparison."""

import argparse
import json
from math import isfinite
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", required=True)
    parser.add_argument("--output-lengths", type=int, nargs="+", required=True)
    parser.add_argument("--arrival-ms", type=float, nargs="+")
    args = parser.parse_args()
    if (args.offset < 0 or min(*args.prompt_lengths, *args.output_lengths) < 1
            or len(args.prompt_lengths) != len(args.output_lengths)):
        parser.error("Use a valid offset and one positive input and output length per request")
    if args.arrival_ms is not None and (
        len(args.arrival_ms) != len(args.prompt_lengths) or sorted(args.arrival_ms) != args.arrival_ms
        or any(not isfinite(time) or time < 0 for time in args.arrival_ms)
    ):
        parser.error("Use one finite, nonnegative, ordered arrival time per request")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    end = args.offset + sum(args.prompt_lengths)
    ids = tokenizer(text, truncation=True, max_length=end).input_ids
    if len(ids) != end:
        raise ValueError("The corpus is shorter than the requested prompt windows")
    start = args.offset
    prompts = []
    for length in args.prompt_lengths:
        prompts.append(ids[start:start + length])
        start += length
    payload = {"offset": args.offset, "prompts": prompts, "outputs": args.output_lengths}
    if args.arrival_ms is not None:
        payload["arrival_ms"] = args.arrival_ms
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
