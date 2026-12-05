"""Export the exact WikiText prompt IDs and output quotas for an engine comparison."""

import argparse
import json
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
    args = parser.parse_args()
    if (args.offset < 0 or min(*args.prompt_lengths, *args.output_lengths) < 1
            or len(args.prompt_lengths) != len(args.output_lengths)):
        parser.error("Use a valid offset and one positive input and output length per request")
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
    args.output.write_text(json.dumps({
        "offset": args.offset, "prompts": prompts, "outputs": args.output_lengths,
    }, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
