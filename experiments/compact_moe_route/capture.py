"""Capture Granite router IDs from local WikiText prefill and cached decoding."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, local_files_only=True, attn_implementation="sdpa",
    ).eval().cuda()
    if model.config.model_type != "granitemoe":
        raise ValueError("Expected Granite MoE")
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    input_ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=6144).input_ids.cuda()
    batches = {}
    pending = []

    def record(_module, _inputs, outputs):
        pending.append((outputs[2].detach(), outputs[1].detach()))

    hooks = [layer.block_sparse_moe.router.register_forward_hook(record) for layer in model.model.layers]
    for split, offset in (("development", 0), ("validation", 3072)):
        for length in (32, 128, 512, 2048):
            sequence = input_ids[:, offset:offset + length]
            if sequence.shape[-1] != length:
                raise ValueError("Corpus must provide enough tokens for both disjoint split windows")
            result = model(sequence, use_cache=length == 128)
            batches[f"{split}/prefill-{length}"] = tuple((ids.cpu(), weights.cpu()) for ids, weights in pending)
            pending.clear()
            if length == 128:
                for step in range(4):
                    token = result.logits[:, -1].argmax(-1, keepdim=True)
                    result = model(token, past_key_values=result.past_key_values, use_cache=True)
                    batches[f"{split}/decode-{step}"] = tuple((ids.cpu(), weights.cpu()) for ids, weights in pending)
                    pending.clear()
    for hook in hooks:
        hook.remove()
    torch.save({"experts": model.config.num_local_experts, "hidden": model.config.hidden_size,
                "intermediate": model.config.intermediate_size, "batches": batches}, args.output)


if __name__ == "__main__":
    main()
