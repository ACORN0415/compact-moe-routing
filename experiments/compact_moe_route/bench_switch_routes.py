"""Replay top-1 routes at the first sparse encoder layer of google/switch-base-32."""

import argparse
import csv
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, SwitchTransformersConfig
from transformers.models.switch_transformers.modeling_switch_transformers import SwitchTransformersStack

from experiments.compact_moe_route.bench_bitmap import compare
from experiments.compact_moe_route.bench_checkpoint import WINDOWS
from experiments.compact_moe_route.bench_routing_storage import bucket_list_config, measure


class CaptureRouter(torch.nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router
        self.ids = None
        self.hidden = None
        self.probabilities = None

    def forward(self, hidden):
        # Use the model's top-1 selection before capacity would drop a route.
        chosen, probabilities, _ = self.router(hidden)
        self.ids = chosen.argmax(-1).reshape(-1, 1).contiguous()
        self.hidden = hidden.flatten(0, 1).contiguous()
        self.probabilities = probabilities.reshape(-1, 1).contiguous()
        return torch.zeros_like(hidden)


def load_prefix(model_path, capacity):
    config = SwitchTransformersConfig.from_pretrained(model_path, local_files_only=True)
    if config.encoder_sparse_step <= 1:
        raise ValueError("Expected the first sparse encoder layer at index 1")
    config.num_layers = 2
    config.expert_capacity = capacity
    config.use_cache = False
    with torch.device("meta"):
        encoder = SwitchTransformersStack(config)
    mlp = encoder.block[1].layer[1].mlp
    capture = CaptureRouter(mlp.router)
    encoder.block[1].layer[1].mlp = capture
    with safe_open(model_path / "model.safetensors", framework="pt") as checkpoint:
        keys = {}
        for key in encoder.state_dict():
            if key == "embed_tokens.weight":
                source = "shared.weight"
            elif key == "final_layer_norm.weight":
                # This normalization is applied after the captured router.
                keys[key] = torch.ones(config.d_model)
                continue
            else:
                source = "encoder." + key
            keys[key] = checkpoint.get_tensor(source)
    encoder.load_state_dict(keys, assign=True)
    return encoder.eval().cuda(), capture, config.num_experts


def load_experts(model_path, experts):
    prefix = "encoder.block.1.layer.1.mlp.experts"
    with safe_open(model_path / "model.safetensors", framework="pt") as checkpoint:
        return tuple(torch.stack([
            checkpoint.get_tensor(f"{prefix}.expert_{expert}.{projection}.weight").to(torch.float16)
            for expert in range(experts)
        ]).cuda().transpose(1, 2) for projection in ("wi", "wo"))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=(33, 128, 513, 2048))
    parser.add_argument("--seeds", type=int, nargs="+", default=(47, 53))
    parser.add_argument("--bucket-list", type=bucket_list_config, nargs="+", default=())
    parser.add_argument("--full-layer", action="store_true", help="Also replay FP16 FC1, ReLU, FC2 and combine")
    parser.add_argument("--staged-select", action="store_true", help="Time temporary FC1 token indices for bucket lists")
    parser.add_argument("--rank-codes", choices=("escape", "modulo", "exact"), nargs="+", default=())
    parser.add_argument("--ticket-tiles", choices=(32, 64, 128, 256), type=int, nargs="+", default=())
    parser.add_argument("--batched-timing", action="store_true")
    parser.add_argument("--ticket-output", action="store_true")
    parser.add_argument("--inverse-only", action="store_true")
    parser.add_argument("--packed-inverse", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    encoder, capture, experts = load_prefix(args.model, max(args.tokens))
    weights = load_experts(args.model, experts) if args.full_layer else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    corpus = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    ids = tokenizer(corpus, return_tensors="pt", truncation=True,
                    max_length=max(WINDOWS.values()) + max(args.tokens)).input_ids.cuda()
    if args.full_layer:
        torch.cuda.empty_cache()
    with args.output.open("w", newline="") as output:
        writer = None
        for split, offset in WINDOWS.items():
            for tokens in args.tokens:
                encoder(ids[:, offset:offset + tokens])
                route_ids = capture.ids
                if route_ids.shape != (tokens, 1):
                    raise ValueError("Corpus too short for Switch replay window")
                counts = torch.bincount(route_ids.flatten(), minlength=experts)
                active_experts, max_expert_tokens = int((counts > 0).sum()), int(counts.max())
                for seed in args.seeds:
                    if args.full_layer:
                        inputs = (capture.hidden.half(), route_ids, capture.probabilities)
                        rows = compare(inputs, weights, seed, upstream=False, blocks=(), sample_words=(8,),
                                       payload_tiles=(64, 256), bucket_lists=args.bucket_list, activation="relu", staged_select=args.staged_select,
                                       rank_codes=args.rank_codes, ticket_tiles=args.ticket_tiles,
                                       batched_timing=args.batched_timing, ticket_output=args.ticket_output,
                                       inverse_only=args.inverse_only, packed_inverse=args.packed_inverse)
                    else:
                        rows = measure(route_ids, experts, (8,), seed, (32, 64, 128, 256), args.bucket_list,
                                       batched_timing=bool(args.batched_timing or args.rank_codes or args.ticket_tiles),
                                       materialized_bitmap=bool(args.rank_codes or args.ticket_tiles),
                                       rank_codes=args.rank_codes, ticket_tiles=args.ticket_tiles)
                    for row in rows:
                        row = dict(split=split, tokens=tokens, experts=experts, top_k=1, seed=seed,
                                   active_experts=active_experts, max_expert_tokens=max_expert_tokens, **row)
                        if writer is None:
                            writer = csv.DictWriter(output, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                output.flush()


if __name__ == "__main__":
    main()
