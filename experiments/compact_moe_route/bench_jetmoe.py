"""Replay the first native top-2 expert layer of the public JetMoE-8B checkpoint."""

import argparse
import csv
import json
import shutil
import struct
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, JetMoeConfig
from transformers.models.jetmoe.modeling_jetmoe import JetMoeModel, JetMoeRotaryEmbedding

from experiments.compact_moe_route.bench_bitmap import compare
from experiments.compact_moe_route.bench_checkpoint import WINDOWS


REVISION = "d8fd02ccf7911aa8148a63c7984ffd2e465b0352"
MODEL_BASE = f"https://huggingface.co/jetmoe/jetmoe-8b/resolve/{REVISION}"
SHARD = f"{MODEL_BASE}/model-00001-of-00004.safetensors"


def fetch_range(first, last, part):
    request = Request(f"{SHARD}?download=true&part={part}", headers={"Range": f"bytes={first}-{last}"})
    response = urlopen(request, timeout=60)
    if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {first}-{last}/"):
        response.close()
        raise RuntimeError("JetMoE download did not return the requested byte range")
    return response


def download_prefix(model_path):
    """Fetch only the embeddings and first layer from the checkpoint's first shard."""
    model_path.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        if not (model_path / filename).is_file():
            with urlopen(f"{MODEL_BASE}/{filename}", timeout=60) as response:
                (model_path / filename).write_bytes(response.read())
    destination = model_path / "model.safetensors"
    if destination.is_file():
        return
    with fetch_range(0, 7, "headerlen") as response:
        length, = struct.unpack("<Q", response.read())
    with fetch_range(8, length + 7, "header") as response:
        header = json.load(response)
    prefix = {key: value for key, value in header.items()
              if key == "model.embed_tokens.weight" or key.startswith("model.layers.0.")}
    ranges = sorted(value["data_offsets"] for value in prefix.values())
    if not ranges or ranges[0][0] or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
        raise RuntimeError("Checkpoint tensors for the first layer no longer form a contiguous prefix")
    size = ranges[-1][1]
    encoded = json.dumps(prefix, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    temporary = destination.with_suffix(".part")
    with fetch_range(length + 8, length + 7 + size, "first-layer") as response, temporary.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        shutil.copyfileobj(response, out, length=1 << 20)
    if temporary.stat().st_size != 8 + len(encoded) + size:
        raise RuntimeError("Incomplete JetMoE checkpoint prefix")
    temporary.replace(destination)


class CaptureMoE(torch.nn.Module):
    def __init__(self, router):
        super().__init__()
        self.router = router
        self.inputs = None

    def forward(self, hidden):
        activation = hidden.flatten(0, 1).contiguous()
        logits = self.router.layer(activation).float()
        scores, ids = logits.topk(self.router.top_k, dim=1)
        probabilities = scores.softmax(dim=1).to(activation.dtype)
        self.inputs = activation, ids.contiguous(), probabilities.contiguous()
        return torch.zeros_like(hidden)


def load_prefix(model_path):
    raw = json.loads((model_path / "config.json").read_text())
    config = JetMoeConfig(
        vocab_size=raw["vocab_size"], hidden_size=raw["hidden_size"], num_hidden_layers=1,
        num_key_value_heads=raw["num_key_value_heads"], kv_channels=raw["kv_channels"],
        intermediate_size=raw["ffn_hidden_size"], max_position_embeddings=raw["n_positions"],
        activation_function=raw["activation_function"], num_local_experts=raw["moe_num_experts"],
        num_experts_per_tok=raw["moe_top_k"], rms_norm_eps=raw["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": raw["rope_theta"]},
    )
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = JetMoeModel(config)
    model.rotary_emb = JetMoeRotaryEmbedding(config)
    model.norm = torch.nn.Identity()
    capture = CaptureMoE(model.layers[0].mlp.router)
    model.layers[0].mlp = capture
    with safe_open(model_path / "model.safetensors", framework="pt") as checkpoint:
        model.load_state_dict({key: checkpoint.get_tensor("model." + key)
                               for key in model.state_dict()}, assign=True)
        weights = tuple(checkpoint.get_tensor(f"model.layers.0.mlp.{projection}_linear.weight").cuda().transpose(1, 2)
                        for projection in ("input", "output"))
    return model.eval().cuda(), capture, weights


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download-prefix", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", default=(512, 2048))
    parser.add_argument("--seeds", type=int, nargs="+", default=(47, 53))
    parser.add_argument("--plane-groups", type=int, nargs="+", choices=(32, 64), default=())
    parser.add_argument("--windowed-inverse", type=int, nargs="+", choices=(2, 4, 8), default=())
    args = parser.parse_args()
    if args.download_prefix:
        download_prefix(args.model)
    model, capture, weights = load_prefix(args.model)
    text = "\n\n".join(pq.read_table(args.corpus, columns=["text"])["text"].to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=max(WINDOWS.values()) + max(args.sizes)).input_ids.cuda()
    with args.output.open("w", newline="") as output:
        writer = None
        for split, offset in WINDOWS.items():
            for size in args.sizes:
                prompt = ids[:, offset:offset + size]
                if prompt.shape[-1] != size:
                    raise ValueError("Corpus too short for JetMoE replay")
                model(input_ids=prompt, use_cache=False)
                for seed in args.seeds:
                    for measured in compare(capture.inputs, weights, seed, upstream=False, blocks=(),
                                            sample_words=(8,), ticket_tiles=(128,), batched_timing=True,
                                            inverse_only=True, packed_inverse=True, ticket_byte_ends=True,
                                            plane_groups=args.plane_groups, windowed_inverse=args.windowed_inverse):
                        row = dict(model="jetmoe-8b", split=split, tokens=size, layer=0, seed=seed, **measured)
                        if writer is None:
                            writer = csv.DictWriter(output, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                output.flush()


if __name__ == "__main__":
    main()
