"""Replay Qwen routing with the checkpoint expert matrices and controlled activations."""

import argparse
import csv
import hashlib
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from experiments.compact_moe_route.bench_bitmap import compare
from experiments.compact_moe_route.check_cutoffs import qwen_cases


REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
CHECKPOINT = f"https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/{REVISION}"
LAYER = 19
# The offsets include each shard's 8-byte header length and JSON header.
EXPERT_TENSORS = (
    ("gate_up_proj", 12, 2281703304, (256, 1024, 2048),
     "c564b3221db76710360e1e9793a1d8ee88bb6d7a36e047ef905ceb752a117d9b"),
    ("down_proj", 13, 1089111504, (256, 2048, 512),
     "c4f84329634d58318f1f583fb9ec7dc02b4371ac87283313ad3da80ad767af13"),
)


def verify_tensor(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected tensor size for {path}")
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint checksum for {path}")


def fetch_tensor(directory, spec):
    name, shard, offset, shape, digest = spec
    path = directory / f"layer-{LAYER}-{name}.bf16"
    size = 2 * shape[0] * shape[1] * shape[2]
    if path.exists():
        verify_tensor(path, size, digest)
        return path

    temporary = path.with_suffix(".part")
    chunk = 32 * 1024 * 1024
    with temporary.open("a+b") as output:
        start = min(output.tell() // chunk * chunk, size)
        output.truncate(start)
        for position in range(start, size, chunk):
            length = min(chunk, size - position)
            low, high = offset + position, offset + position + length - 1
            url = f"{CHECKPOINT}/model-{shard:05d}-of-00026.safetensors?download=true&range={low}-{high}"
            request = Request(url, headers={"Range": f"bytes={low}-{high}", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=60) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                    f"bytes {low}-{high}/"
                ):
                    raise ValueError(f"Server did not return the requested tensor range for {name}")
                remaining = length
                while remaining:
                    block = response.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise EOFError(f"Truncated tensor range for {name}")
                    output.write(block)
                    remaining -= len(block)
    try:
        verify_tensor(temporary, size, digest)
    except ValueError:
        temporary.unlink()
        raise
    temporary.replace(path)
    return path


def load_expert(directory, spec):
    name, _, _, shape, _ = spec
    path = directory / f"layer-{LAYER}-{name}.bf16"
    count = shape[0] * shape[1] * shape[2]
    if path.stat().st_size != 2 * count:
        raise ValueError(f"Unexpected tensor size for {path}")
    weights = torch.from_file(str(path), dtype=torch.bfloat16, size=count).view(shape)
    return weights.to(device="cuda", dtype=torch.float16).transpose(1, 2)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("tensor_cache", type=Path)
    parser.add_argument("--sizes", type=int, choices=(2048, 4096, 12288), nargs="+", default=(2048, 4096, 12288))
    parser.add_argument("--fetch-only", action="store_true", help="Download the two checkpoint tensor ranges without CUDA")
    parser.add_argument("--timing", action="store_true", help="Also measure execution times on a quiet GPU")
    parser.add_argument("--implicit-offsets", action="store_true", help="Use packed tree window and branch descriptors")
    parser.add_argument("--tree-budget-bits", type=float, help="Reserve this many assignment bits per slot")
    parser.add_argument("--checkpoint-windows", type=int, nargs="+", choices=(32, 64, 128, 256, 512), default=())
    parser.add_argument("--checkpoint-fused", action="store_true")
    parser.add_argument("--packed-checkpoints", action="store_true")
    parser.add_argument("--adaptive-checkpoints", action="store_true")
    parser.add_argument("--promotion-divisors", type=int, nargs="+", choices=(8, 16, 32), default=())
    parser.add_argument("--shared-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--tile-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--coverage-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--exchange-patch-divisors", type=int, nargs="+", choices=(8, 12, 16, 24, 32), default=())
    parser.add_argument("--anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--balanced-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--shifted-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--byte-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--tail-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--grouped-anchor-budget-eighths", type=int, nargs="+", choices=(5, 6, 7), default=())
    parser.add_argument("--inline-anchor-groups", action="store_true",
                        help="Also compare inline group counts for 10 to 63 experts")
    args = parser.parse_args()
    if args.inline_anchor_groups and not args.grouped_anchor_budget_eighths:
        parser.error("--inline-anchor-groups requires --grouped-anchor-budget-eighths")
    if args.tree_budget_bits is not None and not math.isfinite(args.tree_budget_bits):
        parser.error("--tree-budget-bits requires a finite budget")
    if args.checkpoint_fused and not (args.checkpoint_windows or args.packed_checkpoints or
                                     args.adaptive_checkpoints or args.promotion_divisors or args.shared_patch_divisors
                                     or args.tile_patch_divisors or args.coverage_patch_divisors or args.exchange_patch_divisors
                                     or args.anchor_budget_eighths or args.balanced_anchor_budget_eighths
                                     or args.shifted_anchor_budget_eighths or args.byte_anchor_budget_eighths
                                     or args.tail_anchor_budget_eighths or args.grouped_anchor_budget_eighths):
        parser.error("--checkpoint-fused requires a checkpoint layout")
    if args.fetch_only:
        args.tensor_cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as workers:
            for path in workers.map(lambda spec: fetch_tensor(args.tensor_cache, spec), EXPERT_TENSORS):
                print(path, flush=True)
        return

    torch.backends.cuda.matmul.allow_tf32 = False
    weights = tuple(load_expert(args.tensor_cache, spec) for spec in EXPERT_TENSORS)
    writer = None
    for _, topic, offset, layer, ids, experts in qwen_cases(args.qwen_trace):
        if layer != LAYER or len(ids) not in args.sizes:
            continue
        generator = torch.Generator(device="cuda").manual_seed(47)
        activations = torch.randn((len(ids), weights[0].shape[1]), device="cuda", dtype=torch.float16, generator=generator)
        logits = torch.randn(ids.shape, device="cuda", dtype=torch.float32, generator=generator)
        inputs = (activations, torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32), logits.softmax(-1))
        for measured in compare(inputs, weights, 47, False, (), quotient_bits=(2,), bitmap_cutoffs=(4,),
                                tree_windows=(2048, 16384), allocation_only=not args.timing, batched_timing=True,
                                tree_implicit_offsets=args.implicit_offsets, tree_budget_bits=args.tree_budget_bits,
                                checkpoint_windows=args.checkpoint_windows, checkpoint_fused=args.checkpoint_fused,
                                packed_checkpoints=args.packed_checkpoints, adaptive_checkpoints=args.adaptive_checkpoints,
                                promotion_divisors=args.promotion_divisors,
                                shared_patch_divisors=args.shared_patch_divisors, tile_patch_divisors=args.tile_patch_divisors,
                                coverage_patch_divisors=args.coverage_patch_divisors,
                                exchange_patch_divisors=args.exchange_patch_divisors,
                                anchor_budget_eighths=args.anchor_budget_eighths,
                                balanced_anchor_budget_eighths=args.balanced_anchor_budget_eighths,
                                shifted_anchor_budget_eighths=args.shifted_anchor_budget_eighths,
                                byte_anchor_budget_eighths=args.byte_anchor_budget_eighths,
                                tail_anchor_budget_eighths=args.tail_anchor_budget_eighths,
                                grouped_anchor_budget_eighths=args.grouped_anchor_budget_eighths,
                                inline_anchor_groups=args.inline_anchor_groups):
            row = {"model": "qwen3.6", "sample": topic, "offset": offset, "tokens": len(ids),
                   "layer": layer, "experts": experts, "activation_input": "synthetic", **measured}
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
