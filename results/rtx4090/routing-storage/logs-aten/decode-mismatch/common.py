"""Shared helpers for the 16-sequence decode mismatch investigation (RTX 4090, 2026-12-09)."""
import copy
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from experiments.compact_moe_route import bench_aten_model  # noqa: F401  registers the fork implementations

ROOT = Path("/home/devel/Projects/compact-moe-routing")
MODEL = ROOT / "results/local/granite-input/model"
TOKENS = ROOT / "results/local/rtx4090-inputs/wikitext-tokens-3080like.pt"
OUT = ROOT / "results/rtx4090/routing-storage/logs-aten/decode-mismatch"
BF16_NAMES = ("eager", "grouped_mm", "batched_mm", "sort_map_combine", "checkpoint_maps", "moe_checkpoint")


def use(model, name):
    """Same switch as bench_aten_model.main.use."""
    model.config._experts_implementation = name
    for module in model.modules():
        if hasattr(module, "_experts_implementation"):
            module._experts_implementation = name
        if getattr(module, "config", None) is not None and hasattr(module.config, "_experts_implementation"):
            module.config._experts_implementation = name


def load():
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    stream = torch.load(TOKENS).cuda()
    return model, stream


def cast_cache(cache, dtype):
    out = copy.deepcopy(cache)
    for layer in out.layers:
        layer.keys = layer.keys.to(dtype)
        layer.values = layer.values.to(dtype)
    return out


def decode(model, name, ids, cache, length=512, **kwargs):
    use(model, name)
    return model(ids[:, length:], past_key_values=copy.deepcopy(cache), use_cache=True, **kwargs)
