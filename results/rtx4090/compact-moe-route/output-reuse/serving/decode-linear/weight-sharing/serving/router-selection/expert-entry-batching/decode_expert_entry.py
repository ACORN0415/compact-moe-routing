"""Batch the independent residual and normalization rows before fixed-shape gate GEMVs."""

import torch


def batch_expert_entry(layer, hidden, attention, *, granite, batch_residual):
    if batch_residual:
        packed_hidden = torch.cat(hidden, dim=0)
        packed_attention = torch.cat(attention, dim=0)
        if granite:
            packed_attention = packed_attention * layer.residual_multiplier
        residual = packed_hidden + packed_attention
        del packed_hidden, packed_attention
    else:
        residual = torch.cat([
            base + (update * layer.residual_multiplier if granite else update)
            for base, update in zip(hidden, attention, strict=True)
        ], dim=0)
    normalized = layer.post_attention_layernorm(residual).reshape(residual.shape[0], -1)
    return residual.split(1), normalized
