"""Commit a known nonterminal prompt chunk without producing final hidden states."""

import torch
from transformers.models.granitemoe.modeling_granitemoe import rotate_half as granite_rotate_half
from transformers.models.olmoe.modeling_olmoe import rotate_half as olmoe_rotate_half


COMMIT_MODES = ("full", "after_attention", "kv_only")


def commit_prompt_kv(model, prompt, cache, mode):
    """Append known input tokens to every layer's cache for a later prompt chunk.

    The caller discards the last-layer hidden states and uses its own next input
    tokens. This synchronous capture helper is restricted to the two FP16
    checkpoint implementations used by the serving benchmarks.
    """
    if mode == "full":
        model.model(prompt, past_key_values=cache, use_cache=True)
        return
    model_type = model.config.model_type
    if (mode not in COMMIT_MODES or model_type not in ("granitemoe", "olmoe")
            or model.training or not torch.is_inference_mode_enabled() or cache is None):
        raise ValueError("A partial KV commit requires a supported checkpoint, cache and inference mode")
    body = model.model
    last_layer = body.layers[model.config.num_hidden_layers - 1]
    attention = last_layer.self_attn
    olmoe = model_type == "olmoe"
    rotate_half = olmoe_rotate_half if olmoe else granite_rotate_half

    def commit_last(hidden_states, position_embeddings, past_key_values, **kwargs):
        normalized = last_layer.input_layernorm(hidden_states)
        if mode == "after_attention":
            attention(normalized, position_embeddings=position_embeddings, past_key_values=past_key_values, **kwargs)
        else:
            key = attention.k_proj(normalized)
            value = attention.v_proj(normalized)
            if olmoe:
                key = attention.k_norm(key)
                clip = attention.config.clip_qkv
                if clip is not None:
                    key.clamp_(min=-clip, max=clip)
                    value.clamp_(min=-clip, max=clip)
            shape = (*normalized.shape[:-1], -1, attention.head_dim)
            key = key.view(shape).transpose(1, 2)
            value = value.view(shape).transpose(1, 2)
            cos, sin = position_embeddings
            key = (key * cos.unsqueeze(1)) + (rotate_half(key) * sin.unsqueeze(1))
            past_key_values.update(key, value, attention.layer_idx)
        return hidden_states

    layer_forward, norm_forward = last_layer.forward, body.norm.forward
    last_layer.forward = commit_last
    body.norm.forward = lambda value: value
    try:
        body(prompt, past_key_values=cache, use_cache=True)
    finally:
        last_layer.forward = layer_forward
        body.norm.forward = norm_forward
