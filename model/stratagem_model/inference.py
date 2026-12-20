"""Incremental inference helpers for Stratagem's decoder-only Transformer."""
from __future__ import annotations

import torch
from torch.nn import functional as F


@torch.inference_mode()
def forward_with_cache(model, input_ids: torch.Tensor, past_key_values=None):
    """Run a prefill or one-token decode step and return per-layer KV state.

    When a cache is supplied, input_ids must contain exactly one new token.
    The cache is request-local and must never be shared between conversations.
    """
    if input_ids.ndim != 2 or input_ids.size(1) < 1:
        raise ValueError("input_ids must have shape [batch, non-empty sequence]")
    if past_key_values is not None and input_ids.size(1) != 1:
        raise ValueError("cached decode accepts exactly one new token")
    if past_key_values is not None and len(past_key_values) != len(model.blocks):
        raise ValueError("KV cache layer count does not match model")

    past_length = 0 if past_key_values is None else past_key_values[0][0].size(-2)
    length = input_ids.size(1)
    if past_length + length > model.config.context_length:
        raise ValueError("cached sequence exceeds configured context_length")

    positions = torch.arange(past_length, past_length + length, device=input_ids.device)
    x = model.embedding_dropout(
        model.token_embedding(input_ids) + model.position_embedding(positions)
    )
    present = []

    for index, block in enumerate(model.blocks):
        normalized = block.ln1(x)
        batch, query_length, width = normalized.shape
        q, k, v = block.attn.qkv(normalized).chunk(3, dim=-1)
        shape = (batch, query_length, block.attn.n_heads, block.attn.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)

        if past_key_values is not None:
            past_key, past_value = past_key_values[index]
            k = torch.cat((past_key, k), dim=-2)
            v = torch.cat((past_value, v), dim=-2)

        # A one-token decode query may attend to every cached key. PyTorch's
        # causal mask is only needed for the initial multi-token prefill.
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=past_key_values is None
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, query_length, width)
        x = x + block.attn.resid_dropout(block.attn.proj(attended))
        x = x + block.mlp(block.ln2(x))
        present.append((k, v))

    logits = model.lm_head(model.final_norm(x))
    return logits, tuple(present)
