"""Incremental inference helpers for Stratagem's decoder-only Transformer."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _validate_cache(model, input_ids: torch.Tensor, past_key_values) -> int:
    if not isinstance(past_key_values, (tuple, list)):
        raise ValueError("KV cache must be a sequence of per-layer key/value pairs")
    if len(past_key_values) != len(model.blocks):
        raise ValueError("KV cache layer count does not match model")

    expected_heads = model.config.n_heads
    expected_head_dim = model.config.d_model // expected_heads
    expected_batch = input_ids.size(0)
    cache_length = None
    for index, layer_cache in enumerate(past_key_values):
        if not isinstance(layer_cache, (tuple, list)) or len(layer_cache) != 2:
            raise ValueError(f"KV cache layer {index} must contain key and value tensors")
        key, value = layer_cache
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise ValueError(f"KV cache layer {index} entries must be tensors")
        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(f"KV cache layer {index} tensors must have [batch, heads, sequence, head_dim] shape")
        if key.shape != value.shape:
            raise ValueError(f"KV cache layer {index} key/value shapes do not match")
        if key.size(0) != expected_batch:
            raise ValueError("KV cache batch size does not match input_ids")
        if key.size(1) != expected_heads or key.size(3) != expected_head_dim:
            raise ValueError(f"KV cache layer {index} dimensions do not match model configuration")
        if key.device != input_ids.device or value.device != input_ids.device:
            raise ValueError("KV cache device does not match input_ids device")
        if key.dtype != value.dtype:
            raise ValueError(f"KV cache layer {index} key/value dtypes do not match")
        if cache_length is None:
            cache_length = key.size(2)
        elif key.size(2) != cache_length:
            raise ValueError("KV cache sequence lengths differ between layers")
    return cache_length or 0


@torch.inference_mode()
def forward_with_cache(model, input_ids: torch.Tensor, past_key_values=None):
    """Run a prefill or one-token decode step and return per-layer KV state.

    When a cache is supplied, input_ids must contain exactly one new token.
    The cache is request-local and must never be shared between conversations.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.size(1) < 1:
        raise ValueError("input_ids must have shape [batch, non-empty sequence]")
    if past_key_values is not None and input_ids.size(1) != 1:
        raise ValueError("cached decode accepts exactly one new token")

    past_length = 0 if past_key_values is None else _validate_cache(model, input_ids, past_key_values)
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


class KVCache:
    """Key/value memory for one request, set aside once instead of regrown every token.

    Each layer gets one ``[batch, heads, context_length, head_dim]`` block for
    keys and one for values, in the model's own dtype and device. New entries
    are written in place, so a long answer never copies the whole cache again.
    ``reset()`` empties it; nothing past ``length`` is ever read.
    """

    def __init__(self, model, batch_size: int = 1) -> None:
        config = model.config
        parameter = next(model.parameters())
        head_dim = config.d_model // config.n_heads
        shape = (batch_size, config.n_heads, config.context_length, head_dim)
        self.keys = [torch.empty(shape, device=parameter.device, dtype=parameter.dtype) for _ in model.blocks]
        self.values = [torch.empty(shape, device=parameter.device, dtype=parameter.dtype) for _ in model.blocks]
        self.capacity = config.context_length
        self.batch_size = batch_size
        self.length = 0

    def reset(self) -> None:
        self.length = 0

    @property
    def free(self) -> int:
        return self.capacity - self.length

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.keys, *self.values))


def _forward_into(model, input_ids: torch.Tensor, cache: KVCache):
    if len(cache.keys) != len(model.blocks):
        raise ValueError("KV cache layer count does not match model")
    if input_ids.size(0) != cache.batch_size:
        raise ValueError("KV cache batch size does not match input_ids")
    if input_ids.device != cache.keys[0].device:
        raise ValueError("KV cache device does not match input_ids device")
    start, length = cache.length, input_ids.size(1)
    end = start + length
    if end > cache.capacity:
        raise ValueError("cached sequence exceeds configured context_length")

    positions = torch.arange(start, end, device=input_ids.device)
    x = model.embedding_dropout(model.token_embedding(input_ids) + model.position_embedding(positions))
    mask = None
    if start and length > 1:
        # New tokens see every earlier token plus the new ones before them.
        rows = torch.arange(length, device=input_ids.device).unsqueeze(1)
        cols = torch.arange(end, device=input_ids.device).unsqueeze(0)
        mask = cols <= rows + start

    for index, block in enumerate(model.blocks):
        normalized = block.ln1(x)
        batch, query_length, width = normalized.shape
        q, k, v = block.attn.qkv(normalized).chunk(3, dim=-1)
        shape = (batch, query_length, block.attn.n_heads, block.attn.head_dim)
        q = q.view(shape).transpose(1, 2)
        cache.keys[index][:, :, start:end] = k.view(shape).transpose(1, 2)
        cache.values[index][:, :, start:end] = v.view(shape).transpose(1, 2)
        keys = cache.keys[index][:, :, :end]
        values = cache.values[index][:, :, :end]
        attended = F.scaled_dot_product_attention(
            q, keys, values, attn_mask=mask, dropout_p=0.0, is_causal=start == 0 and length > 1
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, query_length, width)
        x = x + block.attn.resid_dropout(block.attn.proj(attended))
        x = x + block.mlp(block.ln2(x))

    cache.length = end
    logits = model.lm_head(model.final_norm(x))
    return logits, cache


@torch.inference_mode()
def forward_into(model, input_ids: torch.Tensor, cache: KVCache):
    """Run new tokens through the model, adding their keys/values to ``cache`` in place.

    Accepts a prompt, one new token, or a chunk of new tokens after earlier
    ones. Returns ``(logits, cache)``. The cache belongs to one request only.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.size(1) < 1:
        raise ValueError("input_ids must have shape [batch, non-empty sequence]")
    return _forward_into(model, input_ids, cache)


def slide_keep(context_length: int) -> int:
    """How many recent tokens to keep when a full window has to make room.

    The model uses fixed positions, so a full window has to be read again from
    the start. Dropping a quarter at a time means that slow re-read happens
    once every ``context_length // 4`` new tokens, not on every token.
    """
    return max(1, context_length - max(1, context_length // 4))
