"""Stratagem's own image encoder and the image-aware language-model forward pass.

Nothing here loads pretrained weights. ``StratagemVision`` is a small Vision
Transformer that starts from random numbers, and ``StratagemVLM`` places its
output into the input of an existing :class:`StratagemLM` so the language
model can talk about the picture. See ``docs/MULTIMODAL.md``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .model import StratagemLM

IGNORE_INDEX = -100


@dataclass
class VisionConfig:
    image_size: int = 128
    patch_size: int = 16
    channels: int = 3
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    dropout: float = 0.0
    lm_width: int = 640

    def __post_init__(self) -> None:
        if self.image_size <= 0 or self.patch_size <= 0 or self.image_size % self.patch_size:
            raise ValueError("image_size must be a positive multiple of patch_size")
        if self.channels <= 0 or self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("vision dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.lm_width <= 0:
            raise ValueError("lm_width must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VisionConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class _Attention(nn.Module):
    """Bidirectional self-attention: every patch can look at every other patch."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, length, self.heads, width // self.heads)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(batch, length, width))


class _EncoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = _Attention(width, heads, dropout)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width),
                                 nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class StratagemVision(nn.Module):
    """Small Vision Transformer: picture in, one vector per 16x16 patch out."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Conv2d(config.channels, config.d_model,
                                         kernel_size=config.patch_size, stride=config.patch_size)
        self.position_embedding = nn.Parameter(torch.zeros(1, config.num_patches, config.d_model))
        self.blocks = nn.ModuleList(
            [_EncoderBlock(config.d_model, config.n_heads, config.dropout) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        nn.init.normal_(self.position_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        expected = (self.config.channels, self.config.image_size, self.config.image_size)
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != expected:
            raise ValueError(f"pixels must have shape [batch, {expected[0]}, {expected[1]}, {expected[2]}]")
        x = self.patch_embedding(pixels).flatten(2).transpose(1, 2)
        x = x + self.position_embedding
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class VisionProjector(nn.Module):
    """Maps image patch vectors to the language model's width."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.lm_width), nn.GELU(), nn.Linear(config.lm_width, config.lm_width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def pixels_from_uint8(images: torch.Tensor) -> torch.Tensor:
    """uint8 [batch, 3, H, W] in 0..255 -> float in -1..1."""
    if images.dtype != torch.uint8:
        raise ValueError("images must be uint8")
    return images.float().div_(127.5).sub_(1.0)


def trim_repeat(ids: list[int], window: int = 40) -> tuple[list[int], bool]:
    """If the last ``window`` tokens already appeared earlier, cut them off.

    Small models often loop ("a beard with a black beard... a beard with a
    black beard..."). Returns (ids, whether a repeat was found).
    """
    if window < 1 or len(ids) < 2 * window:
        return ids, False
    text = "".join(map(chr, ids))
    if text.find(text[-window:], 0, len(text) - 1) >= 0:
        return ids[:-window], True
    return ids, False


class StratagemVLM(nn.Module):
    """A StratagemLM that can also read images.

    The language model's vocabulary and weights are untouched. Image patch
    vectors replace the positions marked in ``image_mask`` (a placeholder
    token id sits there in ``input_ids``), in order, ``num_patches`` per image.
    """

    def __init__(self, language_model: StratagemLM, config: VisionConfig, *, freeze_language_model: bool = True) -> None:
        super().__init__()
        if config.lm_width != language_model.config.d_model:
            raise ValueError("VisionConfig.lm_width must equal the language model's d_model")
        if config.num_patches >= language_model.config.context_length:
            raise ValueError("an image would fill the whole language-model context")
        self.config = config
        self.vision = StratagemVision(config)
        self.projector = VisionProjector(config)
        self.language_model = language_model
        self.freeze_language_model = freeze_language_model
        if freeze_language_model:
            for parameter in self.language_model.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "StratagemVLM":
        super().train(mode)
        if self.freeze_language_model:
            self.language_model.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def vision_state_dict(self) -> dict:
        return {"vision": self.vision.state_dict(), "projector": self.projector.state_dict()}

    def load_vision_state_dict(self, state: dict) -> None:
        self.vision.load_state_dict(state["vision"])
        self.projector.load_state_dict(state["projector"])

    def image_embeddings(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.projector(self.vision(pixels))

    def input_embeddings(self, input_ids: torch.Tensor, image_mask: torch.Tensor | None,
                         pixels: torch.Tensor | None) -> torch.Tensor:
        lm = self.language_model
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        length = input_ids.size(1)
        if length > lm.config.context_length:
            raise ValueError("input sequence exceeds configured context_length")
        x = lm.token_embedding(input_ids)
        if image_mask is not None and bool(image_mask.any()):
            if pixels is None:
                raise ValueError("image_mask marks image positions but no pixels were given")
            if image_mask.shape != input_ids.shape:
                raise ValueError("image_mask must have the same shape as input_ids")
            features = self.image_embeddings(pixels).reshape(-1, lm.config.d_model)
            if int(image_mask.sum()) != features.size(0):
                raise ValueError("image_mask must mark exactly num_patches positions per image")
            x = x.masked_scatter(image_mask.unsqueeze(-1), features.to(x.dtype))
        elif pixels is not None:
            raise ValueError("pixels were given but image_mask marks no positions")
        positions = torch.arange(length, device=input_ids.device)
        return lm.embedding_dropout(x + lm.position_embedding(positions))

    def forward(self, input_ids: torch.Tensor, image_mask: torch.Tensor | None = None,
                pixels: torch.Tensor | None = None, targets: torch.Tensor | None = None):
        lm = self.language_model
        x = self.input_embeddings(input_ids, image_mask, pixels)
        for block in lm.blocks:
            x = block(x)
        logits = lm.lm_head(lm.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                                   ignore_index=IGNORE_INDEX)
        return logits, loss

    @torch.no_grad()
    def describe(self, input_ids: torch.Tensor, image_mask: torch.Tensor, pixels: torch.Tensor,
                 *, max_new_tokens: int = 96, temperature: float = 0.0, eos_id: int | None = None,
                 stop_ids: set[int] | frozenset[int] | None = None, repeat_window: int = 40) -> list[int]:
        """Continue a single prompt that contains one or more images. Returns new token ids.

        Stops at ``eos_id``, after a token in ``stop_ids`` once something was
        written, or when the text starts repeating (``repeat_window`` tokens).
        """
        if input_ids.size(0) != 1:
            raise ValueError("describe works on one prompt at a time")
        was_training = self.training
        self.eval()
        try:
            ids, mask = input_ids, image_mask
            generated: list[int] = []
            limit = self.language_model.config.context_length
            for _ in range(max_new_tokens):
                if ids.size(1) >= limit:
                    break
                logits, _ = self(ids, mask, pixels)
                last = logits[:, -1, :]
                if temperature <= 0:
                    next_id = torch.argmax(last, dim=-1, keepdim=True)
                else:
                    next_id = torch.multinomial(torch.softmax(last / temperature, dim=-1), 1)
                token = int(next_id.item())
                if eos_id is not None and token == eos_id:
                    break
                generated.append(token)
                generated, looped = trim_repeat(generated, repeat_window)
                if looped:
                    break
                if stop_ids and token in stop_ids and len(generated) > 1:
                    break
                ids = torch.cat((ids, next_id), dim=1)
                mask = torch.cat((mask, torch.zeros_like(next_id, dtype=torch.bool)), dim=1)
            return generated
        finally:
            self.train(was_training)
