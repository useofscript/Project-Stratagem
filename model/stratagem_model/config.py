"""Serializable model configuration."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int = 259
    context_length: int = 512
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.0
    bias: bool = True
    # Steadier training for bigger models (Dec 2026). Both default to off, so
    # every model trained before keeps exactly the same shape and weights.
    # qk_norm: normalize each attention head's queries and keys, which stops
    # attention scores from growing until training falls apart.
    qk_norm: bool = False
    # scaled_init: start the layers that add into the residual stream smaller
    # (divided by sqrt(2 x layers)), the GPT-2 recipe for deeper models.
    scaled_init: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must include three special tokens and byte values")
        if self.context_length < 2:
            raise ValueError("context_length must be at least 2")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def matches(self, saved: dict | None) -> bool:
        """True when ``saved`` (a config dict from a checkpoint) describes this
        same model. Checkpoints saved before a setting existed leave it out,
        so missing settings count as their default."""
        if not isinstance(saved, dict):
            return False
        try:
            return ModelConfig(**saved) == self
        except (TypeError, ValueError):
            return False
