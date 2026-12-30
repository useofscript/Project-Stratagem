"""Learning-rate schedules, mixed precision, and gradient accumulation for training.

The schedule is a pure function of the global optimizer step. A resumed
session therefore continues exactly where the previous one stopped without
needing a separate scheduler state in the checkpoint.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator

import torch

PRECISIONS = ("auto", "fp32", "bf16")


@dataclass(frozen=True)
class LRSchedule:
    """Linear warmup followed by optional cosine decay to ``peak * min_ratio``.

    ``total_steps=None`` keeps the learning rate constant after warmup, which
    matches the original trainer behaviour when ``warmup_steps`` is 0.
    """

    peak: float
    warmup_steps: int = 0
    total_steps: int | None = None
    min_ratio: float = 0.1

    def __post_init__(self) -> None:
        if not math.isfinite(self.peak) or self.peak <= 0:
            raise ValueError("peak learning rate must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup steps must not be negative")
        if self.total_steps is not None and self.total_steps <= self.warmup_steps:
            raise ValueError("total steps must be greater than warmup steps")
        if not 0.0 <= self.min_ratio <= 1.0:
            raise ValueError("minimum learning-rate ratio must be between 0 and 1")

    def lr_at(self, step: int) -> float:
        """Learning rate for the optimizer update numbered ``step`` (starting at 1)."""
        if step < 1:
            raise ValueError("step numbers start at 1")
        if self.warmup_steps and step <= self.warmup_steps:
            return self.peak * step / self.warmup_steps
        if self.total_steps is None:
            return self.peak
        floor = self.peak * self.min_ratio
        progress = min(1.0, (step - self.warmup_steps) / (self.total_steps - self.warmup_steps))
        return floor + (self.peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_precision(name: str, device: torch.device) -> torch.dtype | None:
    """Return the autocast dtype for a precision name, or ``None`` for full fp32."""
    if name not in PRECISIONS:
        raise ValueError(f"unsupported precision {name!r}; choose one of {', '.join(PRECISIONS)}")
    if name == "fp32":
        return None
    if name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("this GPU does not support bf16; use --precision fp32")
    return torch.bfloat16


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterator[tuple[torch.Tensor, torch.Tensor]],
    *,
    lr: float,
    grad_accum: int = 1,
    device: torch.device = torch.device("cpu"),
    precision: torch.dtype | None = None,
    max_grad_norm: float = 1.0,
    skip_above: float | None = None,
    before_micro_batch: Callable[[], object] | None = None,
    z_loss: float = 0.0,
) -> tuple[float, float]:
    """Run one optimizer update over ``grad_accum`` micro-batches.

    Returns the mean micro-batch loss and the gradient norm before clipping.
    A non-finite loss or gradient raises before ``optimizer.step()`` so the
    weights and the last checkpoint are never overwritten with NaN/Inf values.
    When ``skip_above`` is set and the gradient norm is larger, the update is
    skipped (the weights don't change); the caller sees the norm and decides.
    ``before_micro_batch`` is called before each micro-batch (training uses it
    to step aside while the chat server is answering, see chat_priority).
    With ``z_loss`` above 0, ``z_loss x mean(logsumexp(logits)^2)`` is added to
    what is trained on (not to the loss returned), so the output scores stay
    small instead of drifting until training breaks.
    """
    if grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(grad_accum):
        if before_micro_batch is not None:
            before_micro_batch()
        x, y = next(batches)
        with autocast_context(device, precision):
            logits, loss = model(x, y)
            objective = loss
            if z_loss and loss is not None:
                objective = loss + z_loss * torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
        if loss is None or not torch.isfinite(objective):
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("training produced a non-finite loss; weights were not updated")
        del logits
        (objective / grad_accum).backward()
        total += loss.item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    if not torch.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("training produced a non-finite gradient; weights were not updated")
    if skip_above is not None and float(grad_norm) > skip_above:
        optimizer.zero_grad(set_to_none=True)
        return total / grad_accum, float(grad_norm)
    optimizer.step()
    return total / grad_accum, float(grad_norm)
