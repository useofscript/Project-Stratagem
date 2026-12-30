"""A smaller, faster 8-bit copy of the model for answering on the CPU.

When the chat server answers on the processor instead of the graphics card
(no GPU, or the GPU couldn't load the model), it can keep the big number
grids of the model in 8-bit form. That makes them a quarter of the size and
answers about one and a half to two times quicker on most processors.

On the graphics card the model already runs in half precision (bf16), and an
8-bit copy wouldn't be faster there with plain PyTorch, so this is only used
on the CPU.

Every time, before using the 8-bit copy, the server checks it: both copies
read a few short practice texts and the 8-bit copy's error score may be at
most a hair worse than the normal copy's, and it has to be clearly faster
on this processor (small models gain nothing). If not, or if 8-bit isn't
available in this PyTorch, the server quietly keeps the normal copy.
"""
from __future__ import annotations

import time
import warnings
from typing import Any

import torch

MODES = ("auto", "int8", "off")
# The 8-bit copy may score at most this much worse than the normal copy.
MAX_RATIO = 1.01
MAX_EXTRA = 0.02

# Short everyday texts (written for this check) the two copies are compared on.
PROBE_TEXTS = (
    "The library opens at nine in the morning and closes at six in the evening.",
    "To make a simple obby, place a row of parts with small gaps and add a finish pad at the end.",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n",
    "Water boils at 100 degrees Celsius at sea level, and freezes at 0 degrees.",
    "Thanks for the help yesterday! I fixed the script, and the door opens now.",
)


@torch.inference_mode()
def probe_loss(model: torch.nn.Module, tokenizer: Any, texts: tuple[str, ...] = PROBE_TEXTS) -> float:
    """Average error score (cross-entropy) of ``model`` on ``texts``."""
    device = next(model.parameters()).device
    context = model.config.context_length
    total, count = 0.0, 0
    for text in texts:
        ids = ([tokenizer.bos_id] + tokenizer.encode(text))[: context + 1]
        if len(ids) < 2:
            continue
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        _, loss = model(tokens[:, :-1], tokens[:, 1:])
        total += float(loss) * (len(ids) - 1)
        count += len(ids) - 1
    if not count:
        raise ValueError("the practice texts are empty")
    return total / count


def int8_copy(model: torch.nn.Module) -> torch.nn.Module:
    """A copy of ``model`` whose linear layers keep 8-bit weights (CPU only)."""
    with warnings.catch_warnings():
        # PyTorch says this API will move; it still works, and a failure falls back to the normal copy.
        warnings.simplefilter("ignore")
        from torch.ao.quantization import quantize_dynamic

        quantized = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False)
    quantized.eval()
    return quantized


@torch.inference_mode()
def decode_seconds(model: torch.nn.Module, steps: int = 24, repeats: int = 3) -> float:
    """Best time of ``repeats`` runs to write ``steps`` words one at a time after a short prompt."""
    from .inference import KVCache, forward_into

    device = next(model.parameters()).device
    prompt = min(32, model.config.context_length - steps - 1)
    if prompt < 1:
        raise ValueError("the model's window is too small to time")
    best = float("inf")
    for _ in range(repeats + 1):  # the first run warms up
        cache = KVCache(model)
        started = time.perf_counter()
        logits, _ = forward_into(model, torch.full((1, prompt), 3, dtype=torch.long, device=device), cache)
        for _ in range(steps):
            logits, _ = forward_into(model, logits[:, -1:].float().argmax(-1), cache)
        best = min(best, time.perf_counter() - started)
    return best


def weight_bytes(model: torch.nn.Module) -> int:
    """Bytes the model's weights take, 8-bit layers included."""
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    for module in model.modules():
        packed = getattr(module, "_packed_params", None)
        if packed is not None and hasattr(packed, "_weight_bias"):
            weight, bias = packed._weight_bias()
            total += weight.numel() * weight.element_size()
            total += 0 if bias is None else bias.numel() * bias.element_size()
    return total


def for_answering(model: torch.nn.Module, tokenizer: Any, mode: str = "auto") -> tuple[torch.nn.Module, dict]:
    """The copy the chat server should answer with, and a short report on the choice.

    ``auto`` uses the 8-bit copy on the CPU when it passes the check and is
    clearly faster, ``int8`` asks for it whenever it passes the check, ``off``
    never uses it.
    """
    if mode not in MODES:
        raise ValueError(f"quantize must be one of {', '.join(MODES)}")
    device = next(model.parameters()).device
    info: dict[str, Any] = {"weights": str(next(model.parameters()).dtype).removeprefix("torch.")}
    if mode == "off":
        info["note"] = "8-bit copy: off"
        return model, info
    if device.type != "cpu":
        info["note"] = "8-bit copy: not used on the GPU (it already runs in half precision)"
        return model, info
    if next(model.parameters()).dtype != torch.float32:
        info["note"] = "8-bit copy: needs full-precision weights to start from; keeping the normal copy"
        return model, info
    try:
        quantized = int8_copy(model)
        normal_loss = probe_loss(model, tokenizer)
        small_loss = probe_loss(quantized, tokenizer)
    except Exception as exc:  # an 8-bit problem must never stop the chat server
        info["note"] = f"8-bit copy: not available here ({type(exc).__name__}); keeping the normal copy"
        return model, info
    info.update(normal_loss=round(normal_loss, 4), int8_loss=round(small_loss, 4))
    if not small_loss == small_loss or small_loss > normal_loss * MAX_RATIO + MAX_EXTRA:
        info["note"] = (f"8-bit copy: scored worse than the normal copy ({small_loss:.3f} vs {normal_loss:.3f}); "
                        "keeping the normal copy")
        return model, info
    if mode == "auto":
        # Small models gain nothing from 8-bit (the extra steps cost more than they save).
        try:
            normal_time, small_time = decode_seconds(model), decode_seconds(quantized)
        except Exception as exc:
            info["note"] = f"8-bit copy: couldn't be timed ({type(exc).__name__}); keeping the normal copy"
            return model, info
        info["speedup"] = round(normal_time / small_time, 2)
        if small_time >= normal_time * 0.95:
            info["note"] = (f"8-bit copy: not faster on this processor ({info['speedup']}x); "
                            "keeping the normal copy")
            return model, info
    info["weights"] = "int8"
    faster = f", {info['speedup']}x faster" if "speedup" in info else ""
    info["note"] = (f"8-bit copy: on ({weight_bytes(model) / 2**20:.0f} MB -> {weight_bytes(quantized) / 2**20:.0f} MB, "
                    f"error score {small_loss:.3f} vs {normal_loss:.3f}{faster})")
    return quantized, info


def is_int8(model: torch.nn.Module) -> bool:
    return any(hasattr(module, "_packed_params") for module in model.modules())
