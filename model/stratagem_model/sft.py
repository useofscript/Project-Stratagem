"""Assistant-only supervised fine-tuning data utilities for Stratagem.

JSONL records use {"messages": [{"role": "...", "content": "..."}]}.
Only assistant content and its end-of-turn token contribute to the loss.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer\nfrom typing import Any

IGNORE_INDEX = -100
_ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def encode_messages(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    context_length: int,
) -> tuple[list[int], list[int]]:
    """Encode a conversation and return token IDs plus assistant-only labels."""
    if context_length < 2:
        raise ValueError("context_length must be at least 2")
    if not messages:
        raise ValueError("messages must not be empty")

    token_ids: list[int] = [tokenizer.bos_id]
    supervised: list[bool] = [False]
    assistant_turns = 0

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"message {index} has unsupported role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"message {index} content must be a non-empty string")

        prefix = tokenizer.encode(f"\n<{role}>\n")
        body = tokenizer.encode(content)
        token_ids.extend(prefix)
        supervised.extend([False] * len(prefix))
        token_ids.extend(body)
        supervised.extend([role == "assistant"] * len(body))
        if role == "assistant":
            assistant_turns += 1
        token_ids.append(tokenizer.eos_id)
        supervised.append(role == "assistant")

    if assistant_turns == 0:
        raise ValueError("conversation must contain at least one assistant message")

    # labels are aligned with token IDs; the trainer shifts them one position.
    labels = [token if include else IGNORE_INDEX for token, include in zip(token_ids, supervised)]
    return token_ids, labels


class SFTDataset(Dataset):
    """Fixed-size causal-LM windows with loss masked outside assistant turns."""

    def __init__(self, path: str | Path, context_length: int = 512, tokenizer: Any | None = None):
        self.path = Path(path)
        self.context_length = context_length
        tokenizer = tokenizer or ByteTokenizer()
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []
        if context_length < 2:
            raise ValueError("context_length must be at least 2")

        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{self.path}:{line_number}: invalid JSON: {exc.msg}") from exc
                if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
                    raise ValueError(f"{self.path}:{line_number}: expected a messages array")
                ids, labels = encode_messages(record["messages"], tokenizer, context_length)
                # A window needs context+1 tokens because targets are shifted by one.
                for start in range(0, max(1, len(ids) - 1), context_length):
                    window_ids = ids[start : start + context_length + 1]
                    window_labels = labels[start : start + context_length + 1]
                    if len(window_ids) < 2:
                        continue
                    x = window_ids[:-1]
                    y = window_labels[1:]
                    pad = context_length - len(x)
                    if pad > 0:
                        x += [tokenizer.pad_id] * pad
                        y += [IGNORE_INDEX] * pad
                    if any(value != IGNORE_INDEX for value in y):
                        self.examples.append((
                            torch.tensor(x, dtype=torch.long),
                            torch.tensor(y, dtype=torch.long),
                        ))
        if not self.examples:
            raise ValueError("dataset contains no assistant-target tokens")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[index]
