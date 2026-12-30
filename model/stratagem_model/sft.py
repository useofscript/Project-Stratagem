"""Assistant-only SFT encoding, including structured assistant tool-call targets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .chat_format import ASSISTANT_OPEN, CALL_TAIL, TEXT_TAIL, call_body, role_header
from .tokenizer import ByteTokenizer

IGNORE_INDEX = -100
_ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def _validate_tool_calls(value: Any, message_index: int) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"message {message_index} tool_calls must be a non-empty array")
    calls: list[dict[str, Any]] = []
    for call_index, call in enumerate(value):
        if not isinstance(call, dict):
            raise ValueError(f"message {message_index} tool call {call_index} must be an object")
        call_id, name, arguments = call.get("id", "call"), call.get("name"), call.get("arguments")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError(f"message {message_index} tool call {call_index} id must be non-empty text")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"message {message_index} tool call {call_index} needs a non-empty name")
        if not isinstance(arguments, dict):
            raise ValueError(f"message {message_index} tool call {call_index} arguments must be an object")
        calls.append({"id": call_id, "name": name, "arguments": arguments})
    return calls


def encode_messages(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    context_length: int,
) -> tuple[list[int], list[int]]:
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

        if role == "assistant":
            # "\n<assistant" is given; what follows (">\n" for an answer or
            # "_tool_call>\n" for a tool call) is trained on, so the model
            # learns to choose. See chat_format.
            opening = tokenizer.encode(ASSISTANT_OPEN)
            token_ids.extend(opening)
            supervised.extend([False] * len(opening))
            if "tool_calls" in message:
                calls = _validate_tool_calls(message["tool_calls"], index)
                if content is not None and (not isinstance(content, str) or not content.strip()):
                    raise ValueError(f"message {index} content must be non-empty text when provided")
                text = CALL_TAIL + call_body(calls) + (content if isinstance(content, str) else "")
            else:
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"message {index} content must be a non-empty string")
                text = TEXT_TAIL + content
            body = tokenizer.encode(text)
            token_ids.extend(body)
            # "train": false keeps a message in the chat as context without
            # teaching it, like a deliberate mistake the next message fixes.
            learn = message.get("train", True) is not False
            supervised.extend([learn] * len(body))
            assistant_turns += learn
        else:
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"message {index} content must be a non-empty string")
            if "tool_calls" in message:
                raise ValueError(f"message {index} tool_calls are only valid on assistant messages")
            prefix = tokenizer.encode(role_header(role))
            body = tokenizer.encode(content)
            token_ids.extend(prefix)
            supervised.extend([False] * len(prefix))
            token_ids.extend(body)
            supervised.extend([False] * len(body))

        token_ids.append(tokenizer.eos_id)
        supervised.append(role == "assistant" and message.get("train", True) is not False)

    if assistant_turns == 0:
        raise ValueError("conversation must contain at least one assistant message")
    labels = [token if include else IGNORE_INDEX for token, include in zip(token_ids, supervised)]
    return token_ids, labels


class SFTDataset(Dataset):
    """Fixed-size causal-LM windows with loss masked outside assistant turns."""

    def __init__(self, path: str | Path, context_length: int = 512, tokenizer: Any | None = None):
        self.path = Path(path)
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
