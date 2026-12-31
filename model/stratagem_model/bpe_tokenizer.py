"""Trainable deterministic byte-level BPE tokenizer for Stratagem."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3


class ByteBPETokenizer:
    """Byte-level BPE with stable merge order and lossless UTF-8 decoding."""

    def __init__(self, token_bytes: list[bytes], merges: list[tuple[int, int]]):
        if len(token_bytes) < 256:
            raise ValueError("token_bytes must include all 256 byte tokens")
        if token_bytes[:256] != [bytes([value]) for value in range(256)]:
            raise ValueError("base byte vocabulary must be ordered from 0 to 255")
        self.token_bytes = token_bytes
        self.merges = merges
        self.vocab_size = BYTE_OFFSET + len(token_bytes)
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self._validate_merges()

    def _validate_merges(self) -> None:
        for index, (left, right) in enumerate(self.merges):
            expected_id = BYTE_OFFSET + 256 + index
            if left < BYTE_OFFSET or right < BYTE_OFFSET:
                raise ValueError("merge references a special token")
            if left >= expected_id or right >= expected_id:
                raise ValueError("merge references a token that has not been created")
            if expected_id >= self.vocab_size:
                raise ValueError("merge vocabulary is inconsistent")

    @classmethod
    def train(cls, text: str, num_merges: int = 1000, min_frequency: int = 2) -> "ByteBPETokenizer":
        if num_merges < 0 or min_frequency < 2:
            raise ValueError("num_merges must be non-negative and min_frequency at least 2")
        sequence = [value + BYTE_OFFSET for value in text.encode("utf-8")]
        token_bytes = [bytes([value]) for value in range(256)]
        merges: list[tuple[int, int]] = []

        for _ in range(num_merges):
            counts = Counter(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, frequency = max(counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1]))
            if frequency < min_frequency:
                break
            new_id = BYTE_OFFSET + len(token_bytes)
            left, right = pair
            token_bytes.append(token_bytes[left - BYTE_OFFSET] + token_bytes[right - BYTE_OFFSET])
            merges.append(pair)

            merged: list[int] = []
            index = 0
            while index < len(sequence):
                if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(sequence[index])
                    index += 1
            sequence = merged
        return cls(token_bytes, merges)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        sequence = [value + BYTE_OFFSET for value in text.encode("utf-8")]
        for index, (left, right) in enumerate(self.merges):
            new_id = BYTE_OFFSET + 256 + index
            merged: list[int] = []
            cursor = 0
            while cursor < len(sequence):
                if cursor + 1 < len(sequence) and sequence[cursor] == left and sequence[cursor + 1] == right:
                    merged.append(new_id)
                    cursor += 2
                else:
                    merged.append(sequence[cursor])
                    cursor += 1
            sequence = merged
        if add_bos:
            sequence.insert(0, BOS_ID)
        if add_eos:
            sequence.append(EOS_ID)
        return sequence

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            if BYTE_OFFSET <= token_id < self.vocab_size:
                raw.extend(self.token_bytes[token_id - BYTE_OFFSET])
            elif not skip_special_tokens:
                special = {PAD_ID: b"<pad>", BOS_ID: b"<bos>", EOS_ID: b"<eos>"}
                if token_id in special:
                    raw.extend(special[token_id])
                else:
                    raise ValueError(f"token ID out of range: {token_id}")
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "stratagem-byte-bpe-v1",
            "token_bytes": [value.hex() for value in self.token_bytes],
            "merges": [list(pair) for pair in self.merges],
            "special_tokens": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID},
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())  # on the disk before it replaces the old file
        temporary.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "stratagem-byte-bpe-v1":
            raise ValueError("unsupported Stratagem BPE tokenizer format")
        expected = {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID}
        if payload.get("special_tokens") != expected:
            raise ValueError("unsupported special token mapping")
        return cls(
            [bytes.fromhex(value) for value in payload["token_bytes"]],
            [tuple(pair) for pair in payload["merges"]],
        )
