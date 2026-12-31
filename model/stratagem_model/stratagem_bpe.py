"""Stratagem's own word splitter: a byte-level BPE vocabulary learned from its
own training text.

Nothing here comes from another model. The vocabulary starts from the 256
byte values and learns merges ("t" + "h" -> "th", "th" + "e" -> "the", ...)
from Stratagem's corpus, so every token is a piece of text the corpus uses
often. Any text still encodes, because unknown pieces fall back to bytes.

Ids keep the layout of the older tokenizers: 0, 1, 2 are pad, bos and eos;
3..258 are the 256 bytes; learned merges follow. So ``token_bytes`` and
``BYTE_OFFSET`` work the same everywhere.

Two things make it fast enough for a corpus of gigabytes in plain Python:

* Text is first cut into word-like pieces with a regular expression (words
  with their leading space, single digits, punctuation runs, whitespace), and
  merges never cross those cuts. Training then works on counts of distinct
  pieces instead of the whole text, and updates only the pieces a merge
  touches.
* Encoding remembers the ids of each piece it has seen, so common words cost
  one dictionary lookup.

Digits are split one at a time so numbers are spelled out digit by digit,
which makes arithmetic easier to learn.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
FORMAT = "stratagem-bpe-v2"

# Word-like pieces. Merges never cross a cut, so a role marker such as
# "\n<assistant" + ">\n" encodes the same in one string or in two.
PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)(?![^\W\d_])"   # common English endings: 's 't 're ...
    r"| ?[^\W\d_]+"                         # letters, with one leading space
    r"| ?\d"                                # one digit at a time
    r"| ?(?:[^\s\w]|_)+"                    # punctuation and symbols
    r"|\s+(?!\S)"                           # spaces before more spaces (indentation)
    r"|\s+"
)
_CACHE_LIMIT = 400_000


def split_pieces(text: str, pattern: re.Pattern[str]) -> list[str]:
    return pattern.findall(text)


class StratagemBPE:
    """Byte-level BPE with pre-split pieces, cached encoding and lossless decoding."""

    def __init__(self, token_bytes: list[bytes], merges: list[tuple[int, int]],
                 pattern: str = PATTERN, metadata: dict | None = None):
        if len(token_bytes) < 256 or token_bytes[:256] != [bytes([v]) for v in range(256)]:
            raise ValueError("token_bytes must start with the 256 byte values in order")
        if len(token_bytes) != 256 + len(merges):
            raise ValueError("token_bytes and merges disagree")
        for index, (left, right) in enumerate(merges):
            new_id = BYTE_OFFSET + 256 + index
            if not (BYTE_OFFSET <= left < new_id and BYTE_OFFSET <= right < new_id):
                raise ValueError("merge references a special token or a token that has not been created")
            if token_bytes[256 + index] != token_bytes[left - BYTE_OFFSET] + token_bytes[right - BYTE_OFFSET]:
                raise ValueError("merged token bytes do not match their parts")
        self.token_bytes = token_bytes
        self.merges = merges
        self.pattern = pattern
        self.metadata = dict(metadata or {})
        self.vocab_size = BYTE_OFFSET + len(token_bytes)
        self.pad_id, self.bos_id, self.eos_id = PAD_ID, BOS_ID, EOS_ID
        self._regex = re.compile(pattern)
        self._ranks = {pair: index for index, pair in enumerate(merges)}
        self._cache: dict[str, tuple[int, ...]] = {}

    # ----------------------------------------------------------------- training
    @staticmethod
    def count_pieces(texts: Iterable[str], pattern: str = PATTERN) -> Counter:
        regex = re.compile(pattern)
        counts: Counter = Counter()
        for text in texts:
            counts.update(regex.findall(text))
        return counts

    @classmethod
    def train(cls, text: str | Iterable[str], vocab_size: int, *, min_frequency: int = 2,
              pattern: str = PATTERN, progress=None) -> "StratagemBPE":
        texts = [text] if isinstance(text, str) else text
        return cls.train_from_counts(cls.count_pieces(texts, pattern), vocab_size,
                                     min_frequency=min_frequency, pattern=pattern, progress=progress)

    @classmethod
    def train_from_counts(cls, piece_counts: dict[str, int], vocab_size: int, *, min_frequency: int = 2,
                          pattern: str = PATTERN, progress=None) -> "StratagemBPE":
        """Learn merges until the vocabulary has ``vocab_size`` ids (specials included)."""
        if vocab_size < BYTE_OFFSET + 256:
            raise ValueError("vocab_size must be at least 259")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")
        words: list[list[int]] = []
        freqs: list[int] = []
        for piece, count in sorted(piece_counts.items()):
            raw = piece.encode("utf-8")
            if len(raw) > 1 and count > 0:
                words.append([b + BYTE_OFFSET for b in raw])
                freqs.append(int(count))

        pair_counts: dict[tuple[int, int], int] = {}
        where: dict[tuple[int, int], set[int]] = {}
        for index, (word, freq) in enumerate(zip(words, freqs)):
            for pair in zip(word, word[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                where.setdefault(pair, set()).add(index)
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        token_bytes = [bytes([v]) for v in range(256)]
        merges: list[tuple[int, int]] = []
        target = vocab_size - BYTE_OFFSET - 256
        while len(merges) < target and heap:
            negative, pair = heapq.heappop(heap)
            count = pair_counts.get(pair, 0)
            if -negative != count:          # stale heap entry
                if count > 0:
                    heapq.heappush(heap, (-count, pair))
                continue
            if count < min_frequency:
                break
            left, right = pair
            new_id = BYTE_OFFSET + 256 + len(merges)
            merges.append(pair)
            token_bytes.append(token_bytes[left - BYTE_OFFSET] + token_bytes[right - BYTE_OFFSET])
            changed: set[tuple[int, int]] = set()
            for index in where.pop(pair, ()):
                word = words[index]
                if len(word) < 2:
                    continue
                merged: list[int] = []
                i, found = 0, False
                while i < len(word):
                    if i + 1 < len(word) and word[i] == left and word[i + 1] == right:
                        merged.append(new_id)
                        i += 2
                        found = True
                    else:
                        merged.append(word[i])
                        i += 1
                if not found:
                    continue
                freq = freqs[index]
                for old in zip(word, word[1:]):
                    pair_counts[old] -= freq
                    changed.add(old)
                for new in zip(merged, merged[1:]):
                    pair_counts[new] = pair_counts.get(new, 0) + freq
                    where.setdefault(new, set()).add(index)
                    changed.add(new)
                words[index] = merged
            pair_counts.pop(pair, None)
            for other in changed:
                value = pair_counts.get(other, 0)
                if value > 0 and other != pair:
                    heapq.heappush(heap, (-value, other))
                elif value <= 0:
                    pair_counts.pop(other, None)
            if progress is not None and len(merges) % 1000 == 0:
                progress(len(merges), target)
        return cls(token_bytes, merges, pattern)

    # ----------------------------------------------------------------- encoding
    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = [b + BYTE_OFFSET for b in piece.encode("utf-8")]
        ranks = self._ranks
        while len(ids) > 1:
            best_rank = None
            for i in range(len(ids) - 1):
                rank = ranks.get((ids[i], ids[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
            if best_rank is None:
                break
            left, right = self.merges[best_rank]
            new_id = BYTE_OFFSET + 256 + best_rank
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == left and ids[i + 1] == right:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        result = tuple(ids)
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[piece] = result
        return result

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [BOS_ID] if add_bos else []
        encode_piece = self._encode_piece
        for piece in self._regex.findall(text):
            ids.extend(encode_piece(piece))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            if BYTE_OFFSET <= token_id < self.vocab_size:
                raw.extend(self.token_bytes[token_id - BYTE_OFFSET])
            elif not skip_special_tokens:
                special = {PAD_ID: b"<pad>", BOS_ID: b"<bos>", EOS_ID: b"<eos>"}
                if token_id not in special:
                    raise ValueError(f"token ID out of range: {token_id}")
                raw.extend(special[token_id])
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------- save / load
    def to_json(self) -> str:
        payload = {
            "type": FORMAT,
            "vocab_size": self.vocab_size,
            "pattern": self.pattern,
            "special_tokens": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID},
            "merges": [list(pair) for pair in self.merges],
            "metadata": self.metadata,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"

    def fingerprint(self) -> str:
        """sha256 of what decides the encoding (not the metadata)."""
        core = json.dumps({"pattern": self.pattern, "merges": [list(p) for p in self.merges]},
                          separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(core.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(self.to_json())
            handle.flush()
            os.fsync(handle.fileno())  # on the disk before it replaces the old file
        temporary.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "StratagemBPE":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != FORMAT:
            raise ValueError("unsupported Stratagem word splitter format")
        if payload.get("special_tokens") != {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID}:
            raise ValueError("unsupported special token mapping")
        merges = [tuple(pair) for pair in payload["merges"]]
        token_bytes = [bytes([v]) for v in range(256)]
        for left, right in merges:
            if not (BYTE_OFFSET <= left < BYTE_OFFSET + len(token_bytes)
                    and BYTE_OFFSET <= right < BYTE_OFFSET + len(token_bytes)):
                raise ValueError("merge references a token that has not been created")
            token_bytes.append(token_bytes[left - BYTE_OFFSET] + token_bytes[right - BYTE_OFFSET])
        tokenizer = cls(token_bytes, merges, payload.get("pattern", PATTERN), payload.get("metadata"))
        if payload.get("vocab_size", tokenizer.vocab_size) != tokenizer.vocab_size:
            raise ValueError("vocab_size does not match the merges")
        return tokenizer
