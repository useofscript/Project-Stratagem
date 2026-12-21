"""Find documents that are almost the same, such as a copy with a few words changed.

Each document becomes a set of overlapping 5-word sequences ("shingles").
Two documents are near-duplicates when the Jaccard similarity of their sets
(shared shingles divided by all distinct shingles) reaches a threshold.

Comparing every pair is too slow for large datasets, so MinHash signatures
with locality-sensitive hashing pick likely candidates first. Every
candidate is then checked with the exact Jaccard similarity, so a reported
match always meets the threshold. The hashing is seeded and does not depend
on Python's per-process hash randomization, so results are reproducible.
"""
from __future__ import annotations

import hashlib
import random
from typing import Iterable

_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 64) - 1


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(words: list[str], size: int = 5) -> frozenset[int]:
    """Hashed overlapping word sequences. Short texts become one shingle."""
    if size < 1:
        raise ValueError("shingle size must be at least 1")
    if not words:
        return frozenset()
    if len(words) <= size:
        return frozenset({_hash64(" ".join(words))})
    return frozenset(_hash64(" ".join(words[i : i + size])) for i in range(len(words) - size + 1))


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


class NearDuplicateIndex:
    """Incrementally index documents and look up the closest earlier near-duplicate."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 64, bands: int = 16, seed: int = 0) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("near-duplicate threshold must be greater than 0 and at most 1")
        if num_perm < 1 or bands < 1 or num_perm % bands:
            raise ValueError("num_perm must be a positive multiple of bands")
        self.threshold = threshold
        self.bands = bands
        self.rows = num_perm // bands
        rng = random.Random(seed)
        self._coefficients = [
            (rng.randrange(1, _PRIME), rng.randrange(0, _PRIME)) for _ in range(num_perm)
        ]
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(bands)]
        self._sets: list[frozenset[int]] = []

    def _signature(self, items: frozenset[int]) -> list[int]:
        if not items:
            return [_MAX_HASH] * len(self._coefficients)
        return [min((a * x + b) % _PRIME for x in items) for a, b in self._coefficients]

    def _band_keys(self, signature: list[int]) -> Iterable[tuple[int, tuple[int, ...]]]:
        for band in range(self.bands):
            yield band, tuple(signature[band * self.rows : (band + 1) * self.rows])

    def find(self, items: frozenset[int]) -> tuple[int, float] | None:
        """Return (index, similarity) of the most similar indexed document at or above the threshold."""
        candidates: set[int] = set()
        for band, key in self._band_keys(self._signature(items)):
            candidates.update(self._buckets[band].get(key, ()))
        best: tuple[int, float] | None = None
        for index in sorted(candidates):
            similarity = jaccard(items, self._sets[index])
            if similarity >= self.threshold and (best is None or similarity > best[1]):
                best = (index, similarity)
        return best

    def add(self, items: frozenset[int]) -> int:
        index = len(self._sets)
        self._sets.append(items)
        for band, key in self._band_keys(self._signature(items)):
            self._buckets[band].setdefault(key, []).append(index)
        return index
