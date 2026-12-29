"""Encode a big text corpus once with the word splitter and keep the ids on disk.

The corpus is gigabytes, too big to hold as a Python list of ids. This module
encodes it in pieces on every CPU core and writes the ids as 16-bit numbers
(``int16``, little endian) to one file, so training can map the file straight
into memory. A small JSON file next to it records which corpus and which word
splitter it came from; when either changes, the ids are made again.

Standard library only (training reads the file with PyTorch).
"""
from __future__ import annotations

from array import array
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

CHUNK_BYTES = 8 * 1024 * 1024
MAX_VOCAB = 32768          # ids must fit in int16
KEEP_CACHES = 3

_worker_tokenizer: Any = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def chunk_bounds(path: Path, chunk_bytes: int = CHUNK_BYTES) -> list[tuple[int, int]]:
    """Byte ranges that end just after a newline, so no chunk splits a UTF-8 character."""
    size = path.stat().st_size
    bounds: list[tuple[int, int]] = []
    start = 0
    with path.open("rb") as stream:
        while start < size:
            end = min(size, start + chunk_bytes)
            if end < size:
                stream.seek(end)
                tail = stream.read(1024 * 1024)
                newline = tail.find(b"\n")
                while newline < 0 and tail:
                    more = stream.read(1024 * 1024)
                    if not more:
                        break
                    tail += more
                    newline = tail.find(b"\n")
                end = size if newline < 0 else end + newline + 1
            bounds.append((start, end))
            start = end
    return bounds


def _init_worker(tokenizer_path: str) -> None:
    global _worker_tokenizer
    from .tokenizer_loader import load_tokenizer

    _worker_tokenizer = load_tokenizer(tokenizer_path)


def _encode_range(job: tuple[str, int, int]) -> bytes:
    path, start, end = job
    with open(path, "rb") as stream:
        stream.seek(start)
        text = stream.read(end - start).decode("utf-8", errors="replace")
    ids = array("h", _worker_tokenizer.encode(text))
    if sys.byteorder != "little":
        ids.byteswap()
    return ids.tobytes()


def cache_path(cache_dir: Path, corpus_sha: str, tokenizer_sha: str) -> Path:
    return cache_dir / f"corpus-{corpus_sha[:12]}-tok-{tokenizer_sha[:12]}.tokens"


def build(corpus: Path, tokenizer_path: Path, out: Path, *, corpus_sha: str, tokenizer_sha: str,
          workers: int | None = None, log=print) -> dict[str, Any]:
    """Encode ``corpus`` into ``out`` (int16 ids) and write ``out``.json metadata."""
    from .tokenizer_loader import load_tokenizer

    vocab = load_tokenizer(tokenizer_path).vocab_size
    if vocab > MAX_VOCAB:
        raise ValueError(f"vocabulary of {vocab} does not fit in 16-bit ids (max {MAX_VOCAB})")
    bounds = chunk_bounds(corpus)
    workers = max(1, min(workers or (os.cpu_count() or 1), len(bounds) or 1, 16))
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    started = time.monotonic()
    tokens = 0
    jobs = [(str(corpus), start, end) for start, end in bounds]
    with partial.open("wb") as sink:
        if workers == 1:
            _init_worker(str(tokenizer_path))
            results = map(_encode_range, jobs)
            pool = None
        else:
            pool = multiprocessing.get_context("spawn").Pool(workers, _init_worker, (str(tokenizer_path),))
            results = pool.imap(_encode_range, jobs)
        try:
            for done, data in enumerate(results, 1):
                sink.write(data)
                tokens += len(data) // 2
                if done % 25 == 0 or done == len(jobs):
                    log(f"word splitter: encoded {done}/{len(jobs)} parts, {tokens:,} tokens "
                        f"({time.monotonic() - started:.0f} s)")
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    os.replace(partial, out)
    meta = {
        "corpus_sha256": corpus_sha,
        "tokenizer_sha256": tokenizer_sha,
        "tokens": tokens,
        "corpus_bytes": corpus.stat().st_size,
        "bytes_per_token": round(corpus.stat().st_size / tokens, 3) if tokens else None,
        "seconds": round(time.monotonic() - started, 1),
        "dtype": "int16-le",
    }
    out.with_name(out.name + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def ensure(corpus: Path, tokenizer_path: Path, cache_dir: Path, *, corpus_sha: str, tokenizer_sha: str,
           workers: int | None = None, log=print) -> tuple[Path, dict[str, Any]]:
    """Return the token file for this corpus and word splitter, making it if needed."""
    out = cache_path(cache_dir, corpus_sha, tokenizer_sha)
    meta_path = out.with_name(out.name + ".json")
    if out.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        if (meta.get("corpus_sha256") == corpus_sha and meta.get("tokenizer_sha256") == tokenizer_sha
                and out.stat().st_size == 2 * int(meta.get("tokens", -1))):
            return out, meta
    log(f"word splitter: encoding {corpus.name} once into {out.name} ...")
    meta = build(corpus, tokenizer_path, out, corpus_sha=corpus_sha, tokenizer_sha=tokenizer_sha,
                 workers=workers, log=log)
    log(f"word splitter: {meta['tokens']:,} tokens, {meta['bytes_per_token']} letters per token, "
        f"{meta['seconds']} s")
    prune(cache_dir, keep=out)
    return out, meta


def prune(cache_dir: Path, keep: Path, limit: int = KEEP_CACHES) -> None:
    """Remove the oldest token files beyond ``limit``. They are only copies of
    the corpus in another form and are made again when needed."""
    files = sorted(cache_dir.glob("corpus-*.tokens"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[limit:]:
        if old == keep:
            continue
        for path in (old, old.with_name(old.name + ".json")):
            try:
                path.unlink()
            except OSError:
                pass
