import json

import torch

from stratagem_model import token_cache
from stratagem_model.stratagem_bpe import StratagemBPE
from stratagem_model.train import load_cached_tokens

TEXT = "The quick brown fox jumps over the lazy dog.\nlocal x = 12 + 7\n" * 300 + "café 🤖 ünïcödé\n" * 50


def setup(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    tokenizer = StratagemBPE.train(TEXT, 380)
    path = tmp_path / "tok.json"
    tokenizer.save(path)
    return corpus, path, tokenizer


def test_chunks_end_at_newlines_and_cover_the_file(tmp_path):
    corpus, _, _ = setup(tmp_path)
    bounds = token_cache.chunk_bounds(corpus, chunk_bytes=1000)
    data = corpus.read_bytes()
    assert bounds[0][0] == 0 and bounds[-1][1] == len(data)
    for (_start, end), (next_start, _) in zip(bounds, bounds[1:]):
        assert end == next_start and data[end - 1:end] == b"\n"


def test_cache_matches_direct_encoding_and_is_reused(tmp_path, monkeypatch):
    corpus, path, tokenizer = setup(tmp_path)
    monkeypatch.setattr(token_cache, "CHUNK_BYTES", 2048)
    sha, tok_sha = token_cache.file_sha256(corpus), tokenizer.fingerprint()
    out, meta = token_cache.ensure(corpus, path, tmp_path / "cache", corpus_sha=sha, tokenizer_sha=tok_sha, workers=1)
    ids = load_cached_tokens(out)
    assert ids.dtype == torch.int16
    assert tokenizer.decode(ids.tolist()) == TEXT
    assert meta["tokens"] == ids.numel()
    stamp = out.stat().st_mtime_ns
    again, _ = token_cache.ensure(corpus, path, tmp_path / "cache", corpus_sha=sha, tokenizer_sha=tok_sha)
    assert again == out and out.stat().st_mtime_ns == stamp


def test_parallel_encoding_gives_the_same_ids(tmp_path):
    corpus, path, tokenizer = setup(tmp_path)
    sha, tok_sha = token_cache.file_sha256(corpus), tokenizer.fingerprint()
    one = token_cache.build(corpus, path, tmp_path / "one.tokens", corpus_sha=sha, tokenizer_sha=tok_sha, workers=1)
    two = token_cache.build(corpus, path, tmp_path / "two.tokens", corpus_sha=sha, tokenizer_sha=tok_sha, workers=2)
    assert one["tokens"] == two["tokens"]
    assert (tmp_path / "one.tokens").read_bytes() == (tmp_path / "two.tokens").read_bytes()
    assert json.loads((tmp_path / "two.tokens.json").read_text())["tokenizer_sha256"] == tok_sha


def test_prune_keeps_the_newest_files(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    import os
    import time
    files = []
    for index in range(5):
        path = cache / f"corpus-{index:012d}-tok-x.tokens"
        path.write_bytes(b"\0\0")
        os.utime(path, (time.time() + index, time.time() + index))
        files.append(path)
    token_cache.prune(cache, keep=files[-1], limit=3)
    assert sorted(p.name for p in cache.glob("*.tokens")) == sorted(p.name for p in files[2:])
