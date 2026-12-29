"""Load the versioned tokenizer implementation stored with a checkpoint."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .bpe_tokenizer import ByteBPETokenizer
from .stratagem_bpe import FORMAT as STRATAGEM_BPE_FORMAT, StratagemBPE
from .tokenizer import ByteTokenizer


def load_tokenizer(path: str | Path) -> Any:
    source = Path(path)
    metadata = json.loads(source.read_text(encoding="utf-8"))
    tokenizer_type = metadata.get("type")
    if tokenizer_type == "stratagem-byte-v1":
        return ByteTokenizer.load(source)
    if tokenizer_type == "stratagem-byte-bpe-v1":
        return ByteBPETokenizer.load(source)
    if tokenizer_type == STRATAGEM_BPE_FORMAT:
        return StratagemBPE.load(source)
    raise ValueError(f"unsupported tokenizer type in {source}: {tokenizer_type!r}")
