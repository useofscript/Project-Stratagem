"""A deterministic UTF-8 byte tokenizer used for the first training milestone.

This is intentionally a small, reversible baseline, not the final learned BPE
vocabulary. Byte-level tokens let the model train without downloading a third-
party tokenizer or inheriting another model's vocabulary.
"""

from pathlib import Path

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
VOCAB_SIZE = BYTE_OFFSET + 256


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    bos_id = BOS_ID
    eos_id = EOS_ID

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            if BYTE_OFFSET <= token_id < VOCAB_SIZE:
                raw.append(token_id - BYTE_OFFSET)
            elif not skip_special_tokens:
                raw.extend({PAD_ID: b"<pad>", BOS_ID: b"<bos>", EOS_ID: b"<eos>"}.get(token_id, b""))
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            '{"type":"stratagem-byte-v1","vocab_size":259,"special_tokens":{"pad":0,"bos":1,"eos":2}}\n',
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        import json

        metadata = json.loads(Path(path).read_text(encoding="utf-8"))
        if metadata.get("type") != "stratagem-byte-v1" or metadata.get("vocab_size") != VOCAB_SIZE:
            raise ValueError("unsupported Stratagem tokenizer format")
        return cls()
