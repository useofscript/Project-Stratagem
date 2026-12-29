"""Build a tiny StratagemTraining folder for the picture session CI check.

Two small random text models (the old letter one and a word-piece one),
drawn-shape pictures saved as finished COCO-style shards, and a session
history saying how far the word-piece model has trained. Usage:

    python make-picture-fixture.py ROOT WORD_PIECE_STEPS
"""
import json
import sys
from pathlib import Path

import torch

from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.stratagem_bpe import StratagemBPE
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.vision_data import save_shard, synthetic_shapes

TEXT = ("\n<user>\n<image>\n\n</image>\nDescribe the picture.\n<assistant>\n"
        "a large red circle at the top left and a small blue square in the middle. " * 40)


def text_model(folder: Path, tokenizer, seed: int) -> None:
    if (folder / "model.pt").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=128, d_model=32, n_heads=2, n_layers=1)
    config.save(folder / "config.json")
    tokenizer.save(folder / "tokenizer.json")
    torch.save({"model": StratagemLM(config).state_dict()}, folder / "model.pt")


def main() -> None:
    root, steps = Path(sys.argv[1]), int(sys.argv[2])
    checkpoints = root / "checkpoints"
    text_model(checkpoints / "stratagem-60m", ByteTokenizer(), 0)
    text_model(checkpoints / "stratagem-bpe", StratagemBPE.train(TEXT, 300), 1)
    images_dir = root / "images" / "coco128"
    if not (images_dir / "COMPLETE.json").exists():
        images, captions = synthetic_shapes(120, 32, seed=5)
        save_shard(images_dir / "images-00000.pt", images, [[c] for c in captions], [{"id": i} for i in range(120)])
        (images_dir / "COMPLETE.json").write_text("{}\n")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "sessions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": "text", "status": "success", "model": "stratagem-bpe", "end_step": steps}) + "\n")


if __name__ == "__main__":
    main()
