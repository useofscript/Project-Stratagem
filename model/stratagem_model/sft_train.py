"""Fine-tune a Stratagem checkpoint on assistant-only JSONL conversations."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .model import StratagemLM
from .sft import SFTDataset
from .tokenizer_loader import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="base checkpoint directory")
    parser.add_argument("--data", required=True, help="JSONL conversations with a messages array")
    parser.add_argument("--out", required=True, help="output fine-tuned checkpoint directory")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.context) < 1 or args.learning_rate <= 0:
        parser.error("steps, batch-size, context, and learning-rate must be positive")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(args.checkpoint)
    config = ModelConfig.load(base / "config.json")
    if args.context > config.context_length:
        parser.error(f"--context cannot exceed checkpoint context length ({config.context_length})")

    tokenizer = load_tokenizer(base / "tokenizer.json")\n    if tokenizer.vocab_size != config.vocab_size:\n        parser.error("checkpoint tokenizer vocabulary does not match model configuration")\n\n    model = StratagemLM(config).to(device)
    state = torch.load(base / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    dataset = SFTDataset(args.data, context_length=args.context, tokenizer=tokenizer)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    step = 0
    while step < args.steps:
        for input_ids, targets in loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            _, loss = model(input_ids, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("SFT produced a non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0 or step == args.steps:
                print(f"step {step}/{args.steps} | assistant-token loss {loss.item():.4f}")
            if step >= args.steps:
                break

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config.__dict__}, output / "model.pt")
    config.save(output / "config.json")
    tokenizer.save(output / "tokenizer.json")
    print(f"Saved fine-tuned Stratagem checkpoint to {output.resolve()}")


if __name__ == "__main__":
    main()
