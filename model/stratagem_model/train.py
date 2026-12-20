"""Train a small Stratagem decoder model on a local plain-text corpus."""

import argparse
import math
from pathlib import Path

import torch

from .config import ModelConfig
from .model import StratagemLM
from .tokenizer import ByteTokenizer


def make_batches(tokens: torch.Tensor, batch_size: int, context: int, device: torch.device):
    # A batch start must leave room for context input tokens and context targets.
    max_start = tokens.numel() - context - 1
    if max_start < 0:
        raise ValueError(f"corpus is too small: need at least {context + 2} encoded tokens")
    while True:
        starts = torch.randint(0, max_start + 1, (batch_size,))
        x = torch.stack([tokens[i : i + context] for i in starts.tolist()])
        y = torch.stack([tokens[i + 1 : i + context + 1] for i in starts.tolist()])
        yield x.to(device), y.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt training corpus")
    parser.add_argument("--out", default="checkpoints/stratagem-small")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")

    torch.manual_seed(args.seed)
    text = Path(args.data).read_text(encoding="utf-8")
    tokenizer = ByteTokenizer()
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.context,
        d_model=args.width,
        n_heads=args.heads,
        n_layers=args.layers,
    )
    model = StratagemLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    batches = make_batches(tokens, args.batch_size, args.context, device)

    model.train()
    for step in range(1, args.steps + 1):
        x, y = next(batches)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            perplexity = math.exp(min(loss.item(), 20))
            print(f"step {step:>6}/{args.steps} | loss {loss.item():.4f} | ppl {perplexity:.2f}")

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config.__dict__}, output / "model.pt")
    config.save(output / "config.json")
    tokenizer.save(output / "tokenizer.json")
    print(f"Saved Stratagem checkpoint to {output.resolve()}")


if __name__ == "__main__":
    main()
