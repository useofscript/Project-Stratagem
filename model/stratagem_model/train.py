"""Train Stratagem in restartable, bounded sessions on a local corpus."""
import argparse
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .model import StratagemLM
from .tokenizer import ByteTokenizer
from .tokenizer_loader import load_tokenizer


def make_batches(tokens: torch.Tensor, batch_size: int, context: int, device: torch.device):
    max_start = tokens.numel() - context - 1
    if max_start < 0:
        raise ValueError(f"corpus is too small: need at least {context + 2} encoded tokens")
    while True:
        starts = torch.randint(0, max_start + 1, (batch_size,))
        x = torch.stack([tokens[i : i + context] for i in starts.tolist()])
        y = torch.stack([tokens[i + 1 : i + context + 1] for i in starts.tolist()])
        yield x.to(device), y.to(device)


def corpus_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_checkpoint(
    output: Path,
    model: StratagemLM,
    optimizer: torch.optim.Optimizer,
    config: ModelConfig,
    tokenizer: Any,
    step: int,
    digest: str,
    tokenizer_fingerprint: str | None = None,
    validation_digest: str | None = None,
) -> None:
    tokenizer_fingerprint = tokenizer_fingerprint or hashlib.sha256(b"stratagem-byte-v1").hexdigest()
    state = {
        "format_version": 1,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.__dict__,
        "corpus_sha256": digest,
        "tokenizer_sha256": tokenizer_fingerprint,
        "validation_corpus_sha256": validation_digest,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    atomic_torch_save(state, output / "training_state.pt")
    atomic_torch_save({"model": model.state_dict(), "config": config.__dict__}, output / "model.pt")
    config.save(output / "config.json")
    tokenizer.save(output / "tokenizer.json")


def load_checkpoint(
    path: Path,
    model: StratagemLM,
    optimizer: torch.optim.Optimizer,
    config: ModelConfig,
    digest: str,
    device: torch.device,
    tokenizer_fingerprint: str | None = None,
    validation_digest: str | None = None,
) -> int:
    state_path = path / "training_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"resume state not found: {state_path}")
    state = torch.load(state_path, map_location=device, weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("unsupported training checkpoint format")
    if state.get("config") != config.__dict__:
        raise ValueError("resume configuration differs from the saved checkpoint")
    if state.get("corpus_sha256") != digest:
        raise ValueError("training corpus changed; refusing an unsafe resume")
    legacy_fingerprint = hashlib.sha256(b"stratagem-byte-v1").hexdigest()
    tokenizer_fingerprint = tokenizer_fingerprint or legacy_fingerprint
    if state.get("tokenizer_sha256", legacy_fingerprint) != tokenizer_fingerprint:
        raise ValueError("training tokenizer changed; refusing an unsafe resume")
    if state.get("validation_corpus_sha256") != validation_digest:
        raise ValueError("validation corpus changed; refusing an unsafe resume")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if device.type == "cuda" and state.get("cuda_rng_states"):
        torch.cuda.set_rng_state_all(state["cuda_rng_states"])
    return int(state["step"])


@torch.no_grad()
def evaluate_model(
    model: StratagemLM,
    tokens: torch.Tensor,
    context: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 20,
) -> tuple[float, float]:
    """Evaluate deterministic, evenly spaced windows without updating weights."""
    max_start = tokens.numel() - context - 1
    if max_start < 0:
        raise ValueError(f"validation corpus is too small: need at least {context + 2} encoded tokens")
    if max_batches < 1:
        raise ValueError("max_batches must be positive")

    count = min(max_batches * batch_size, max_start + 1)
    starts = torch.linspace(0, max_start, steps=count).long()
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for offset in range(0, starts.numel(), batch_size):
            batch_starts = starts[offset : offset + batch_size].tolist()
            x = torch.stack([tokens[i : i + context] for i in batch_starts]).to(device)
            y = torch.stack([tokens[i + 1 : i + context + 1] for i in batch_starts]).to(device)
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("validation produced a non-finite loss")
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    finally:
        model.train(was_training)
    mean_loss = total_loss / total_tokens
    return mean_loss, math.exp(min(mean_loss, 20))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt training corpus")
    parser.add_argument("--tokenizer", help="trained Stratagem tokenizer JSON; defaults to byte tokenizer")
    parser.add_argument("--validation-data", help="separate UTF-8 held-out corpus for validation")
    parser.add_argument("--eval-batches", type=int, default=20, help="maximum validation batches per checkpoint")
    parser.add_argument("--out", default="checkpoints/stratagem-small")
    parser.add_argument("--steps", type=int, default=1000, help="additional steps for this session")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="resume optimizer, RNG, and model state")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.checkpoint_every, args.eval_batches) < 1:
        parser.error("--steps, --batch-size, --checkpoint-every, and --eval-batches must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")

    data_path = Path(args.data)
    text = data_path.read_text(encoding="utf-8")
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else None
    if tokenizer_path is not None and not tokenizer_path.is_file():
        parser.error(f"tokenizer file not found: {tokenizer_path}")
    tokenizer = load_tokenizer(tokenizer_path) if tokenizer_path else ByteTokenizer()
    tokenizer_fingerprint = (
        corpus_digest(tokenizer_path)
        if tokenizer_path
        else hashlib.sha256(b"stratagem-byte-v1").hexdigest()
    )
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    digest = corpus_digest(data_path)

    validation_path = Path(args.validation_data) if args.validation_data else None
    validation_digest = corpus_digest(validation_path) if validation_path else None
    if validation_path and validation_digest == digest:
        parser.error("training and validation files must be different")
    validation_tokens = (
        torch.tensor(tokenizer.encode(validation_path.read_text(encoding="utf-8")), dtype=torch.long)
        if validation_path else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.context,
        d_model=args.width,
        n_heads=args.heads,
        n_layers=args.layers,
    )

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    model = StratagemLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = 0
    if args.resume:
        start_step = load_checkpoint(
            output, model, optimizer, config, digest, device,
            tokenizer_fingerprint=tokenizer_fingerprint, validation_digest=validation_digest
        )
        print(f"Resumed from global step {start_step}")
    batches = make_batches(tokens, args.batch_size, args.context, device)

    model.train()
    for local_step in range(1, args.steps + 1):
        x, y = next(batches)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        global_step = start_step + local_step
        if local_step == 1 or local_step % 50 == 0 or local_step == args.steps:
            perplexity = math.exp(min(loss.item(), 20))
            print(f"step {global_step:>8} | session {local_step:>5}/{args.steps} | loss {loss.item():.4f} | ppl {perplexity:.2f}")
        if local_step % args.checkpoint_every == 0 or local_step == args.steps:
            save_checkpoint(
                output, model, optimizer, config, tokenizer, global_step, digest,
                tokenizer_fingerprint=tokenizer_fingerprint, validation_digest=validation_digest
            )
            print(f"Checkpoint saved at global step {global_step}")
            if validation_tokens is not None:
                val_loss, val_ppl = evaluate_model(
                    model, validation_tokens, args.context, args.batch_size,
                    device, args.eval_batches
                )
                print(f"validation | loss {val_loss:.4f} | ppl {val_ppl:.2f}")

    print(f"Session complete. Global step: {start_step + args.steps}. Checkpoint: {output.resolve()}")


if __name__ == "__main__":
    main()
