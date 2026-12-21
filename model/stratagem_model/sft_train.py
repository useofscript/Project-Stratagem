"""Fine-tune a Stratagem checkpoint on assistant-only JSONL conversations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import ModelConfig
from .model import StratagemLM
from .optim import PRECISIONS, LRSchedule, resolve_precision, train_step
from .sft import IGNORE_INDEX, SFTDataset
from .tokenizer_loader import load_tokenizer


def cycle_batches(loader: DataLoader, device: torch.device) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield batches forever, reshuffling each pass when the loader shuffles."""
    while True:
        for input_ids, targets in loader:
            yield input_ids.to(device), targets.to(device)


@torch.no_grad()
def evaluate_sft(
    model: StratagemLM,
    dataset: Dataset,
    batch_size: int,
    device: torch.device,
) -> tuple[float, int]:
    """Assistant-token loss over a whole held-out dataset, weighted by token count.

    Returns the mean loss and the number of assistant target tokens scored.
    Uses no randomness and does not change the model's weights or mode.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for input_ids, targets in loader:
            input_ids, targets = input_ids.to(device), targets.to(device)
            logits, _ = model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                ignore_index=IGNORE_INDEX, reduction="sum",
            )
            if not torch.isfinite(loss):
                raise RuntimeError("validation produced a non-finite loss")
            total_loss += loss.item()
            total_tokens += int((targets != IGNORE_INDEX).sum().item())
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("validation data contains no assistant-target tokens")
    return total_loss / total_tokens, total_tokens


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_sft_checkpoint(output: Path, model: StratagemLM, config: ModelConfig, tokenizer) -> None:
    """Write inference weights, config and tokenizer; the weights file is replaced atomically."""
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "model.pt.tmp"
    torch.save({"model": model.state_dict(), "config": config.__dict__}, temporary)
    os.replace(temporary, output / "model.pt")
    config.save(output / "config.json")
    tokenizer.save(output / "tokenizer.json")


class EarlyStopping:
    """Track the best validation loss and say when to stop.

    ``patience`` is the number of validation checks in a row without an
    improvement of more than ``min_delta`` before training stops. ``None``
    never stops early but still tracks the best result.
    """

    def __init__(self, patience: int | None = None, min_delta: float = 0.0) -> None:
        if patience is not None and patience < 1:
            raise ValueError("patience must be positive")
        if min_delta < 0:
            raise ValueError("min_delta must not be negative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.best_step: int | None = None
        self.checks_without_improvement = 0

    def update(self, step: int, loss: float) -> bool:
        """Record a validation loss. Returns True when it is a new best."""
        if loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_step = loss, step
            self.checks_without_improvement = 0
            return True
        self.checks_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.patience is not None and self.checks_without_improvement >= self.patience


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="base checkpoint directory")
    parser.add_argument("--data", required=True, help="JSONL conversations with a messages array")
    parser.add_argument("--validation-data", help="held-out JSONL conversations, e.g. from stratagem-prepare-sft")
    parser.add_argument("--eval-every", type=int, default=100, help="optimizer steps between validation checks")
    parser.add_argument("--out", required=True, help="output fine-tuned checkpoint directory")
    parser.add_argument("--steps", type=int, default=500, help="optimizer steps")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="peak learning rate")
    parser.add_argument("--warmup-steps", type=int, default=0, help="linear warmup steps from 0 to the peak rate")
    parser.add_argument(
        "--decay", choices=("none", "cosine"), default="none",
        help="cosine decays the rate to --min-lr-ratio of the peak by the last step",
    )
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="final rate as a fraction of the peak")
    parser.add_argument(
        "--grad-accum", type=int, default=1,
        help="micro-batches per optimizer step; effective batch = batch-size x grad-accum",
    )
    parser.add_argument(
        "--precision", choices=PRECISIONS, default="auto",
        help="auto uses bf16 autocast on GPUs that support it and fp32 otherwise",
    )
    parser.add_argument(
        "--early-stop-patience", type=int,
        help="stop after this many validation checks in a row without improvement (needs --validation-data)",
    )
    parser.add_argument(
        "--min-delta", type=float, default=0.0,
        help="smallest drop in validation loss that counts as an improvement",
    )
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.early_stop_patience is not None and not args.validation_data:
        parser.error("--early-stop-patience needs --validation-data")
    try:
        stopper = EarlyStopping(args.early_stop_patience, args.min_delta)
    except ValueError as exc:
        parser.error(str(exc))
    if min(args.steps, args.batch_size, args.context, args.grad_accum, args.eval_every) < 1:
        parser.error("steps, batch-size, context, grad-accum, and eval-every must be positive")
    try:
        schedule = LRSchedule(
            peak=args.learning_rate,
            warmup_steps=args.warmup_steps,
            total_steps=args.steps if args.decay == "cosine" else None,
            min_ratio=args.min_lr_ratio,
        )
    except ValueError as exc:
        parser.error(str(exc))

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        precision = resolve_precision(args.precision, device)
    except ValueError as exc:
        parser.error(str(exc))
    base = Path(args.checkpoint)
    config = ModelConfig.load(base / "config.json")
    if args.context > config.context_length:
        parser.error(f"--context cannot exceed checkpoint context length ({config.context_length})")

    tokenizer = load_tokenizer(base / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        parser.error("checkpoint tokenizer vocabulary does not match model configuration")

    data_path = Path(args.data)
    validation_path = Path(args.validation_data) if args.validation_data else None
    if validation_path is not None and _file_digest(validation_path) == _file_digest(data_path):
        parser.error("training and validation files must be different")

    model = StratagemLM(config).to(device)
    state = torch.load(base / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    try:
        dataset = SFTDataset(data_path, context_length=args.context, tokenizer=tokenizer)
    except ValueError as exc:
        parser.error(f"training data: {exc}")
    validation = None
    if validation_path is not None:
        try:
            validation = SFTDataset(validation_path, context_length=args.context, tokenizer=tokenizer)
        except ValueError as exc:
            parser.error(f"validation data: {exc}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    batches = cycle_batches(loader, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(
        f"Precision: {'bf16 autocast' if precision is not None else 'fp32'} | "
        f"effective batch: {args.batch_size * args.grad_accum} sequences | "
        f"{len(dataset)} training windows"
    )

    output = Path(args.out)
    history: list[dict[str, float | int]] = []

    def report_validation(step: int) -> None:
        if validation is None:
            return
        val_loss, scored = evaluate_sft(model, validation, args.batch_size, device)
        improved = stopper.update(step, val_loss)
        history.append({"step": step, "validation_loss": val_loss})
        print(
            f"validation | step {step} | assistant-token loss {val_loss:.4f} "
            f"| ppl {math.exp(min(val_loss, 20)):.2f} | {scored} tokens"
            + (" | best so far, saved" if improved else "")
        )
        if improved:
            save_sft_checkpoint(output, model, config, tokenizer)

    report_validation(0)
    model.train()
    for step in range(1, args.steps + 1):
        lr = schedule.lr_at(step)
        loss_value, grad_norm = train_step(
            model, optimizer, batches, lr=lr, grad_accum=args.grad_accum,
            device=device, precision=precision,
        )
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(
                f"step {step}/{args.steps} | assistant-token loss {loss_value:.4f} "
                f"| lr {lr:.2e} | grad-norm {grad_norm:.3f}"
            )
        if step % args.eval_every == 0 or step == args.steps:
            report_validation(step)
            if stopper.should_stop:
                print(
                    f"Stopping early at step {step}: no validation improvement in "
                    f"{stopper.checks_without_improvement} checks"
                )
                break

    if validation is None:
        save_sft_checkpoint(output, model, config, tokenizer)
        print(f"Saved fine-tuned Stratagem checkpoint to {output.resolve()}")
        return
    save_sft_checkpoint(output / "last", model, config, tokenizer)
    report = {
        "best_step": stopper.best_step,
        "best_validation_loss": stopper.best_loss,
        "last_step": step,
        "stopped_early": stopper.should_stop,
        "history": history,
    }
    (output / "sft_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Best validation loss {stopper.best_loss:.4f} at step {stopper.best_step}; "
        f"saved to {output.resolve()}. Final weights are in {(output / 'last').resolve()}"
    )


if __name__ == "__main__":
    main()
