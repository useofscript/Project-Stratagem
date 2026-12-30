"""Fine-tune a Stratagem checkpoint on assistant-only JSONL conversations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import chat_priority
from .config import ModelConfig
from .model import StratagemLM
from .optim import PRECISIONS, LRSchedule, resolve_precision, train_step
from .sft import IGNORE_INDEX, SFTDataset
from .tokenizer_loader import load_tokenizer
from .train import atomic_torch_save, cpu_rng_states

SFT_STATE_VERSION = 1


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


def save_sft_state(
    output: Path,
    step: int,
    model: StratagemLM,
    optimizer: torch.optim.Optimizer,
    stopper: "EarlyStopping",
    history: list[dict[str, float | int]],
    fingerprint: dict[str, Any],
) -> None:
    """Save everything needed to continue an interrupted fine-tune."""
    atomic_torch_save({
        "format_version": SFT_STATE_VERSION,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "fingerprint": fingerprint,
        "best_loss": stopper.best_loss,
        "best_step": stopper.best_step,
        "checks_without_improvement": stopper.checks_without_improvement,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }, output / "sft_state.pt")


def load_sft_state(
    output: Path,
    model: StratagemLM,
    optimizer: torch.optim.Optimizer,
    stopper: "EarlyStopping",
    fingerprint: dict[str, Any],
    device: torch.device,
) -> tuple[int, list[dict[str, float | int]]]:
    """Restore an interrupted fine-tune. Refuses if any input or setting changed."""
    path = output / "sft_state.pt"
    if not path.is_file():
        raise FileNotFoundError(f"no fine-tuning state to resume at {path}")
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get("format_version") != SFT_STATE_VERSION:
        raise ValueError("unsupported fine-tuning state format")
    saved = state.get("fingerprint") or {}
    changed = sorted(key for key in set(saved) | set(fingerprint) if saved.get(key) != fingerprint.get(key))
    if changed:
        raise ValueError(
            "fine-tuning inputs or settings changed (" + ", ".join(changed) + "); refusing an unsafe resume. "
            "Use a new --out directory to start a different fine-tune."
        )
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    stopper.best_loss = float(state["best_loss"])
    stopper.best_step = state["best_step"]
    stopper.checks_without_improvement = int(state["checks_without_improvement"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if device.type == "cuda" and state.get("cuda_rng_states"):
        # torch.load(map_location="cuda") moves these to the GPU, but CUDA
        # only accepts RNG states as CPU byte tensors.
        torch.cuda.set_rng_state_all(cpu_rng_states(state["cuda_rng_states"]))
    return int(state["step"]), list(state["history"])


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
    parser.add_argument(
        "--checkpoint-every", type=int, default=100,
        help="optimizer steps between saves of the resumable state",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="continue an interrupted fine-tune from the state saved in --out",
    )
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--max-minutes", type=float,
        help="stop after this many minutes of training, then validate and save as at the last step",
    )
    chat_priority.add_argument(parser)
    args = parser.parse_args()
    if args.max_minutes is not None and args.max_minutes <= 0:
        parser.error("--max-minutes must be positive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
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
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    fingerprint = {
        "base_model_sha256": _file_digest(base / "model.pt"),
        "data_sha256": _file_digest(data_path),
        "validation_sha256": _file_digest(validation_path) if validation_path is not None else None,
        "lr_schedule": schedule.as_dict(),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "context": args.context,
        "early_stop_patience": args.early_stop_patience,
        "min_delta": args.min_delta,
    }
    start_step = 0
    if args.resume:
        try:
            start_step, history = load_sft_state(output, model, optimizer, stopper, fingerprint, device)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Resumed fine-tuning from step {start_step}")
    elif (output / "sft_state.pt").exists():
        parser.error(f"{output} already holds a fine-tuning run; pass --resume or choose a new --out")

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

    if start_step == 0:
        report_validation(0)
    model.train()
    step = start_step
    if stopper.should_stop:
        print(f"This fine-tune already stopped early at step {start_step}; nothing left to train")
    else:
        deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
        chat = chat_priority.ChatYield(enabled=chat_priority.enabled_from(args), deadline=deadline)
        for step in range(start_step + 1, args.steps + 1):
            lr = schedule.lr_at(step)
            loss_value, grad_norm = train_step(
                model, optimizer, batches, lr=lr, grad_accum=args.grad_accum,
                device=device, precision=precision, before_micro_batch=chat.wait,
            )
            if step == 1 or step % 25 == 0 or step == args.steps:
                print(
                    f"step {step}/{args.steps} | assistant-token loss {loss_value:.4f} "
                    f"| lr {lr:.2e} | grad-norm {grad_norm:.3f}"
                )
            out_of_time = deadline is not None and time.monotonic() >= deadline
            if step % args.eval_every == 0 or step == args.steps or out_of_time:
                report_validation(step)
            if step % args.checkpoint_every == 0 or step == args.steps or stopper.should_stop or out_of_time:
                save_sft_state(output, step, model, optimizer, stopper, history, fingerprint)
            if out_of_time:
                print(f"Time limit of {args.max_minutes:g} minutes reached at step {step}.")
                break
            if stopper.should_stop:
                print(
                    f"Stopping early at step {step}: no validation improvement in "
                    f"{stopper.checks_without_improvement} checks"
                )
                break
        if chat.summary():
            print(chat.summary())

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
