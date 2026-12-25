"""Train Stratagem in restartable, bounded sessions on a local corpus."""
import argparse
import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .model import StratagemLM
from .optim import PRECISIONS, LRSchedule, resolve_precision, train_step
from .tokenizer import BYTE_OFFSET, ByteTokenizer
from .tokenizer_loader import load_tokenizer


class SpikeGuard:
    """Says when a gradient is so much larger than usual that the update
    should be skipped. A run of growing gradient spikes is how a long
    training run at a constant learning rate falls apart.

    Tracks a slow running average of log gradient norms. The first
    ``warmup`` steps of a session are never skipped, so the average settles.
    """

    def __init__(self, factor: float, warmup: int = 50, floor: float = 1.0) -> None:
        self.factor, self.warmup, self.floor = factor, warmup, floor
        self.log_average: float | None = None
        self.seen = 0
        self.skipped = 0

    def limit(self) -> float | None:
        if self.factor <= 0 or self.log_average is None or self.seen < self.warmup:
            return None
        return max(self.floor, math.exp(self.log_average) * self.factor)

    def record(self, grad_norm: float) -> None:
        limit = self.limit()
        if limit is not None and grad_norm > limit:
            self.skipped += 1
        value = math.log(max(grad_norm, 1e-6))
        if limit is not None:
            value = min(value, math.log(limit))  # a spike moves the average only a little
        self.log_average = value if self.log_average is None else 0.98 * self.log_average + 0.02 * value
        self.seen += 1


def make_batches(tokens: torch.Tensor, batch_size: int, context: int, device: torch.device,
                 offset: int = 0):
    """Yield random training windows.

    ``tokens`` may be stored compactly (for example raw UTF-8 bytes as
    uint8); each batch is converted to int64 and shifted by ``offset``.
    """
    max_start = tokens.numel() - context - 1
    if max_start < 0:
        raise ValueError(f"corpus is too small: need at least {context + 2} encoded tokens")
    while True:
        starts = torch.randint(0, max_start + 1, (batch_size,))
        window = torch.stack([tokens[i : i + context + 1] for i in starts.tolist()]).long()
        if offset:
            window += offset
        yield window[:, :-1].to(device), window[:, 1:].to(device)


def load_byte_tokens(path: Path) -> torch.Tensor:
    """Read a UTF-8 corpus as raw bytes, one uint8 per byte.

    The byte tokenizer's ids are these bytes plus ``BYTE_OFFSET``, so this
    is the same token stream as ``ByteTokenizer().encode(text)`` at an eighth
    of the memory, without building a Python list. That matters once the
    corpus is gigabytes.
    """
    size = path.stat().st_size
    if size == 0:
        return torch.empty(0, dtype=torch.uint8)
    return torch.from_file(str(path), shared=False, size=size, dtype=torch.uint8)


def _check_corpus_length(tokens: torch.Tensor, context: int, label: str) -> None:
    if tokens.numel() < context + 2:
        raise ValueError(f"{label} corpus is too small: need at least {context + 2} encoded tokens")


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
    training_options: dict[str, Any] | None = None,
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
        "training_options": training_options,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    atomic_torch_save(state, output / "training_state.pt")
    atomic_torch_save({"model": model.state_dict(), "config": config.__dict__}, output / "model.pt")
    config.save(output / "config.json")
    tokenizer.save(output / "tokenizer.json")


def load_initial_weights(path: Path, model: StratagemLM, config: ModelConfig, device: torch.device) -> None:
    """Copy model weights from an earlier run into a fresh run.

    ``path`` is a ``model.pt`` file or a checkpoint folder that holds one.
    Only the weights move over: the optimizer, step count and schedule start
    fresh, so this is how training continues on a changed corpus.
    """
    weights_path = path / "model.pt" if path.is_dir() else path
    if not weights_path.is_file():
        raise FileNotFoundError(f"initial weights not found: {weights_path}")
    saved = torch.load(weights_path, map_location=device, weights_only=True)
    if saved.get("config") != config.__dict__:
        raise ValueError("initial weights were trained with a different model configuration")
    model.load_state_dict(saved["model"])


def cpu_rng_states(states: list[torch.Tensor]) -> list[torch.Tensor]:
    """Return RNG states as CPU byte tensors, wherever torch.load put them."""
    return [state.detach().to(device="cpu", dtype=torch.uint8) for state in states]


def load_checkpoint(
    path: Path,
    model: StratagemLM,
    optimizer: torch.optim.Optimizer,
    config: ModelConfig,
    digest: str,
    device: torch.device,
    tokenizer_fingerprint: str | None = None,
    validation_digest: str | None = None,
    training_options: dict[str, Any] | None = None,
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
    saved_options = state.get("training_options")
    if training_options is not None and saved_options is not None and saved_options != training_options:
        changed = sorted(
            key for key in set(saved_options) | set(training_options)
            if saved_options.get(key) != training_options.get(key)
        )
        raise ValueError(
            "training schedule changed (" + ", ".join(changed) + "); refusing an unsafe resume. "
            "Start a new checkpoint directory to train with different settings."
        )
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if device.type == "cuda" and state.get("cuda_rng_states"):
        # torch.load(map_location="cuda") moves these to the GPU, but CUDA
        # only accepts RNG states as CPU byte tensors.
        torch.cuda.set_rng_state_all(cpu_rng_states(state["cuda_rng_states"]))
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
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="peak learning rate")
    parser.add_argument("--warmup-steps", type=int, default=0, help="linear warmup steps from 0 to the peak rate")
    parser.add_argument(
        "--total-steps", type=int,
        help="planned length of the whole run; enables cosine decay after warmup (default: constant rate)",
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
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--skip-spike-factor", type=float, default=8.0,
        help="skip an update whose gradient norm is more than this many times the recent typical norm "
             "(guards against loss spikes that can wreck training); 0 turns it off",
    )
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument(
        "--max-minutes", type=float,
        help="end the session after this many minutes of training, saving a checkpoint first",
    )
    parser.add_argument("--resume", action="store_true", help="resume optimizer, RNG, and model state")
    parser.add_argument(
        "--init-from",
        help="start a new run from the weights of an earlier checkpoint folder or model.pt (ignored with --resume)",
    )
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.checkpoint_every, args.eval_batches) < 1:
        parser.error("--steps, --batch-size, --checkpoint-every, and --eval-batches must be positive")
    if args.grad_accum < 1:
        parser.error("--grad-accum must be positive")
    try:
        schedule = LRSchedule(
            peak=args.learning_rate, warmup_steps=args.warmup_steps,
            total_steps=args.total_steps, min_ratio=args.min_lr_ratio,
        )
    except ValueError as exc:
        parser.error(str(exc))

    data_path = Path(args.data)
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else None
    if tokenizer_path is not None and not tokenizer_path.is_file():
        parser.error(f"tokenizer file not found: {tokenizer_path}")
    tokenizer = load_tokenizer(tokenizer_path) if tokenizer_path else ByteTokenizer()
    tokenizer_fingerprint = (
        corpus_digest(tokenizer_path)
        if tokenizer_path
        else hashlib.sha256(b"stratagem-byte-v1").hexdigest()
    )
    if tokenizer_path is None:
        # Byte tokenizer: keep the corpus as raw bytes and shift each batch.
        tokens = load_byte_tokens(data_path)
        token_offset = BYTE_OFFSET
    else:
        tokens = torch.tensor(tokenizer.encode(data_path.read_text(encoding="utf-8")), dtype=torch.long)
        token_offset = 0
    digest = corpus_digest(data_path)

    validation_path = Path(args.validation_data) if args.validation_data else None
    validation_digest = corpus_digest(validation_path) if validation_path else None
    if validation_path and validation_digest == digest:
        parser.error("training and validation files must be different")
    validation_tokens = (
        torch.tensor(tokenizer.encode(validation_path.read_text(encoding="utf-8")), dtype=torch.long)
        if validation_path else None
    )
    try:
        _check_corpus_length(tokens, args.context, "training")
        if validation_tokens is not None:
            _check_corpus_length(validation_tokens, args.context, "validation")
    except ValueError as exc:
        parser.error(str(exc))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        precision = resolve_precision(args.precision, device)
    except ValueError as exc:
        parser.error(str(exc))
    training_options = {
        "lr_schedule": schedule.as_dict(),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
    }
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
            tokenizer_fingerprint=tokenizer_fingerprint, validation_digest=validation_digest,
            training_options=training_options,
        )
        print(f"Resumed from global step {start_step}")
    elif args.init_from:
        load_initial_weights(Path(args.init_from), model, config, device)
        print(f"Started from the weights in {args.init_from}")
    batches = make_batches(tokens, args.batch_size, args.context, device, offset=token_offset)
    print(
        f"Precision: {'bf16 autocast' if precision is not None else 'fp32'} | "
        f"effective batch: {args.batch_size * args.grad_accum} sequences"
    )

    model.train()
    deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    global_step = start_step
    spikes = SpikeGuard(args.skip_spike_factor)
    for local_step in range(1, args.steps + 1):
        global_step = start_step + local_step
        lr = schedule.lr_at(global_step)
        loss_value, grad_norm = train_step(
            model, optimizer, batches, lr=lr, grad_accum=args.grad_accum,
            device=device, precision=precision, skip_above=spikes.limit(),
        )
        spikes.record(grad_norm)
        out_of_time = deadline is not None and time.monotonic() >= deadline
        last = local_step == args.steps or out_of_time
        if local_step == 1 or local_step % 50 == 0 or last:
            perplexity = math.exp(min(loss_value, 20))
            print(
                f"step {global_step:>8} | session {local_step:>5}/{args.steps} | loss {loss_value:.4f} "
                f"| ppl {perplexity:.2f} | lr {lr:.2e} | grad-norm {grad_norm:.3f}"
            )
        if local_step % args.checkpoint_every == 0 or last:
            save_checkpoint(
                output, model, optimizer, config, tokenizer, global_step, digest,
                tokenizer_fingerprint=tokenizer_fingerprint, validation_digest=validation_digest,
                training_options=training_options,
            )
            print(f"Checkpoint saved at global step {global_step}")
            if validation_tokens is not None:
                val_loss, val_ppl = evaluate_model(
                    model, validation_tokens, args.context, args.batch_size,
                    device, args.eval_batches
                )
                print(f"validation | loss {val_loss:.4f} | ppl {val_ppl:.2f}")
        if out_of_time:
            print(f"Time limit of {args.max_minutes:g} minutes reached.")
            break

    if spikes.skipped:
        print(f"Skipped {spikes.skipped} updates with unusually large gradients.")
    print(f"Session complete. Global step: {global_step}. Checkpoint: {output.resolve()}")

if __name__ == "__main__":
    main()
