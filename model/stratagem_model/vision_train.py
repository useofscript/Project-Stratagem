"""Train Stratagem's vision encoder to caption pictures, in bounded sessions.

Default mode (stage V1 in docs/MULTIMODAL.md): load an existing text
checkpoint, keep the language model frozen, and train only the new vision
encoder and projector. The text checkpoint is read, never written.

``--tiny-lm`` instead builds a small language model from random weights and
trains everything together. That is for tests and for the synthetic-shapes
warm-up, not for real use.

Nothing here downloads anything. Real pictures come from shards written by
``stratagem-fetch-coco``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

from . import chat_priority
from .config import ModelConfig
from .model import StratagemLM
from .optim import PRECISIONS, LRSchedule, autocast_context, resolve_precision
from .tokenizer import ByteTokenizer
from .tokenizer_loader import load_tokenizer
from .vision import StratagemVLM, VisionConfig, pixels_from_uint8
from .vision_data import (
    ImageCaptionSource,
    caption_accuracy,
    collate,
    encode_image_example,
    human_count,
    load_shards,
    parameter_count,
    synthetic_shapes,
)

STATE_FILE = "vision_state.pt"
WEIGHTS_FILE = "vision.pt"
TINY_LM = dict(context_length=256, d_model=128, n_heads=4, n_layers=2)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_language_model(directory: Path, device: torch.device) -> tuple[StratagemLM, Any, str]:
    config = ModelConfig.load(directory / "config.json")
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary does not match model configuration")
    weights = directory / "model.pt"
    state = torch.load(weights, map_location=device, weights_only=True)
    model = StratagemLM(config).to(device)
    model.load_state_dict(state["model"])
    return model, tokenizer, file_digest(weights)


def build_model(args, device: torch.device) -> tuple[StratagemVLM, Any, str]:
    if args.tiny_lm:
        torch.manual_seed(args.seed)
        lm = StratagemLM(ModelConfig(vocab_size=ByteTokenizer.vocab_size, **TINY_LM)).to(device)
        tokenizer, lm_digest = ByteTokenizer(), "tiny-lm"
    else:
        lm, tokenizer, lm_digest = load_language_model(Path(args.lm_checkpoint), device)
    config = VisionConfig(image_size=args.image_size, patch_size=args.patch_size, d_model=args.vision_width,
                          n_heads=args.vision_heads, n_layers=args.vision_layers, lm_width=lm.config.d_model)
    torch.manual_seed(args.seed + 1)
    vlm = StratagemVLM(lm, config, freeze_language_model=not (args.tiny_lm or args.train_lm)).to(device)
    return vlm, tokenizer, lm_digest


def load_source(args) -> tuple[ImageCaptionSource, ImageCaptionSource, str]:
    """Return (training source, held-out source, data description)."""
    if args.data == "synthetic":
        images, captions = synthetic_shapes(args.synthetic_count, args.image_size, seed=args.seed)
        held_images, held_captions = synthetic_shapes(32, args.image_size, seed=args.seed + 10_000)
        return (ImageCaptionSource(images, captions), ImageCaptionSource(held_images, held_captions),
                f"synthetic:{args.synthetic_count}:{args.seed}:{args.image_size}")
    source = load_shards(args.data, limit=args.max_images, image_size=args.image_size)
    train, hold = split_held_out(source)
    return train, hold, f"shards:{len(source)}:{args.image_size}"


def split_held_out(source: ImageCaptionSource) -> tuple[ImageCaptionSource, ImageCaptionSource]:
    """(training pictures, held-out pictures). The split depends only on the
    number of pictures, so every picture model trained on the same shards is
    scored on the same pictures it never saw."""
    count = len(source)
    if count < 2:
        raise ValueError("need at least two pictures")
    held = min(256, max(1, count // 50))
    order = list(range(count))
    random.Random(1234).shuffle(order)
    held_ids, train_ids = order[:held], order[held:]
    train = ImageCaptionSource(source.images[train_ids], [source.captions[i] for i in train_ids])
    hold = ImageCaptionSource(source.images[held_ids], [source.captions[i] for i in held_ids])
    return train, hold


def save_checkpoint(out: Path, vlm: StratagemVLM, optimizer, step: int, meta: dict) -> None:
    payload = vlm.vision_state_dict()
    if not vlm.freeze_language_model:
        payload["language_model"] = vlm.language_model.state_dict()
        payload["language_model_config"] = vlm.language_model.config.__dict__
    _atomic_save({**payload, "optimizer": optimizer.state_dict(), "step": step, "meta": meta,
                  "cpu_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
                 out / STATE_FILE)
    _atomic_save({**payload, "meta": meta}, out / WEIGHTS_FILE)
    vlm.config.save(out / "vision_config.json")
    (out / "vision_meta.json").write_text(json.dumps({**meta, "step": step}, indent=2) + "\n", encoding="utf-8")


def init_vision(vlm: StratagemVLM, folder: Path) -> None:
    """Start the encoder and projector from another picture model's weights.

    Used when the picture reader moves to a new text model: what the encoder
    learned about pictures carries over, and the projector (which maps picture
    vectors into the text model) only has to adapt. The text model itself is
    not touched. Refuses a picture model of a different shape.
    """
    saved = VisionConfig.load(folder / "vision_config.json")
    if saved.__dict__ != vlm.config.__dict__:
        raise ValueError(f"--init-vision: {folder} has a different picture encoder shape "
                         f"({saved.__dict__} vs {vlm.config.__dict__})")
    state = torch.load(folder / WEIGHTS_FILE, map_location="cpu", weights_only=True)
    vlm.load_vision_state_dict(state)


def load_checkpoint(out: Path, vlm: StratagemVLM, optimizer, meta: dict, device: torch.device) -> int:
    # Load on the CPU: the random-number states must stay CPU byte tensors
    # (loading them onto the GPU made resuming fail), and load_state_dict
    # moves weights and optimizer state to the model's device anyway.
    state = torch.load(out / STATE_FILE, map_location="cpu", weights_only=True)
    saved = state.get("meta", {})
    for key in ("lm_sha256", "data", "vision_config", "train_lm"):
        if saved.get(key) != meta.get(key):
            raise ValueError(f"cannot resume: {key} changed since the last session "
                             f"({saved.get(key)!r} -> {meta.get(key)!r}); use a new --out folder")
    vlm.load_vision_state_dict(state)
    if "language_model" in state:
        vlm.language_model.load_state_dict(state["language_model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"].cpu())
    cuda_states = state.get("cuda_rng") or []
    if torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])
    return int(state["step"])


@torch.no_grad()
def caption_losses(vlm: StratagemVLM, tokenizer: Any, held: ImageCaptionSource, device: torch.device,
                   precision, *, count: int = 64) -> tuple[float, float]:
    """(loss per caption token, loss per caption byte) on the first ``count``
    held-out pictures, each with its first caption.

    The per-byte number means the same thing for every tokenizer (a caption's
    closing end mark counts as one byte), so a letter-by-letter picture model
    and a word-piece one can be compared. For the letter model both numbers
    are the same.
    """
    patches = vlm.config.num_patches
    context = vlm.language_model.config.context_length
    total_loss, tokens, letters = 0.0, 0, 0
    for start in range(0, min(len(held), count), 16):
        stop = min(start + 16, len(held), count)
        captions = [held.captions[i][0] for i in range(start, stop)]
        examples = [encode_image_example(tokenizer, caption, patches, context) for caption in captions]
        ids, mask, targets = collate(examples, tokenizer.pad_id)
        pixels = pixels_from_uint8(held.images[start:stop]).to(device)
        with autocast_context(device, precision):
            logits, _ = vlm(ids.to(device), mask.to(device), pixels)
        targets = targets.to(device)
        total_loss += float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100, reduction="sum"))
        tokens += int((targets != -100).sum())
        # Count only the caption bytes that fitted in the context.
        for example in examples:
            kept = [t for t in example[2].tolist() if t != -100]
            ended = bool(kept) and kept[-1] == tokenizer.eos_id
            letters += len(tokenizer.decode(kept[:-1] if ended else kept).encode("utf-8")) + int(ended)
    return total_loss / max(1, tokens), total_loss / max(1, letters)


@torch.no_grad()
def evaluate(vlm: StratagemVLM, tokenizer: Any, held: ImageCaptionSource, device: torch.device,
             precision, *, samples: int = 4, max_tokens: int = 160
             ) -> tuple[float, float, list[tuple[str, str]], float]:
    """Held-out caption loss, word-overlap score, a few example captions and
    the held-out loss per caption byte."""
    vlm.eval()
    patches = vlm.config.num_patches
    context = vlm.language_model.config.context_length
    held_loss, per_byte = caption_losses(vlm, tokenizer, held, device, precision)
    shown, scores = [], []
    for i in range(min(samples, len(held))):
        ids, mask, _ = encode_image_example(tokenizer, None, patches, context)
        pixels = pixels_from_uint8(held.images[i:i + 1]).to(device)
        with autocast_context(device, precision):
            new = vlm.describe(ids[None].to(device), mask[None].to(device), pixels,
                               max_new_tokens=max_tokens, eos_id=tokenizer.eos_id)
        text = tokenizer.decode(new)
        scores.append(max(caption_accuracy(text, c) for c in held.captions[i]))
        shown.append((held.captions[i][0], text))
    vlm.train()
    return held_loss, sum(scores) / max(1, len(scores)), shown, per_byte


def run(args) -> dict:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(args.seed)
    precision = resolve_precision(args.precision, device)
    vlm, tokenizer, lm_digest = build_model(args, device)
    train, held, data_description = load_source(args)
    meta = {"lm_sha256": lm_digest, "data": data_description, "vision_config": vlm.config.__dict__,
            "train_lm": not vlm.freeze_language_model,
            "lm_checkpoint": None if args.tiny_lm else str(Path(args.lm_checkpoint).resolve()),
            "init_vision": str(Path(args.init_vision).resolve()) if args.init_vision else None}
    optimizer = torch.optim.AdamW(vlm.trainable_parameters(), lr=args.learning_rate, weight_decay=0.05,
                                  betas=(0.9, 0.98))
    schedule = LRSchedule(args.learning_rate, args.warmup_steps, args.total_steps)
    out = Path(args.out)
    step = 0
    if args.resume and (out / STATE_FILE).exists():
        step = load_checkpoint(out, vlm, optimizer, meta, device)
        print(f"Resumed at step {step}.")
    elif args.init_vision:
        init_vision(vlm, Path(args.init_vision))
        print(f"Started the picture encoder from {args.init_vision} (fresh optimizer, step 0).")
    trainable = sum(p.numel() for p in vlm.trainable_parameters())
    print(f"Vision encoder {human_count(parameter_count(vlm.vision))} + projector "
          f"{human_count(parameter_count(vlm.projector))} parameters; training {human_count(trainable)} "
          f"({'language model frozen' if vlm.freeze_language_model else 'language model training too'}). "
          f"{len(train)} training pictures on {device}.")
    batches = train.batches(args.batch_size, tokenizer, vlm.config.num_patches,
                            vlm.language_model.config.context_length, seed=args.seed + step)
    vlm.train()
    started = time.monotonic()
    chat = chat_priority.ChatYield(enabled=chat_priority.enabled_from(args),
                                   deadline=started + args.max_minutes * 60 if args.max_minutes else None)
    session_steps = 0
    last_loss = math.nan
    report: dict = {}
    while session_steps < args.steps:
        chat.wait()
        if args.max_minutes and (time.monotonic() - started) / 60 >= args.max_minutes:
            print("Session time limit reached.")
            break
        images, ids, mask, targets = next(batches)
        lr = schedule.lr_at(step + 1)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            _, loss = vlm(ids.to(device), mask.to(device), pixels_from_uint8(images).to(device), targets.to(device))
        if not torch.isfinite(loss):
            raise RuntimeError("training produced a non-finite loss; weights were not updated")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(vlm.trainable_parameters(), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("training produced a non-finite gradient; weights were not updated")
        optimizer.step()
        step += 1
        session_steps += 1
        last_loss = loss.item()
        if step % args.log_every == 0:
            print(f"step {step} loss {last_loss:.3f} lr {lr:.2e}")
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_checkpoint(out, vlm, optimizer, step, meta)
    if chat.summary():
        print(chat.summary())
    save_checkpoint(out, vlm, optimizer, step, meta)
    held_loss, score, shown, per_byte = evaluate(vlm, tokenizer, held, device, precision, samples=args.eval_samples)
    print(f"Saved step {step} to {out}. Held-out caption loss {held_loss:.3f} "
          f"({per_byte:.3f} per letter), word match {score:.0%}.")
    for expected, got in shown:
        print(f"  expected: {expected}\n  said:     {got}")
    report = {"step": step, "train_loss": last_loss, "heldout_loss": held_loss, "heldout_loss_per_byte": per_byte,
              "word_match": score, "reads": "letters" if tokenizer.vocab_size <= 259 else "word pieces",
              "examples": [{"expected": e, "said": g} for e, g in shown]}
    (out / "vision_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    lm = parser.add_mutually_exclusive_group(required=True)
    lm.add_argument("--lm-checkpoint", help="Text model folder (config.json, model.pt, tokenizer.json). Read only.")
    lm.add_argument("--tiny-lm", action="store_true", help="Use a small random language model (tests, warm-up)")
    parser.add_argument("--train-lm", action="store_true", help="Also train the language model (stage V2; not default)")
    parser.add_argument("--data", default="synthetic", help="'synthetic' or a folder of images-*.pt shards")
    parser.add_argument("--synthetic-count", type=int, default=2000)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-vision", help="Start the encoder from this picture model folder (new runs only)")
    parser.add_argument("--steps", type=int, default=1000, help="Most optimizer steps this session")
    parser.add_argument("--max-minutes", type=float, default=0, help="Stop the session after this many minutes")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--vision-width", type=int, default=384)
    parser.add_argument("--vision-heads", type=int, default=6)
    parser.add_argument("--vision-layers", type=int, default=6)
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--eval-samples", type=int, default=4)
    chat_priority.add_argument(parser)
    return parser


def safe_console() -> None:
    """Never crash on printing: a Windows console can't show every character a
    half-trained model writes, and that error used to end a finished session."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> None:
    safe_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    if args.total_steps is not None and args.total_steps <= args.warmup_steps:
        parser.error("--total-steps must be greater than --warmup-steps")
    try:
        run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
