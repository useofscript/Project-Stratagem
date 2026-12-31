"""One chat training session on the training PC.

Called by ``scripts/chat-session.ps1``. Each session:

1. makes sure the chat data exists (``chat_data``), building it the first
   time;
2. fine-tunes a fresh copy of the newest book-and-code model
   (``checkpoints/stratagem-60m``) on the chat data for a bounded time, with
   the held-out chat check after every few hundred steps;
   When the desktop app's "Learn from my likes and dislikes" is on and there
   are enough likes (``preferences``), the liked answers are added to the
   chat data, and pairs of liked and disliked answers get a short preference
   step afterwards (``dpo_train``);
3. keeps the result as ``checkpoints/stratagem-chat`` if it answers the
   held-out questions better than the chat model already there (or if there
   is none yet), keeping one earlier copy in ``stratagem-chat-previous``.
   When the held-out questions have changed (the chat data was rebuilt), the
   kept models are scored again on the new questions first, so a worse new
   model never replaces a better one just because the old scores can't be
   compared; if the earlier copy scores best, it comes back;
4. writes a few sample answers from the kept chat model, and a JSON result
   for the session report.

Starting from the newest base model each time means the chat model picks up
everything the book sessions have taught it since the last chat session.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import chat_data, gnb_knowledge, math_data, preferences

BASE_NAME = "stratagem-bpe"          # the model that reads word pieces (since Dec 2026)
LEGACY_BASE_NAME = "stratagem-60m"   # the older letter-by-letter model, used until the new one exists
CHAT_NAME = "stratagem-chat"
WORK_NAME = "stratagem-chat-work"
PREVIOUS_NAME = "stratagem-chat-previous"
KEPT_FILES = ("model.pt", "config.json", "tokenizer.json", "sft_report.json")
SAMPLE_QUESTIONS: tuple[tuple[str | None, str], ...] = (
    ("You are Stratagem, a helpful assistant.", "Who are you?"),
    (None, "What is the capital of France?"),
    (None, "Give me three tips for staying focused."),
    (None, "Write a short Luau function that adds two numbers."),
    # Kept out of the training data (math_data.HELD_OUT), so these show real maths skill.
    (None, "I have 3 bags with 8 apples in each. I eat 5 apples. How many are left?"),
    (None, "Solve 4x + 6 = 30."),
)
TOOL_QUESTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("What is 12 times 7?", ("calculator", "get_time")),
    ("What's the weather like in Oslo?", ("find_tools", "remember")),
)
_TRAIN_LINE = re.compile(r"^step\s+(\d+)/(\d+)\s+\|\s+assistant-token loss\s+([0-9.eE+-]+)")


def ensure_chat_data(data_dir: Path, context: int, trees: Path | None = None) -> dict[str, Any]:
    """Build the chat data unless a complete copy for this context exists."""
    complete = data_dir / "COMPLETE.json"
    # The Guts & Bolts pack sits next to the chat data; a new or changed pack rebuilds it.
    gnb_dir = data_dir.parent / "gnb"
    gnb_sha = gnb_knowledge.pack_chat_sha(gnb_dir)
    if complete.exists():
        summary = json.loads(complete.read_text(encoding="utf-8"))
        if (summary.get("context_bytes") == context and summary.get("format") == chat_data.DATA_FORMAT
                and summary.get("gnb_chat_sha256") == gnb_sha and (data_dir / "train.jsonl").exists()):
            return {**summary, "built_now": False}
    gsm8k = None
    if trees is not None:
        source = {"name": chat_data.OASST_DATASET, "license": chat_data.OASST_LICENSE, "file": str(trees)}
    else:
        trees, source = chat_data.fetch_oasst(data_dir / "download")
        gsm8k = math_data.try_fetch_gsm8k(data_dir / "download")
    summary = chat_data.prepare_chat_data(data_dir, trees, source, context=context, gsm8k_path=gsm8k,
                                          gnb_dir=gnb_dir if gnb_sha is not None else None)
    return {**summary, "built_now": True}


CHAT_CONTEXT = 2048
CHAT_TOKENS_PER_MICRO_BATCH = 8192


def _sha256(path: Path) -> str | None:
    import hashlib

    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _report(directory: Path) -> dict[str, Any] | None:
    path = directory / "sft_report.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


MIN_BASE_STEPS = 20_000  # about a day of book sessions before chat moves to the word-piece model


def base_steps(history: Path, name: str) -> int:
    """Training steps the named book-and-code run has reached, from the session history."""
    steps = 0
    try:
        lines = history.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("kind") == "text" and row.get("model") == name:
            try:
                steps = max(steps, int(row.get("end_step") or 0))
            except (TypeError, ValueError):
                continue
    return steps


def _run_steps(folder: Path, history: Path | None, name: str) -> int:
    """Steps of the run in ``folder``: from its progress.json (written at each
    save since Dec 30 2026), else from the session history."""
    progress = folder / "progress.json"
    if progress.is_file():
        try:
            return int(json.loads(progress.read_text(encoding="utf-8"))["step"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
    return base_steps(history, name) if history is not None else MIN_BASE_STEPS


def pick_base(checkpoints: Path, history: Path | None = None, min_steps: int = MIN_BASE_STEPS) -> Path:
    """The book-and-code model to fine-tune: the word-piece model once it has
    trained long enough to be worth chatting with, otherwise the older one.

    When a bigger word-piece model has just started in ``stratagem-bpe``, the
    smaller one it replaced is kept aside as ``stratagem-bpe-<size>``; chat
    keeps fine-tuning that one until the new model has trained long enough."""
    base = checkpoints / BASE_NAME
    if (base / "model.pt").is_file() and (history is None or _run_steps(base, history, BASE_NAME) >= min_steps):
        return base
    kept = []
    for folder in checkpoints.glob(BASE_NAME + "-*"):
        if any(part in folder.name for part in ("-good", "-trial", "-broken")) or not (folder / "model.pt").is_file():
            continue
        steps = _run_steps(folder, None, folder.name) if (folder / "progress.json").is_file() else 0
        if steps >= min_steps:
            kept.append((steps, folder.name, folder))
    if kept:
        return max(kept)[2]
    return checkpoints / LEGACY_BASE_NAME


def base_shape(base: Path) -> tuple[int | None, bool]:
    """(context length, reads word pieces) of a checkpoint folder."""
    try:
        config = json.loads((base / "config.json").read_text(encoding="utf-8"))
        tokenizer = json.loads((base / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False
    return config.get("context_length"), tokenizer.get("type") not in (None, "stratagem-byte-v1")


def should_keep(new: dict[str, Any], current_dir: Path, validation_sha256: str,
                tokenizer_sha256: str | None = None) -> tuple[bool, str]:
    """Whether the new fine-tune should replace the chat model already kept."""
    current = _report(current_dir)
    meta_path = current_dir / "chat_session.json"
    if current is None or not meta_path.exists():
        return True, "first chat model"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if tokenizer_sha256 is not None and meta.get("tokenizer_sha256") != tokenizer_sha256:
        return True, ("it reads text with a different word splitter, so the scores can't be compared "
                      "and the newer model replaces the old one")
    if meta.get("validation_sha256") != validation_sha256:
        return True, "the held-out questions changed, so the new model replaces the old one"
    old, fresh = current.get("best_validation_loss"), new.get("best_validation_loss")
    if old is None or (fresh is not None and fresh < old):
        return True, "it answers the held-out questions better than the last chat model"
    return False, "the earlier chat model still answers the held-out questions better, so it was kept"


def _meta(directory: Path) -> dict[str, Any]:
    try:
        return json.loads((directory / "chat_session.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def heldout_loss(checkpoint: Path, validation: Path, context: int, batch_size: int = 4,
                 device: str = "auto") -> float:
    """Assistant-token loss of a saved chat model on the held-out questions.

    Scored the same way for every model (fp32, no randomness), so models
    trained on different held-out sets can be compared on today's set.
    """
    import torch

    from .serve import load_model
    from .sft import SFTDataset
    from .sft_train import evaluate_sft

    model, tokenizer, torch_device = load_model(checkpoint, device, "float32")
    try:
        dataset = SFTDataset(validation, context_length=min(context, model.config.context_length),
                             tokenizer=tokenizer)
        loss, _ = evaluate_sft(model, dataset, batch_size, torch_device)
        return loss
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def pick_chat_model(work: Path, checkpoints: Path, new: dict[str, Any], validation_sha256: str,
                    tokenizer_sha256: str | None, rescore=None) -> tuple[str, str, dict[str, float]]:
    """Which model the app should use after this session: "new", "current" or "previous".

    Normally the new fine-tune is compared with the kept chat model on their
    held-out scores (``should_keep``). When a kept model was scored on other
    held-out questions (the chat data was rebuilt since), every candidate with
    the same word splitter is scored again on today's questions with
    ``rescore(folder)``, and the best one wins. Returns (choice, reason,
    scores on today's questions).
    """
    current, previous = checkpoints / CHAT_NAME, checkpoints / PREVIOUS_NAME
    kept = [folder for folder in (current, previous)
            if (folder / "model.pt").is_file() and _meta(folder).get("tokenizer_sha256") == tokenizer_sha256]
    stale = [folder for folder in kept if _meta(folder).get("validation_sha256") != validation_sha256]
    if rescore is None or not (current / "model.pt").is_file() or current not in kept or not stale:
        keep, reason = should_keep(new, current, validation_sha256, tokenizer_sha256)
        return ("new" if keep else "current"), reason, {}
    scores: dict[str, float] = {}
    for name, folder in (("new", work), ("current", current), ("previous", previous)):
        if name == "new" or folder in kept:
            try:
                scores[name] = float(rescore(folder))
            except Exception as exc:  # a model that can't be scored can't win
                print(f"Couldn't score the {name} chat model on the new held-out questions: {exc}")
    if "new" not in scores or "current" not in scores:
        keep, reason = should_keep(new, current, validation_sha256, tokenizer_sha256)
        return ("new" if keep else "current"), reason, scores
    best = min(scores, key=lambda name: (scores[name], {"current": 0, "new": 1, "previous": 2}[name]))
    reasons = {
        "new": "the held-out questions changed, and scored on the new ones it answers better than the "
               "chat models already kept",
        "current": "the held-out questions changed, and scored on the new ones the chat model already "
                   "kept still answers better, so it was kept",
        "previous": "the held-out questions changed, and scored on the new ones the earlier chat model "
                    "answers best, so it was brought back",
    }
    return best, reasons[best], scores


def _record_score(folder: Path, loss: float, validation_sha256: str) -> None:
    """Save a model's score on today's held-out questions, so later sessions compare like with like."""
    report = _report(folder) or {}
    report["best_validation_loss"] = loss
    (folder / "sft_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    meta = _meta(folder)
    meta.update({"validation_sha256": validation_sha256, "best_validation_loss": loss,
                 "rescored": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    (folder / "chat_session.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def bring_back_previous(checkpoints: Path) -> None:
    """Swap the earlier chat model back in; the one it replaces becomes the earlier copy."""
    current, previous = checkpoints / CHAT_NAME, checkpoints / PREVIOUS_NAME
    swap = checkpoints / f"{CHAT_NAME}.swap"
    if swap.exists():
        shutil.rmtree(swap)
    current.rename(swap)
    previous.rename(current)
    swap.rename(previous)


def _tokenizer_changed(current: Path, meta: dict[str, Any]) -> bool:
    try:
        old = json.loads((current / "chat_session.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return meta.get("tokenizer_sha256") is not None and old.get("tokenizer_sha256") != meta.get("tokenizer_sha256")


def promote(work: Path, checkpoints: Path, meta: dict[str, Any]) -> Path:
    """Copy the best weights from ``work`` into ``stratagem-chat``, keeping one earlier copy."""
    staging = checkpoints / f"{CHAT_NAME}.new"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name in KEPT_FILES:
        shutil.copy2(work / name, staging / name)
    (staging / "chat_session.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    current, previous = checkpoints / CHAT_NAME, checkpoints / PREVIOUS_NAME
    if current.exists() and _tokenizer_changed(current, meta):
        # The last chat model of the older word splitter is kept for good,
        # not in the one "previous" slot that the next session replaces.
        keep = checkpoints / f"{CHAT_NAME}-before-{time.strftime('%Y%m%d-%H%M%S')}"
        current.rename(keep)
    elif current.exists():
        if previous.exists():
            shutil.rmtree(previous)
        current.rename(previous)
    staging.rename(current)
    return current


def train_losses(log: str) -> tuple[float | None, float | None]:
    losses = [float(m.group(3)) for line in log.splitlines() if (m := _TRAIN_LINE.match(line.strip()))]
    return (losses[0], losses[-1]) if losses else (None, None)


def sample_answers(checkpoint: Path, validation: Path, *, max_tokens: int = 200,
                   held_out: int = 2) -> list[dict[str, str]]:
    """Answers to fixed questions plus a couple of held-out ones (with the real answer)."""
    import torch

    from .serve import generate_completion, load_model

    model, tokenizer, _ = load_model(checkpoint)
    questions: list[dict[str, Any]] = []
    for system, question in SAMPLE_QUESTIONS:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
        questions.append({"messages": messages, "question": question})
    with validation.open(encoding="utf-8") as stream:
        for line in stream:
            if len(questions) >= len(SAMPLE_QUESTIONS) + held_out:
                break
            record = json.loads(line)
            messages = record["messages"]
            first_answer = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
            if not messages[first_answer].get("content") or messages[first_answer].get("tool_calls"):
                continue  # tool practice; the tool questions above cover it
            questions.append({"messages": messages[:first_answer], "question": messages[first_answer - 1]["content"],
                              "expected": messages[first_answer]["content"]})
    from .chat_format import builtin_tools
    from .serve import generate_reply

    builtin = {tool["name"]: tool for tool in builtin_tools()}
    samples = []
    for question, offered in TOOL_QUESTIONS:
        torch.manual_seed(0)
        reply = generate_reply(model, tokenizer, [{"role": "user", "content": question}],
                               [builtin[name] for name in offered], max_tokens=max_tokens, temperature=0.7)
        if reply["tool_calls"]:
            answer = "(asks to use a tool) " + "; ".join(
                f"{call['name']} {json.dumps(call['arguments'], ensure_ascii=False)}" for call in reply["tool_calls"])
        else:
            answer = (reply["content"] or "").strip()
        samples.append({"question": f"{question} [tools offered: {', '.join(offered)}]", "answer": answer})
    for item in questions:
        torch.manual_seed(0)
        text, _, _ = generate_completion(model, tokenizer, item["messages"], max_tokens=max_tokens, temperature=0.7)
        sample = {"question": item["question"], "answer": text.strip()}
        if "expected" in item:
            sample["expected"] = item["expected"]
        samples.append(sample)
    return samples


def preference_step(work: Path, pairs: Path, validation: Path, *, context: int, minutes: float,
                    python: str = sys.executable, log_path: Path | None = None) -> dict[str, Any]:
    """Runs ``dpo_train`` on the fine-tuned weights in ``work``.

    When the step keeps its change, the new weights replace those in
    ``work``. A step that fails never fails the session: the fine-tuned
    weights are kept as they were and the reason goes in the result.
    """
    out = work.parent / f"{work.name}-likes"
    if out.exists():
        shutil.rmtree(out)
    command = [python, "-m", "stratagem_model.dpo_train", "--checkpoint", str(work), "--pairs", str(pairs),
               "--validation-data", str(validation), "--out", str(out), "--context", str(context),
               "--max-minutes", f"{max(minutes, 0.2):.2f}"]
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = process.stdout + process.stderr
    print(log)
    if log_path is not None:
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write("\n--- preference step (likes and dislikes) ---\n" + log)
    report_path = out / "dpo_report.json"
    if process.returncode != 0 or not report_path.is_file():
        return {"kept": False, "error": (log.strip().splitlines() or ["no output"])[-1][:200]}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("kept"):
        shutil.copy2(out / "model.pt", work / "model.pt")
    shutil.rmtree(out, ignore_errors=True)
    return report


def run_session(root: Path, *, minutes: float, steps: int, context: int | None, batch_size: int, grad_accum: int,
                learning_rate: float, warmup: int, eval_every: int, trees: Path | None = None,
                log_path: Path | None = None, python: str = sys.executable,
                min_base_steps: int = MIN_BASE_STEPS, ratings: Path | None = None) -> dict[str, Any]:
    started = time.monotonic()
    checkpoints = root / "checkpoints"
    history = root / "logs" / "sessions.jsonl"
    base = pick_base(checkpoints, history, min_base_steps)
    if base.name == LEGACY_BASE_NAME and (checkpoints / BASE_NAME / "model.pt").is_file():
        return {"status": "skipped", "steps_completed": 0,
                "note": (f"The new word-piece book model has {base_steps(history, BASE_NAME):,} of the "
                         f"{min_base_steps:,} training steps it needs before chat training moves to it, so "
                         "this session waited and the app keeps its current chat model.")}
    if not (base / "model.pt").is_file():
        raise FileNotFoundError(f"no book-and-code model to start from at {base}")
    base_context, word_pieces = base_shape(base)
    if context is None:
        context = min(base_context or chat_data.DEFAULT_CONTEXT, CHAT_CONTEXT)
    # Chat data is cut to fit a number of letters. Each word piece is about 4
    # letters, so a budget of twice the window in letters fits in the window.
    data_budget = context * 2 if word_pieces else context
    if word_pieces and batch_size * context > CHAT_TOKENS_PER_MICRO_BATCH:
        scale = max(1, batch_size * context // CHAT_TOKENS_PER_MICRO_BATCH)
        batch_size, grad_accum = max(1, batch_size // scale), grad_accum * scale
    from .train_guard import diverged, text_losses, usual_loss

    losses = text_losses(root / "logs" / "sessions.jsonl", base.name)
    if losses and diverged(losses[-1], usual_loss(losses[:-1])):
        return {"status": "skipped", "steps_completed": 0,
                "note": "The book-and-code model's last session went wrong, so chat training waits until "
                        "the next book session has gone back to a good copy."}
    data_dir = root / "chat"
    data = ensure_chat_data(data_dir, data_budget, trees)
    likes_dir = root / "chat-likes"
    likes = preferences.prepare(ratings, likes_dir)
    train_file = data_dir / "train.jsonl"
    if likes["status"] == "ready":
        # The chat data plus the liked answers; rebuilt every session, so a
        # like taken back in the app is gone from the next session.
        train_file = likes_dir / "train-with-likes.jsonl"
        with train_file.open("w", encoding="utf-8") as out:
            for name in (data_dir / "train.jsonl", likes_dir / "likes.jsonl"):
                with name.open(encoding="utf-8") as source:
                    shutil.copyfileobj(source, out)
    remaining = minutes - (time.monotonic() - started) / 60
    if remaining < 1:
        return {"status": "data-only", "steps_completed": 0, "data": data, "likes": likes,
                "note": "Built the chat data; training starts next chat session."}
    use_pairs = likes.get("pairs", 0) >= preferences.MIN_PAIRS
    # The preference step gets a share of the time when there are pairs to learn from.
    dpo_minutes = min(3.0, remaining * 0.2) if use_pairs else 0.0

    work = checkpoints / WORK_NAME
    if work.exists():
        shutil.rmtree(work)  # this session's own scratch folder from an earlier session
    command = [
        python, "-m", "stratagem_model.sft_train",
        "--checkpoint", str(base), "--data", str(train_file),
        "--validation-data", str(data_dir / "validation.jsonl"), "--out", str(work),
        "--steps", str(steps), "--batch-size", str(batch_size), "--grad-accum", str(grad_accum),
        "--context", str(context), "--learning-rate", str(learning_rate), "--warmup-steps", str(warmup),
        "--decay", "cosine", "--eval-every", str(eval_every), "--checkpoint-every", str(eval_every),
        "--early-stop-patience", "3", "--max-minutes", f"{max(remaining - 1.5 - dpo_minutes, 0.5):.2f}",
    ]
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = process.stdout + process.stderr
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(log, encoding="utf-8")
    print(log)
    if process.returncode != 0:
        raise RuntimeError(f"chat fine-tuning failed with exit code {process.returncode}")
    report = _report(work)
    if report is None or not (work / "model.pt").is_file():
        raise RuntimeError("chat fine-tuning finished without a report or weights")
    preference = None
    if use_pairs:
        preference = preference_step(work, likes_dir / "pairs.jsonl", data_dir / "validation.jsonl",
                                     context=context, minutes=dpo_minutes, python=python, log_path=log_path)
        if preference.get("kept") and preference.get("heldout_after") is not None:
            # The kept weights changed, so their held-out score is the one after the step.
            report["best_validation_loss"] = preference["heldout_after"]
            (work / "sft_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    history = report.get("history") or []
    first_loss, last_loss = train_losses(log)
    meta = {
        "base": str(base), "base_model_mtime": (base / "model.pt").stat().st_mtime,
        "tokenizer_sha256": _sha256(base / "tokenizer.json"),
        "validation_sha256": data["validation_sha256"], "train_sha256": data["train_sha256"],
        "best_validation_loss": report.get("best_validation_loss"), "best_step": report.get("best_step"),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "liked_answers": likes.get("likes", 0) if likes["status"] == "ready" else 0,
        "preference_pairs": preference.get("pairs", 0) if preference and preference.get("kept") else 0,
    }
    validation = data_dir / "validation.jsonl"
    choice, reason, scores = pick_chat_model(
        work, checkpoints, report, data["validation_sha256"], meta["tokenizer_sha256"],
        rescore=lambda folder: heldout_loss(folder, validation, context))
    keep = choice == "new"
    if keep:
        if "new" in scores:
            meta["best_validation_loss"] = scores["new"]
            report["best_validation_loss"] = scores["new"]
            (work / "sft_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        promote(work, checkpoints, meta)
        previous = checkpoints / PREVIOUS_NAME
        if "current" in scores and (previous / "model.pt").is_file():
            _record_score(previous, scores["current"], data["validation_sha256"])
    else:
        if choice == "previous":
            bring_back_previous(checkpoints)
        for name, folder in (("current", checkpoints / CHAT_NAME), ("previous", checkpoints / PREVIOUS_NAME)):
            # After a swap the folder names changed places, so look the scores up by what is there now.
            source = {"current": "previous", "previous": "current"}[name] if choice == "previous" else name
            if source in scores and (folder / "model.pt").is_file():
                _record_score(folder, scores[source], data["validation_sha256"])
    kept_report = _report(checkpoints / CHAT_NAME) or report
    samples, sample_error = [], None
    try:
        samples = sample_answers(checkpoints / CHAT_NAME, data_dir / "validation.jsonl")
    except Exception as exc:  # samples must never fail a session
        sample_error = f"{type(exc).__name__}: {exc}"[:200]
    return {
        "status": "success",
        "steps_completed": int(report.get("last_step") or 0),
        "best_step": report.get("best_step"),
        "heldout_start": history[0]["validation_loss"] if history else None,
        "heldout_best": report.get("best_validation_loss"),
        "heldout_kept": kept_report.get("best_validation_loss"),
        "stopped_early": report.get("stopped_early"),
        "train_loss_start": first_loss,
        "train_loss_end": last_loss,
        "kept_new_model": keep,
        "kept_model": choice,
        "kept_reason": reason,
        "rescored": scores or None,
        "samples": samples,
        "sample_error": sample_error,
        "likes": likes,
        "likes_note": preferences.describe(likes),
        "preference_step": preference,
        "data": data,
        "minutes": round((time.monotonic() - started) / 60, 1),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-root", required=True)
    parser.add_argument("--result", required=True, help="where to write the session result JSON")
    parser.add_argument("--log", help="where to save the fine-tuning log")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--context", type=int,
                        help="tokens per training window (default: the base model's window, at most 2048)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--min-base-steps", type=int, default=MIN_BASE_STEPS,
                        help="steps the word-piece book model needs before chat training moves to it")
    parser.add_argument("--trees", help="local OASST trees file (tests); otherwise downloaded once")
    parser.add_argument("--ratings", default="auto",
                        help="the desktop app's ratings.json (likes and dislikes); 'auto' finds it on this PC, "
                             "'none' leaves likes out")
    args = parser.parse_args(argv)
    result = run_session(
        Path(args.training_root), minutes=args.minutes, steps=args.steps, context=args.context,
        batch_size=args.batch_size, grad_accum=args.grad_accum, learning_rate=args.learning_rate,
        warmup=args.warmup_steps, eval_every=args.eval_every,
        trees=Path(args.trees) if args.trees else None, log_path=Path(args.log) if args.log else None,
        min_base_steps=args.min_base_steps,
        ratings=(preferences.default_ratings_path() if args.ratings == "auto"
                 else None if args.ratings == "none" else Path(args.ratings)),
    )
    Path(args.result).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
