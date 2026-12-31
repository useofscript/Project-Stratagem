"""Real numbers from the training PC: answer speed and report card history.

Run by ``.github/workflows/stratagem-pc-measure.yml`` on the owner's PC. The
runner runs one job at a time, so this never runs beside a training session
and never interrupts one: it takes the next free turn between sessions.
It changes nothing. It loads checkpoints to time them and reads the logs.

What it measures:

1. **Speed** of each saved text model (the chat model the app uses, the
   book-and-code model, and the 155M trial if it exists): time to the first
   word and words per second, using ``speed_test`` (the same code the chat
   server uses).
2. **Speed with training running** for the model the app uses. A real
   training session can't run beside this job, so a stand-in runs on the card
   instead: a copy of the model doing forward and backward passes on random
   words, the way training does, with nothing saved. It is timed twice:
   once where the stand-in never steps aside (how it was before "chat goes
   first"), and once where it steps aside the way real training does
   (``chat_priority.ChatYield``), with the answers marking chat as busy the
   way the chat server does.
3. **Report card history**: every card in ``logs/report-card.jsonl`` (text
   cards per subject and picture cards), so scores can be compared over time.
"""
from __future__ import annotations

import argparse
import copy
import json
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from . import serve, speed_test
from .chat_priority import AnsweringLock, ChatSignal, ChatYield
from .report_card import SUBJECTS, read_history

MODELS = (
    ("stratagem-chat", "chat model"),
    ("stratagem-bpe", "book-and-code model"),
    ("stratagem-bpe-trial", "155M trial model"),
)
APP_PICKS = ("stratagem-chat", "stratagem-bpe", "stratagem-60m")  # same order as the app (src/main.rs)
HISTORY_ROWS = 12


def training_root(given: str | None = None) -> Path:
    if given:
        return Path(given)
    return Path.home() / "StratagemTraining"


def saved_models(root: Path) -> list[tuple[str, str, Path]]:
    """(folder name, plain name, path) for each text model that has been saved."""
    checkpoints = root / "checkpoints"
    return [(name, label, checkpoints / name) for name, label in MODELS if (checkpoints / name / "model.pt").is_file()]


def app_model(root: Path) -> str | None:
    """The folder the app answers with when nobody picked one in Settings."""
    for name in APP_PICKS:
        if (root / "checkpoints" / name / "model.pt").is_file():
            return name
    return None


class TrainingStandIn:
    """Keeps the card busy the way a training session does, on a throwaway copy.

    With ``steps_aside=True`` it calls ``ChatYield.wait()`` before every step,
    as real training does, watching ``signal``.
    """

    def __init__(self, model: torch.nn.Module, *, steps_aside: bool, signal: Path, batch: int = 4,
                 length: int | None = None) -> None:
        self.model = copy.deepcopy(model).train()
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)
        config = model.config
        self.length = min(length or 1024, config.context_length)
        self.batch = batch
        self.vocab = config.vocab_size
        self.device = next(model.parameters()).device
        self.chat_yield = ChatYield(signal, enabled=steps_aside, poll=0.05, log=lambda _: None)
        self.steps = 0
        self.busy_seconds = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="training-stand-in", daemon=True)
        self.error: BaseException | None = None

    def _step(self) -> None:
        tokens = torch.randint(3, self.vocab, (self.batch, self.length + 1), device=self.device)
        _, loss = self.model(tokens[:, :-1], tokens[:, 1:])
        loss.backward()
        for parameter in self.model.parameters():
            parameter.grad = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self.chat_yield.wait()
                if self._stop.is_set():
                    break
                started = time.perf_counter()
                self._step()
                self.busy_seconds += time.perf_counter() - started
                self.steps += 1
        except BaseException as exc:  # reported, never hidden
            self.error = exc

    def __enter__(self) -> TrainingStandIn:
        self._step()  # warm up before anything is timed
        self._thread.start()
        deadline = time.monotonic() + 30
        while self.steps < 2 and self.error is None and time.monotonic() < deadline:
            time.sleep(0.05)
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=120)
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def report(self) -> dict[str, Any]:
        return {"steps": self.steps, "seconds_per_step": self.busy_seconds / self.steps if self.steps else None,
                "times_stepped_aside": self.chat_yield.pauses, "seconds_stepped_aside": round(self.chat_yield.waited, 2),
                "error": f"{type(self.error).__name__}: {self.error}" if self.error else None}


def time_with_training(model: torch.nn.Module, tokenizer: Any, *, steps_aside: bool,
                       answer_tokens: int = 128) -> dict[str, Any]:
    """Time a short and a long chat, and the chat server, while the stand-in trains."""
    context = model.config.context_length
    room = serve.answer_room(context, 512)
    with tempfile.TemporaryDirectory() as folder:
        signal_path = Path(folder) / "chat-active"
        chat_signal = ChatSignal(signal_path, enabled=steps_aside)
        with TrainingStandIn(model, steps_aside=steps_aside, signal=signal_path) as stand_in:
            chats = {}
            for name, prompt in (("short chat", min(100, context // 4)), ("long chat, cut to fit", context - room)):
                with chat_signal.answering():
                    chats[name] = speed_test.time_answer(model, prompt, answer_tokens)
            server = speed_test.time_through_server(model, min(answer_tokens, 64), tokenizer=tokenizer,
                                                    model_lock=AnsweringLock(chat_signal))
        return {"training_steps_aside": steps_aside, "chats": chats, "through_server": server,
                "stand_in": stand_in.report()}


def card_memory() -> dict[str, Any] | None:
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return {"name": torch.cuda.get_device_name(0), "free_gb": round(free / 2**30, 1), "total_gb": round(total / 2**30, 1)}


def measure_speed(root: Path, *, answer_tokens: int = 128, device: str = "auto", with_training: bool = True,
                  log=print) -> dict[str, Any]:
    results: dict[str, Any] = {"card_before": card_memory(), "app_model": app_model(root), "models": {}}
    for name, label, path in saved_models(root):
        log(f"Timing the {label} ({name})...")
        try:
            model, tokenizer, _ = serve.load_model(path, device, "auto")
            entry: dict[str, Any] = {"label": label, "idle": speed_test.run(model, answer_tokens=answer_tokens,
                                                                            tokenizer=tokenizer)}
            if with_training and name == results["app_model"]:
                for steps_aside in (False, True):
                    log(f"  ...with a training stand-in on the card ({'steps aside' if steps_aside else 'never steps aside'})")
                    key = "training_steps_aside" if steps_aside else "training_never_steps_aside"
                    entry[key] = time_with_training(model, tokenizer, steps_aside=steps_aside,
                                                    answer_tokens=answer_tokens)
        except Exception as exc:  # one broken folder shouldn't hide the others
            entry = {"label": label, "error": f"{type(exc).__name__}: {exc}"}
            model = None
        results["models"][name] = entry
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results


def _subject_title(key: str) -> str:
    return SUBJECTS.get(key, key)


def card_history(path: Path, rows: int = HISTORY_ROWS) -> dict[str, Any]:
    """Every report card, grouped by model, oldest first."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in read_history(path):
        if isinstance(row.get("right"), int) and isinstance(row.get("total"), int) and row.get("model"):
            by_model.setdefault(str(row["model"]), []).append(row)
    models = {}
    for model, cards in by_model.items():
        latest_sha = cards[-1].get("card_sha256")
        same = [card for card in cards if card.get("card_sha256") == latest_sha]
        models[model] = {"cards": len(cards), "same_questions": len(same), "first": same[0], "best": max(same, key=lambda c: (c["right"], -(c.get("loss") or 0))),
                         "latest": same[-1], "recent": same[-rows:]}
    return {"file": str(path), "models": models}


def _percent(right: int, total: int) -> str:
    return f"{right / total:.0%}" if total else "-"


def _loss(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "-"


def _when(row: dict[str, Any]) -> str:
    return str(row.get("finished", ""))[:16].replace("T", " ")


def summary_markdown(report: dict[str, Any]) -> str:
    lines = ["## Stratagem on the training PC", "",
             f"Measured {report['measured'][:16].replace('T', ' ')} UTC on the PC itself, not a cloud test machine."]
    speed = report.get("speed")
    if speed:
        card = speed.get("card_before")
        if card:
            lines.append(f"Graphics card: {card['name']}, {card['free_gb']} of {card['total_gb']} GB free when the "
                         "test started.")
        lines.append(f"The app answers with: {speed.get('app_model') or 'no saved model found'}.")
        lines.append("")
        rows = ["| Model | Chat | First word | Words per second |", "|---|---|---|---|"]
        notes = []
        for entry in speed["models"].values():
            if "error" in entry:
                notes.append(f"Couldn't time the {entry['label']}: {entry['error']}")
                continue
            idle = entry["idle"]
            size = f"{entry['label']} ({idle['parameters'] / 1e6:.0f}M, {idle['precision']})"
            for chat_name, chat in idle["chats"].items():
                rows.append(f"| {size} | {chat_name}, card free | {chat['first_word_seconds']:.2f} s | "
                            f"{chat['tokens_per_second']:.1f} |")
            server = idle.get("through_server")
            if server:
                rows.append(f"| {size} | through the chat server, card free | "
                            f"{server['first_word_seconds'] * 1000:.0f} ms | - |")
            for key, title in (("training_never_steps_aside", "training never steps aside"),
                               ("training_steps_aside", "training steps aside (chat goes first)")):
                busy = entry.get(key)
                if not busy:
                    continue
                for chat_name, chat in busy["chats"].items():
                    rows.append(f"| {size} | {chat_name}, {title} | {chat['first_word_seconds']:.2f} s | "
                                f"{chat['tokens_per_second']:.1f} |")
                rows.append(f"| {size} | through the chat server, {title} | "
                            f"{busy['through_server']['first_word_seconds'] * 1000:.0f} ms | - |")
                stand_in = busy["stand_in"]
                if stand_in.get("error"):
                    notes.append(f"The training stand-in stopped early ({title}): {stand_in['error']}")
        lines += rows + [""] + notes + ([""] if notes else [])
    history = report.get("history")
    if history is not None:
        if not history["models"]:
            lines += ["No report cards found yet.", ""]
        for model, info in history["models"].items():
            latest, first, best = info["latest"], info["first"], info["best"]
            lines += [f"### Report card history: {model}", "",
                      f"{info['cards']} cards in all, {info['same_questions']} on today's questions. First: "
                      f"{first['right']} of {first['total']} ({_when(first)}). Best: {best['right']} of {best['total']}. "
                      f"Latest: {latest['right']} of {latest['total']} ({_when(latest)}).", ""]
            subjects = list((latest.get("subjects") or {}).keys())
            lines.append("| Finished | Step | Right | Error score | " + " | ".join(_subject_title(s) for s in subjects) + " |")
            lines.append("|---" * (4 + len(subjects)) + "|")
            for row in info["recent"]:
                cells = []
                for subject in subjects:
                    value = (row.get("subjects") or {}).get(subject) or {}
                    cells.append(f"{value.get('right', '-')}/{value.get('total', '-')}")
                lines.append(f"| {_when(row)} | {row.get('step') if row.get('step') is not None else '-'} | "
                             f"{row['right']}/{row['total']} ({_percent(row['right'], row['total'])}) | "
                             f"{_loss(row.get('loss'))} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", help="training folder (default: ~/StratagemTraining)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--answer-tokens", type=int, default=128)
    parser.add_argument("--no-speed", action="store_true", help="only read the report card history")
    parser.add_argument("--no-training-load", action="store_true", help="skip the timing with a training stand-in")
    parser.add_argument("--output", type=Path, help="write everything here as JSON")
    parser.add_argument("--summary", type=Path, help="add the Markdown page to this file (GitHub's job summary)")
    args = parser.parse_args(argv)
    root = training_root(args.root)
    report: dict[str, Any] = {"measured": datetime.now(timezone.utc).isoformat(timespec="seconds"), "root": str(root)}
    if not args.no_speed:
        report["speed"] = measure_speed(root, answer_tokens=args.answer_tokens, device=args.device,
                                        with_training=not args.no_training_load)
    report["history"] = card_history(root / "logs" / "report-card.jsonl")
    markdown = summary_markdown(report)
    print(markdown)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
