"""Which text model the picture reader learns with, and which picture model the app uses.

Two picture runs can exist side by side in ``StratagemTraining\\checkpoints``:

* ``vision-v1``: the first picture reader, trained against
  ``vision-lm-snapshot``, a frozen copy of the old letter-by-letter text
  model (``stratagem-60m``).
* ``vision-words``: the picture reader on the word-piece text model, trained
  against ``vision-lm-words``, a frozen copy of ``stratagem-bpe``.

Picture sessions keep training the letter run until the word-piece model has
trained long enough to be worth reading pictures with (the same 20,000 steps
chat waits for). Then they copy it once, and from that session on they train
the word-piece run, starting its encoder from the letter run's weights so the
picture knowledge carries over. The letter run is kept as it is, never
deleted.

The app answers picture questions with the word-piece reader only once its
report card is at least as good as the letter reader's on the same pictures
(as many right answers, and a loss per letter no higher). Until then it keeps
using the letter reader.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from .chat_session import MIN_BASE_STEPS, base_steps

LETTER_TEXT, LETTER_SNAPSHOT, LETTER_OUT = "stratagem-60m", "vision-lm-snapshot", "vision-v1"
WORD_TEXT, WORD_SNAPSHOT, WORD_OUT = "stratagem-bpe", "vision-lm-words", "vision-words"
CARD_MODELS = {LETTER_OUT: "pictures-letters", WORD_OUT: "pictures"}
SNAPSHOT_OF = {LETTER_OUT: LETTER_SNAPSHOT, WORD_OUT: WORD_SNAPSHOT}
COPY_FILES = ("config.json", "tokenizer.json", "model.pt")


def _has(folder: Path, *names: str) -> bool:
    return all((folder / name).is_file() for name in names)


def _config(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def word_text_source(checkpoints: Path) -> Path:
    """The word-piece model to copy: its last good copy (kept by the training
    guard after a normal session) when there is one, else the live run."""
    live, good = checkpoints / WORD_TEXT, checkpoints / (WORD_TEXT + "-good")
    if _has(good, *COPY_FILES) and _config(good) == _config(live):
        return good
    return live


def make_snapshot(source: Path, snapshot: Path) -> bool:
    """Copy a text model once into a fixed folder. Returns whether it copied."""
    if _has(snapshot, "model.pt"):
        return False
    missing = [name for name in COPY_FILES if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the text model is missing {', '.join(missing)} in '{source}'; "
                                "picture training needs a trained text model")
    partial = snapshot.with_name(snapshot.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    for name in COPY_FILES:
        shutil.copy2(source / name, partial / name)
    partial.rename(snapshot)
    return True


def session_plan(checkpoints: Path, history: Path, min_steps: int = MIN_BASE_STEPS) -> dict[str, Any]:
    """What this picture session trains. Makes the frozen text copy if needed."""
    words_snapshot = checkpoints / WORD_SNAPSHOT
    steps = base_steps(history, WORD_TEXT)
    words_ready = _has(words_snapshot, "model.pt") or (
        _has(checkpoints / WORD_TEXT, *COPY_FILES) and steps >= min_steps)
    if words_ready:
        source = word_text_source(checkpoints)
        made = make_snapshot(source, words_snapshot)
        out, letters = checkpoints / WORD_OUT, checkpoints / LETTER_OUT
        start_from = letters if (not (out / "vision_state.pt").exists()
                                 and _has(letters, "vision.pt", "vision_config.json")) else None
        note = ("The picture reader moved to the word-piece text model this session"
                + (f" (a fixed copy of it at about step {steps:,})" if steps else "")
                + (", starting from what the letter reader already learned." if start_from else ".")
                if made else "Picture reader on the word-piece text model.")
        return {"reads": "word pieces", "snapshot": str(words_snapshot), "out": str(out),
                "init_vision": str(start_from) if start_from else None, "card_model": CARD_MODELS[WORD_OUT],
                "made_snapshot": made, "copied_from": str(source) if made else None, "note": note}
    snapshot = checkpoints / LETTER_SNAPSHOT
    made = make_snapshot(checkpoints / LETTER_TEXT, snapshot)
    return {"reads": "letters", "snapshot": str(snapshot), "out": str(checkpoints / LETTER_OUT),
            "init_vision": None, "card_model": CARD_MODELS[LETTER_OUT], "made_snapshot": made,
            "copied_from": str(checkpoints / LETTER_TEXT) if made else None,
            "note": (f"The word-piece text model has trained {steps:,} of the {min_steps:,} steps it needs "
                     "before the picture reader moves to it; until then pictures train on the letter model.")}


def usable(checkpoints: Path, run: str) -> bool:
    """A picture run that has saved weights and still has its frozen text copy."""
    folder = checkpoints / run
    return _has(folder, "vision.pt", "vision_config.json") and _has(checkpoints / SNAPSHOT_OF[run], *COPY_FILES)


def read_cards(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def latest_card(cards: list[dict[str, Any]], model: str, card_sha: str | None = None) -> dict[str, Any] | None:
    mine = [row for row in cards if row.get("model") == model
            and (card_sha is None or row.get("card_sha256") == card_sha)]
    return mine[-1] if mine else None


def at_least_as_good(new: dict[str, Any], old: dict[str, Any]) -> bool:
    try:
        right_ok = int(new["right"]) >= int(old["right"])
        new_loss, old_loss = new.get("loss"), old.get("loss")
        loss_ok = old_loss is None or (new_loss is not None and float(new_loss) <= float(old_loss))
    except (KeyError, TypeError, ValueError):
        return False
    return right_ok and loss_ok


def choose_for_app(checkpoints: Path, cards_path: Path | None = None) -> tuple[Path | None, str]:
    """(picture model folder for the app, why). ``None`` when there is none yet."""
    has_words, has_letters = usable(checkpoints, WORD_OUT), usable(checkpoints, LETTER_OUT)
    if not has_words:
        return ((checkpoints / LETTER_OUT, "letter picture reader (the word-piece one isn't trained yet)")
                if has_letters else (None, "no picture model has been trained yet"))
    if not has_letters:
        return checkpoints / WORD_OUT, "word-piece picture reader"
    cards = read_cards(cards_path or checkpoints.parent / "logs" / "report-card.jsonl")
    new = latest_card(cards, CARD_MODELS[WORD_OUT])
    old = latest_card(cards, CARD_MODELS[LETTER_OUT], new.get("card_sha256")) if new else None
    if new and old and at_least_as_good(new, old):
        return (checkpoints / WORD_OUT,
                f"word-piece picture reader ({new['right']} of {new['total']} right; "
                f"the letter one got {old['right']})")
    if new and old:
        return (checkpoints / LETTER_OUT,
                f"letter picture reader, until the word-piece one scores as well "
                f"({new['right']} vs {old['right']} of {old['total']} right)")
    return checkpoints / LETTER_OUT, "letter picture reader, until the word-piece one has a report card"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    session = sub.add_parser("session", help="plan this picture session (prints JSON)")
    session.add_argument("--checkpoints", required=True, type=Path)
    session.add_argument("--history", required=True, type=Path, help="logs/sessions.jsonl")
    session.add_argument("--min-steps", type=int, default=MIN_BASE_STEPS)
    app = sub.add_parser("app", help="which picture model the app should use (prints JSON)")
    app.add_argument("--checkpoints", required=True, type=Path)
    app.add_argument("--cards", type=Path, help="logs/report-card.jsonl (default: next to checkpoints)")
    args = parser.parse_args(argv)
    if args.command == "session":
        try:
            plan = session_plan(args.checkpoints, args.history, args.min_steps)
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(plan))
    else:
        folder, why = choose_for_app(args.checkpoints, args.cards)
        print(json.dumps({"vision_checkpoint": str(folder) if folder else None, "why": why}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
