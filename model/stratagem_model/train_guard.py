"""Notice when long text training has gone wrong, and go back to a good copy.

On Dec 25 2026 the book-and-code model's training loss climbed from about
0.86 to 3.2 in two sessions (gradient norms went from about 0.5 to the
thousands) and it then wrote gibberish. The sessions after that kept
training the broken weights. This module stops that from going unnoticed:

``after``: once a text session has saved, compare its final loss with a
stable baseline from the best 20 historical sessions. If it looks normal,
keep a copy of the checkpoint in ``<checkpoint>-good``. The baseline does
not drift upward when a long stretch of broken sessions accumulates.

``before``: at the start of a text session, if the latest session's loss is
far above the usual (training has diverged), move the broken run aside to
``<checkpoint>-broken-<time>`` (nothing is deleted) and start again from the
last good copy, or, if there is none yet, from ``vision-lm-snapshot`` (the
copy of the text model the picture sessions keep). The new run starts from
those weights with a fresh optimizer.

``before`` also checks that the checkpoint's files can still be read. A
power cut or a restart in the middle of a save can leave a checkpoint that
exists but is cut short. Without this, every later session would stop at
"Could not inspect the existing checkpoint" until someone fixed it by hand.
Now the damaged run is moved aside to ``<checkpoint>-damaged-<time>``
(nothing is deleted) and the last good copy is put back in its place, with
its optimizer state, so training carries on from there.

Uses the session history the reports already keep (``logs/sessions.jsonl``).
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
import zipfile
from pathlib import Path
from typing import Any

MIN_HISTORY = 5
BASELINE_BEST = 20
MAX_BROKEN_COPIES = 3
MAX_DAMAGED_COPIES = 3
ZIP_MAGIC = b"PK\x03\x04"
RATIO = 1.5
MARGIN = 0.5
GOOD_FILES = ("model.pt", "config.json", "tokenizer.json", "training_state.pt")


LEGACY_MODEL = "stratagem-60m"


def text_losses(history_path: Path, model: str | None = None) -> list[float]:
    """Final losses of successful text sessions, oldest first.

    With ``model``, only that run's sessions count: a run with another word
    splitter measures its error score per word piece instead of per letter, so
    the two runs' numbers can't be compared. Sessions saved before runs were
    named belong to ``stratagem-60m``.
    """
    if not history_path.exists():
        return []
    losses = []
    for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("kind") == "text" and row.get("status") == "success":
            if model is not None and row.get("model", LEGACY_MODEL) != model:
                continue
            try:
                losses.append(float(row["end_loss"]))
            except (KeyError, TypeError, ValueError):
                continue
    return losses


def usual_loss(losses: list[float]) -> float | None:
    """Stable baseline from the best observed sessions.

    A rolling window can become entirely contaminated after a long divergence:
    once enough bad sessions arrive, the broken loss becomes the new "usual"
    loss and the guard starts saving broken checkpoints as good. Keeping the
    lower quartile of the best 20 historical sessions prevents that drift.
    """
    if len(losses) < MIN_HISTORY:
        return None
    best = sorted(losses)[:BASELINE_BEST]
    return statistics.quantiles(best, n=4)[0] if len(best) >= 4 else min(best)


def diverged(latest: float, usual: float | None) -> bool:
    if usual is None:
        return False
    return latest != latest or (latest > usual * RATIO and latest - usual > MARGIN)


def _copy_dir(source: Path, target: Path, names: tuple[str, ...]) -> None:
    staging = target.with_name(target.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name in names:
        if (source / name).is_file():
            shutil.copy2(source / name, staging / name)
            # Push the copy to the disk before it replaces the old one, so a
            # power cut can't leave a "good" copy that won't load.
            with (staging / name).open("rb+") as stream:
                os.fsync(stream.fileno())
    if target.exists():
        shutil.rmtree(target)  # only ever the guard's own "-good" copy
    staging.rename(target)


def _file_damaged(path: Path) -> bool:
    """True only when a checkpoint file is clearly cut short or blank.

    PyTorch saves ``.pt`` files as zip archives, so a ``.pt`` file that
    starts like a zip must open as one and pass its checksums. A file that is
    empty or starts with zero bytes (what a lost write after a power cut
    looks like) is damaged too. Anything else is left alone: this check
    should never move a healthy run aside.
    """
    try:
        if path.stat().st_size == 0:
            return True
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
            return False
        with path.open("rb") as stream:
            head = stream.read(4)
        if head == b"\x00\x00\x00\x00":
            return True
        if head != ZIP_MAGIC:
            return False
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is not None
    except (OSError, ValueError, zipfile.BadZipFile):
        return True


def damaged_files(directory: Path) -> list[str]:
    """Names of the checkpoint files in ``directory`` that can't be read."""
    return [name for name in GOOD_FILES if (directory / name).is_file() and _file_damaged(directory / name)]


def _repair(checkpoint: Path, damaged: list[str], snapshot: Path | None) -> dict[str, Any]:
    """Move a damaged run aside and put the last good copy in its place."""
    kept = list(checkpoint.parent.glob(checkpoint.name + "-damaged-*"))
    if len(kept) >= MAX_DAMAGED_COPIES:
        return {"action": "continue",
                "warning": (f"the checkpoint can't be read ({', '.join(damaged)}), but {len(kept)} damaged "
                            "runs are already kept; leaving it for someone to look at (the disk may be failing)")}
    wanted = _config(checkpoint)  # None when config.json itself is damaged
    good = checkpoint.with_name(checkpoint.name + "-good")
    good_ok = ((good / "model.pt").is_file() and (good / "training_state.pt").is_file()
               and not damaged_files(good) and (wanted is None or _config(good) == wanted))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    moved = checkpoint.with_name(f"{checkpoint.name}-damaged-{stamp}")
    checkpoint.rename(moved)
    files = ", ".join(damaged)
    if good_ok:
        _copy_dir(good, checkpoint, GOOD_FILES)
        copied_at = time.strftime("%b %d %H:%M", time.localtime((good / "model.pt").stat().st_mtime))
        return {
            "action": "repaired",
            "moved_damaged_run_to": str(moved),
            "damaged_files": damaged,
            "note": (f"The checkpoint was cut short ({files} couldn't be read), most likely by a restart or "
                     f"power cut during a save. It was kept in {moved.name}, and training carried on from the "
                     f"good copy saved {copied_at}."),
        }
    usable_snapshot = (snapshot is not None and (snapshot / "model.pt").is_file() and not damaged_files(snapshot)
                       and (wanted is None or _config(snapshot) == wanted))
    if usable_snapshot:
        return {
            "action": "restore",
            "init_from": str(snapshot),
            "moved_damaged_run_to": str(moved),
            "damaged_files": damaged,
            "note": (f"The checkpoint was cut short ({files} couldn't be read) and there was no good copy. "
                     f"It was kept in {moved.name}, and training started again from the picture sessions' "
                     "copy of the text model, so the step count started again from 0."),
        }
    return {
        "action": "continue",
        "moved_damaged_run_to": str(moved),
        "damaged_files": damaged,
        "warning": (f"the checkpoint was cut short ({files} couldn't be read) and there was no good copy to go "
                    f"back to; it was kept in {moved.name} and a new run starts"),
    }


def _config(directory: Path) -> Any:
    try:
        return json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def before(checkpoint: Path, history: Path, snapshot: Path | None = None,
           label: str | None = None) -> dict[str, Any]:
    """Decide how this session starts. Moves a broken run aside if needed.

    ``label`` is the run's name in the history (default: the folder's name);
    a bigger model trained in the same folder has its own name, so it is
    never compared with the smaller model's error scores."""
    damaged = damaged_files(checkpoint) if checkpoint.is_dir() else []
    if damaged:
        return _repair(checkpoint, damaged, snapshot)
    losses = text_losses(history, label or checkpoint.name)
    usual = usual_loss(losses[:-1]) if losses else None
    latest = losses[-1] if losses else None
    if latest is None or not diverged(latest, usual) or not (checkpoint / "model.pt").exists():
        return {"action": "continue", "latest_loss": latest, "usual_loss": usual}
    good = checkpoint.with_name(checkpoint.name + "-good")
    source = good if (good / "model.pt").is_file() else snapshot if snapshot and (snapshot / "model.pt").is_file() else None
    if source is not None and _config(source) != _config(checkpoint):
        source = None  # a copy of a different model size can't be used
    if source is None:
        return {"action": "continue", "latest_loss": latest, "usual_loss": usual,
                "warning": "training looks broken, but there is no good copy to go back to"}
    kept = list(checkpoint.parent.glob(checkpoint.name + "-broken-*"))
    if len(kept) >= MAX_BROKEN_COPIES:
        return {"action": "continue", "latest_loss": latest, "usual_loss": usual,
                "warning": (f"training looks broken again, but {len(kept)} broken runs are already kept; "
                            "not going back again until someone looks at it")}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    broken = checkpoint.with_name(f"{checkpoint.name}-broken-{stamp}")
    checkpoint.rename(broken)
    copied_at = time.strftime("%b %d %H:%M", time.localtime((source / "model.pt").stat().st_mtime))
    return {
        "action": "restore",
        "init_from": str(source),
        "moved_broken_run_to": str(broken),
        "latest_loss": latest,
        "usual_loss": usual,
        "note": (f"Training had gone wrong (error score {latest:.2f}, usually about {usual:.2f}). "
                 f"The broken run was kept in {broken.name}, and training started again from the "
                 f"good copy saved {copied_at}, so the step count started again from 0."),
    }


def after(checkpoint: Path, history: Path, loss: float, label: str | None = None) -> dict[str, Any]:
    """After a saved session: keep a good copy if the loss looks normal."""
    usual = usual_loss(text_losses(history, label or checkpoint.name))
    if diverged(loss, usual):
        return {"healthy": False, "loss": loss, "usual_loss": usual}
    _copy_dir(checkpoint, checkpoint.with_name(checkpoint.name + "-good"), GOOD_FILES)
    return {"healthy": True, "loss": loss, "usual_loss": usual}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("before", "after"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--snapshot", help="fallback weights when there is no good copy yet")
    parser.add_argument("--loss", type=float, help="final loss of the session (after)")
    parser.add_argument("--label", help="the run's name in the session history (default: the folder's name)")
    args = parser.parse_args(argv)
    if args.step == "before":
        result = before(Path(args.checkpoint), Path(args.history), Path(args.snapshot) if args.snapshot else None,
                        label=args.label)
    else:
        if args.loss is None:
            parser.error("after needs --loss")
        result = after(Path(args.checkpoint), Path(args.history), args.loss, label=args.label)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
