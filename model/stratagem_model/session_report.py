"""Write a plain-words report for each training session, for the Actions page.

Every text and picture session on the training PC calls this at the end. It:

- adds the session to a history file on the PC (one JSON line per session);
- writes a short Markdown report: what kind of session it was, the step and
  error score at the start and end, how long it ran, how much it read, and a
  sample of what the model writes now;
- adds a table of the last sessions from the history file.

The training scripts append the Markdown to GitHub's job summary, so it shows
on the run's page in the Actions tab. Uses only the standard library, except
for the optional text sample, which loads the model with PyTorch.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Callable

HISTORY_ROWS = 20
SAMPLE_PROMPTS = ("Once upon a time", "local function ")
KIND_NAMES = {"text": "Text", "pictures": "Pictures", "picture-download": "Picture download", "chat": "Chat",
              "chat-data": "Chat data", "chat-skipped": "Chat (waited)"}
STATUS_NAMES = {"success": "worked", "trained": "worked", "downloading": "downloaded pictures", "failed": "failed"}


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _score(value) -> str:
    number = _number(value)
    return "-" if number is None else f"{number:.3f}"


def _count(value) -> str:
    number = _number(value)
    if number is None:
        return "-"
    for limit, suffix in ((1e9, " billion"), (1e6, " million"), (1e3, " thousand")):
        if number >= limit:
            return f"{number / limit:.1f}{suffix}"
    return f"{int(number)}"


def _minutes(entry: dict) -> str:
    number = _number(entry.get("minutes"))
    return "-" if number is None else f"{number:.0f} min"


def _when(text: str | None) -> str:
    if not text:
        return "-"
    try:
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return str(text)
    return moment.strftime("%b %d %H:%M UTC")


def _change(start, end) -> str:
    before, after = _number(start), _number(end)
    if before is None or after is None:
        return ""
    if after < before:
        return " (better)"
    if after > before:
        return " (worse)"
    return " (same)"


def _clean(text: str, limit: int = 400) -> str:
    """One block of model output, safe to show inside a Markdown code fence."""
    text = (text or "").replace("```", "'''").replace("\r", "")
    text = "".join(ch if ch == "\n" or ch == "\t" or ord(ch) >= 32 else " " for ch in text)
    return text[:limit].rstrip()


def read_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def record(path: Path, entry: dict) -> None:
    """Append one session (without its long samples) to the history file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    short = {key: value for key, value in entry.items()
             if key not in ("samples", "examples", "chat_samples", "report_card")}
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(short, ensure_ascii=False) + "\n")


def render(entry: dict, history: list[dict], rows: int = HISTORY_ROWS) -> str:
    kind = KIND_NAMES.get(entry.get("kind"), str(entry.get("kind") or "Training"))
    status = STATUS_NAMES.get(entry.get("status"), str(entry.get("status") or "unknown"))
    lines = [f"## Stratagem {kind.lower()} session: {status}", ""]
    if entry.get("status") == "failed":
        lines += [f"This session stopped with an error: {entry.get('error') or 'no message'}", "",
                  "The full log is in the run's artifacts.", ""]
    elif entry.get("kind") == "picture-download":
        lines += [f"This session downloaded pictures instead of training. {entry.get('note') or ''}".rstrip(), ""]
    elif entry.get("kind") == "chat-skipped":
        lines += [f"This chat session didn't train. {entry.get('note') or ''}".rstrip(), ""]
    elif entry.get("kind") == "chat-data":
        lines += [f"This session built the chat training data instead of training. {entry.get('note') or ''}".rstrip(), ""]
    else:
        unit = entry.get("seen_unit") or "bytes of text"
        lines += [
            "| | Start | End |", "|---|---|---|",
            f"| Step | {_count(entry.get('start_step'))} | {_count(entry.get('end_step'))} |",
            f"| Error score (lower is better) | {_score(entry.get('start_loss'))} | "
            f"{_score(entry.get('end_loss'))}{_change(entry.get('start_loss'), entry.get('end_loss'))} |",
            "",
            f"- **Ran for:** {_minutes(entry)}",
            f"- **Read:** {_count(entry.get('seen'))} {unit}",
        ]
        if entry.get("heldout_loss") is not None:
            what = entry.get("heldout_what") or "pictures it never trained on"
            lines.append(f"- **Error score on {what}:** {_score(entry.get('heldout_loss'))}")
        if entry.get("word_match") is not None:
            match = _number(entry.get("word_match"))
            lines.append(f"- **Words it got right in its captions:** {'-' if match is None else f'{match:.0%}'}")
        if entry.get("note"):
            lines.append(f"- **Note:** {entry['note']}")
        lines.append("")
        samples = entry.get("samples") or []
        if samples:
            lines += ["### What it writes now", ""]
            for sample in samples:
                lines += [f"Started with \"{_clean(sample.get('prompt', ''), 60)}\":", "", "```",
                          _clean(sample.get("text", "")), "```", ""]
        elif entry.get("kind") == "text":
            lines += [f"(No writing sample this time: {entry.get('sample_error') or 'not available'}.)", ""]
        answers = entry.get("chat_samples") or []
        if answers:
            lines += ["### Its answers now", ""]
            for answer in answers:
                lines += [f"**Question:** {_clean(str(answer.get('question', '')), 200).replace(chr(10), ' ')}", "",
                          "```", _clean(str(answer.get("answer", ""))) or "(nothing)", "```", ""]
                if answer.get("expected"):
                    lines += ["A held-out question. The answer a person wrote:", "", "```",
                              _clean(str(answer["expected"]), 300), "```", ""]
        elif entry.get("kind") == "chat" and entry.get("status") == "success":
            lines += [f"(No sample answers this time: {entry.get('sample_error') or 'not available'}.)", ""]
        examples = entry.get("examples") or []
        if examples:
            lines += ["### Its captions now", "", "| Real caption | Stratagem wrote |", "|---|---|"]
            for example in examples[:4]:
                real = _clean(str(example.get("expected", "")), 120).replace("|", "/").replace("\n", " ")
                said = _clean(str(example.get("said", "")), 120).replace("|", "/").replace("\n", " ")
                lines.append(f"| {real} | {said or '(nothing)'} |")
            lines.append("")
    if entry.get("report_card"):
        lines += [entry["report_card"], ""]
    elif entry.get("report_card_error"):
        lines += [f"(No report card this time: {entry['report_card_error']}.)", ""]
    recent = history[-rows:]
    if recent:
        lines += [f"### Last {len(recent)} sessions", "",
                  "| Finished | Kind | Result | Steps | Error score | Time |", "|---|---|---|---|---|---|"]
        for row in reversed(recent):
            steps = (f"{_count(row.get('start_step'))} to {_count(row.get('end_step'))}"
                     if row.get("end_step") is not None else "-")
            score = (f"{_score(row.get('start_loss'))} to {_score(row.get('end_loss'))}"
                     if row.get("end_loss") is not None else "-")
            lines.append(f"| {_when(row.get('finished'))} | {KIND_NAMES.get(row.get('kind'), row.get('kind') or '-')} | "
                         f"{STATUS_NAMES.get(row.get('status'), row.get('status') or '-')} | {steps} | {score} | "
                         f"{_minutes(row)} |")
        lines.append("")
    return "\n".join(lines)


def text_samples(checkpoint: Path, prompts=SAMPLE_PROMPTS, tokens: int = 200,
                 temperature: float = 0.8) -> list[dict]:
    """A short piece of writing for each prompt, from the saved text model."""
    import torch  # only needed for samples

    from .config import ModelConfig
    from .model import StratagemLM
    from .tokenizer_loader import load_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig.load(checkpoint / "config.json")
    tokenizer = load_tokenizer(checkpoint / "tokenizer.json")
    state = torch.load(checkpoint / "model.pt", map_location=device, weights_only=True)
    model = StratagemLM(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    torch.manual_seed(0)
    samples = []
    with torch.no_grad():
        for prompt in prompts:
            ids = (tokenizer.encode(prompt, add_bos=True) or [tokenizer.bos_id])[-config.context_length:]
            output = model.generate(torch.tensor([ids], dtype=torch.long, device=device), tokens, temperature)
            samples.append({"prompt": prompt, "text": tokenizer.decode(output[0].tolist())})
    return samples


def book_card_name(run: str | None) -> str:
    """The report card's name for a text run: "book" for the 71M word-piece
    model (as before), "book-155m" or "book-155m-trial" for another size, so
    scores of different sizes are never drawn as one line."""
    prefix = "stratagem-bpe-"
    if run and run.startswith(prefix):
        return "book-" + run[len(prefix):]
    return "book"


def card_checkpoint(entry: dict, history_path: Path, sample_from: Path | None) -> tuple[Path, str] | None:
    """Which model this session's report card scores: the one the session trained."""
    if entry.get("status") != "success":
        return None
    if entry.get("kind") == "text" and sample_from is not None:
        return (sample_from, book_card_name(entry.get("model"))) if (sample_from / "model.pt").exists() else None
    if entry.get("kind") == "chat":
        chat = history_path.parent.parent / "checkpoints" / "stratagem-chat"
        return (chat, "chat") if (chat / "model.pt").exists() else None
    return None


def report_card(root: Path, checkpoint: Path, model: str, step=None) -> str:
    from .report_card import session_card

    workspace = os.environ.get("GITHUB_WORKSPACE")
    return session_card(root, checkpoint, model, step=step, workspace=Path(workspace) if workspace else None)


def build(entry: dict, history_path: Path, *, sample_from: Path | None = None,
          sampler: Callable[[Path], list[dict]] = text_samples,
          grader: Callable[..., str] | None = report_card) -> str:
    """Add the samples and the report card, record the session and return its Markdown report."""
    if sample_from is not None and entry.get("status") == "success":
        try:
            entry["samples"] = sampler(sample_from)
        except Exception as exc:  # a missing sample must never fail a session
            entry["sample_error"] = f"{type(exc).__name__}: {exc}"[:200]
    target = card_checkpoint(entry, history_path, sample_from) if grader is not None else None
    if target is not None and os.environ.get("STRATAGEM_REPORT_CARD") != "false":
        try:
            step = entry.get("end_step") if entry.get("kind") == "text" else None
            entry["report_card"] = grader(history_path.parent.parent, *target, step)
        except Exception as exc:  # nor may a missing report card
            entry["report_card_error"] = f"{type(exc).__name__}: {exc}"[:200]
    record(history_path, entry)
    return render(entry, read_history(history_path))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entry", required=True, help="JSON file describing this session")
    parser.add_argument("--history", required=True, help="history file on the training PC (JSON lines)")
    parser.add_argument("--out", required=True, help="where to write the Markdown report")
    parser.add_argument("--sample-from", help="text model folder to write a short sample from")
    args = parser.parse_args(argv)
    entry = json.loads(Path(args.entry).read_text(encoding="utf-8-sig"))
    report = build(entry, Path(args.history), sample_from=Path(args.sample_from) if args.sample_from else None)
    Path(args.out).write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
