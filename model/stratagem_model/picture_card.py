"""Stratagem's picture report card: questions about pictures it never trained on.

The text report card (``report_card.py``) can't hold pictures, so picture
models get their own card, saved in the same history file
(``logs/report-card.jsonl``) so the app's Training page and the session
summary show it next to the others.

The card is the first 32 held-out COCO pictures (the same ones for every
picture model trained on the same pictures, see
``vision_train.split_held_out``). Each picture is asked one of the four
picture questions in turn ("Describe the picture.", "What is in this image?",
...). An answer counts as right when it uses at least half of the words of one
of the picture's reference captions. The error score is the loss on the
reference captions per letter, which means the same thing for the old
letter-by-letter reader and the word-piece one, so the two can be compared.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import os
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .describe import describe_picture, load_vlm
from .optim import autocast_context, resolve_precision
from .report_card import HISTORY_ROWS, _change, _loss, _percent, read_history
from .vision_data import PROMPTS, ImageCaptionSource, caption_accuracy, load_shards
from .vision_plan import CARD_MODELS, LETTER_OUT, WORD_OUT, usable
from .vision_train import caption_losses, split_held_out

CARD_VERSION = "pictures-v1"
COUNT = 32
PASS = 0.5
MAX_TOKENS = 96
TITLES = {CARD_MODELS[WORD_OUT]: "picture reader (word pieces)",
          CARD_MODELS[LETTER_OUT]: "old picture reader (letters)"}


def card_sha(data: str, count: int = COUNT) -> str:
    return hashlib.sha256(f"{CARD_VERSION}:{data}:{count}:{PASS}:{'|'.join(PROMPTS)}".encode()).hexdigest()


def held_out(images_dir: Path, image_size: int) -> tuple[ImageCaptionSource, str]:
    """The held-out pictures and the data description vision_train records."""
    source = load_shards(images_dir, image_size=image_size)
    return split_held_out(source)[1], f"shards:{len(source)}:{image_size}"


@torch.no_grad()
def take(vlm: Any, tokenizer: Any, held: ImageCaptionSource, data: str, *, count: int = COUNT,
         device: torch.device | None = None, precision: Any = None, max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    """Score one picture model. Greedy answers, so a model always gets the same card."""
    device = device or next(vlm.parameters()).device
    precision = precision or resolve_precision("auto", device)
    count = min(count, len(held))
    if count < 1:
        raise ValueError("no held-out pictures to ask about")
    results = []
    for i in range(count):
        prompt = PROMPTS[i % len(PROMPTS)]
        with autocast_context(device, precision):
            said = describe_picture(vlm, tokenizer, held.images[i], prompt=prompt, max_tokens=max_tokens)
        match = max(caption_accuracy(said, caption) for caption in held.captions[i])
        results.append({"question": prompt, "expected": held.captions[i][0], "said": said,
                        "match": round(match, 3), "passed": match >= PASS})
    _, per_letter = caption_losses(vlm, tokenizer, held, device, precision, count=count)
    right = sum(result["passed"] for result in results)
    return {"card_sha256": card_sha(data, count), "right": right, "total": count, "loss": per_letter,
            "word_match": sum(result["match"] for result in results) / count,
            "reads": "letters" if tokenizer.vocab_size <= 259 else "word pieces",
            "subjects": {"pictures": {"right": right, "total": count, "loss": per_letter}},
            "results": results}


def history_row(card: dict[str, Any], model: str, step: int | None = None) -> dict[str, Any]:
    return {"finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
            "card_sha256": card["card_sha256"], "step": step, "tokenizer": card.get("reads"),
            "right": card["right"], "total": card["total"], "loss": card.get("loss"),
            "word_match": card.get("word_match"), "subjects": card["subjects"], "left_out": []}


def render(card: dict[str, Any], model: str, earlier: list[dict[str, Any]], examples: int = 3) -> str:
    previous = [row for row in earlier if row.get("model") == model and row.get("card_sha256") == card["card_sha256"]]
    last = previous[-1] if previous else None
    change = _change(card.get("loss"), (last or {}).get("loss"), lower_is_better=True)
    lines = [f"### Report card: {TITLES.get(model, model)}", "",
             f"**{card['right']} of {card['total']} pictures described well enough "
             f"({_percent(card['right'], card['total'])}).** Error score per letter of the reference "
             f"captions: {_loss(card.get('loss'))}{f' ({change})' if change else ''} (lower is better)."
             + (f" Last time: {last['right']} of {last['total']}, error score {_loss(last.get('loss'))}."
                if last else " This is its first picture report card."), ""]
    trend = (previous + [history_row(card, model)])[-HISTORY_ROWS:]
    if len(trend) > 1:
        lines += [f"**Trend, last {len(trend)} picture cards:** "
                  + " → ".join(_percent(row["right"], row["total"]) for row in trend), ""]
    shown = card.get("results", [])
    picks = [r for r in shown if r["passed"]][:1] + [r for r in shown if not r["passed"]][:max(0, examples - 1)]
    if picks:
        lines += ["| Question | Stratagem said | A reference caption | |", "|---|---|---|---|"]
        for result in picks:
            said = re.sub(r"\s+", " ", result["said"].replace("|", "/").replace("`", "'"))[:110] or "(nothing)"
            expected = result["expected"].replace("|", "/")[:90]
            lines.append(f"| {result['question']} | {said} | {expected} | {'right' if result['passed'] else 'wrong'} |")
        lines.append("")
    return "\n".join(lines)


def score_and_record(root: Path, folder: Path, model: str, images_dir: Path, *, device: torch.device,
                     step: int | None = None, held: tuple[ImageCaptionSource, str] | None = None,
                     workspace: Path | None = None) -> tuple[dict[str, Any], str]:
    vlm, tokenizer = load_vlm(folder, device)
    if held is None:
        held = held_out(images_dir, vlm.config.image_size)
    card = take(vlm, tokenizer, held[0], held[1], device=device)
    history_path = root / "logs" / "report-card.jsonl"
    markdown = render(card, model, read_history(history_path))
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(history_row(card, model, step), ensure_ascii=False) + "\n")
    if workspace is not None:
        (workspace / f"report-card-{model}.json").write_text(
            json.dumps({**card, "model": model}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    del vlm
    return card, markdown


def session_cards(root: Path, trained: Path, model: str, images_dir: Path, *, device: str = "auto",
                  step: int | None = None, workspace: Path | None = None) -> str:
    """Score the picture model a session just trained. When that is the
    word-piece reader and the old letter reader has no card on the same
    pictures yet, score the letter reader once too, so the two can be compared."""
    torch_device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoints = trained.parent
    card, markdown = score_and_record(root, trained, model, images_dir, device=torch_device, step=step,
                                      workspace=workspace)
    sections = [markdown]
    letters = CARD_MODELS[LETTER_OUT]
    if model == CARD_MODELS[WORD_OUT] and usable(checkpoints, LETTER_OUT):
        earlier = read_history(root / "logs" / "report-card.jsonl")
        old = [row for row in earlier if row.get("model") == letters and row.get("card_sha256") == card["card_sha256"]]
        if not old:
            old_card, old_markdown = score_and_record(root, checkpoints / LETTER_OUT, letters, images_dir,
                                                      device=torch_device, workspace=workspace)
            sections.append(old_markdown)
            old = [old_card]
        verdict = ("The app uses the word-piece picture reader now: it scores at least as well."
                   if card["right"] >= old[-1]["right"] and card["loss"] <= old[-1]["loss"]
                   else f"The app keeps the old letter picture reader until this one scores as well "
                        f"(it got {old[-1]['right']} of {old[-1]['total']}, error score {_loss(old[-1]['loss'])}).")
        sections.append(verdict + "\n")
    return "\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="StratagemTraining folder")
    parser.add_argument("--checkpoint", required=True, type=Path, help="picture model folder to score")
    parser.add_argument("--model", default=None, help="card name (default: from the folder name)")
    parser.add_argument("--images", required=True, type=Path, help="folder of images-*.pt shards")
    parser.add_argument("--step", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--markdown", type=Path, help="also write the summary section here")
    parser.add_argument("--time-limit", type=float,
                        default=float(os.environ.get("STRATAGEM_PICTURE_CARD_SECONDS", "600")),
                        help="stop (and show where it was) after this many seconds, so a stuck card "
                             "can never hold up the training PC")
    args = parser.parse_args(argv)
    if args.time_limit > 0:
        faulthandler.dump_traceback_later(args.time_limit, exit=True)
    model = args.model or CARD_MODELS.get(args.checkpoint.name, args.checkpoint.name)
    try:
        markdown = session_cards(args.root, args.checkpoint, model, args.images, device=args.device,
                                 step=args.step, workspace=args.workspace)
    except (OSError, ValueError) as exc:
        print(f"Picture report card failed: {exc}", file=sys.stderr)
        return 1
    finally:
        faulthandler.cancel_dump_traceback_later()
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
