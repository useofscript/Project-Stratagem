"""Learning from the likes and dislikes saved in the desktop app.

The app keeps every Like and Dislike in ``ratings.json`` in its data folder
on this PC (``src/ratings.rs``, docs/LIKES.md). Each rating has its own copy
of the chat before the answer and the answer itself. A chat training session
reads that file and, when you allow it and there are enough likes, uses it in
two ways:

1. **Liked answers become practice.** Each liked answer is added to the chat
   data a few times (``LIKE_COPIES``), so fine-tuning leans towards answers
   like it.
2. **Pairs teach a preference.** When the same question has an answer you
   liked and one you disliked (often because you pressed Try again), the pair
   goes to a short preference step (``dpo_train``) that makes the liked
   answer more likely than the disliked one.

Only ratings made in the app are used, nothing else. Anything that matches
a report-card question or a held-out maths question is left out, so the
report card stays a fair test. Uses only the standard library.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

FORMAT = 1                # matches ratings::FORMAT in src/ratings.rs
FILE_NAME = "ratings.json"
MIN_LIKES = 10            # matches ratings::MIN_LIKES: training waits for this many likes
LIKE_COPIES = 3           # each liked answer is practised this many times per pass
MIN_PAIRS = 4             # the preference step needs at least this many pairs
PAIRS_PER_QUESTION = 4    # most liked x disliked pairs taken from one question
_ROLES = {"system", "user", "assistant", "tool"}


def default_ratings_path() -> Path | None:
    """Where the desktop app saves ratings on this PC (its data folder)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return Path(base) / "ProjectStratagem" / FILE_NAME if base else None
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ProjectStratagem" / FILE_NAME
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "ProjectStratagem" / FILE_NAME


def _valid_message(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("role") not in _ROLES:
        return False
    if message["role"] == "assistant" and "tool_calls" in message:
        calls = message["tool_calls"]
        return isinstance(calls, list) and bool(calls) and all(
            isinstance(call, dict) and isinstance(call.get("name"), str) and call["name"].strip()
            and isinstance(call.get("arguments"), dict) for call in calls)
    content = message.get("content")
    return isinstance(content, str) and bool(content.strip())


def _valid_rating(rating: Any) -> bool:
    if not isinstance(rating, dict) or not isinstance(rating.get("liked"), bool):
        return False
    answer, messages = rating.get("answer"), rating.get("messages")
    if not isinstance(answer, str) or not answer.strip():
        return False
    if not isinstance(messages, list) or not messages or not all(_valid_message(m) for m in messages):
        return False
    return any(message["role"] == "user" for message in messages)


def read_ratings(path: Path | None) -> tuple[list[dict[str, Any]], str]:
    """The usable ratings and a word for the file's state.

    The state is ``missing``, ``unreadable``, ``off`` (the app's "Learn from
    my likes and dislikes" switch is off) or ``on``. Ratings come back only
    when it is ``on``; broken ratings are skipped.
    """
    if path is None or not path.is_file():
        return [], "missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return [], "unreadable"
    if not isinstance(data, dict) or data.get("format") != FORMAT or not isinstance(data.get("ratings"), list):
        return [], "unreadable"
    if data.get("use_for_training") is not True:
        return [], "off"
    return [rating for rating in data["ratings"] if _valid_rating(rating)], "on"


def _texts(rating: dict[str, Any]) -> list[str]:
    texts = [rating["answer"]]
    for message in rating["messages"]:
        if isinstance(message.get("content"), str):
            texts.append(message["content"])
        if message.get("tool_calls"):
            texts.append(json.dumps(message["tool_calls"], ensure_ascii=False))
    return texts


def held_out_filter():
    """A test that says whether a rating touches the report card or held-out maths."""
    from . import math_data, report_card

    finder = report_card.LeakFinder(report_card.load_card()[0])

    def touches(rating: dict[str, Any]) -> bool:
        texts = _texts(rating)
        return math_data.is_held_out(texts) or any(finder.find(text) for text in texts)

    return touches


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages in the shape the trainer reads (tool calls get ids)."""
    cleaned = []
    for message in messages:
        if message["role"] == "assistant" and "tool_calls" in message:
            calls = [{"id": str(call.get("id") or f"call{index}"), "name": call["name"].strip(),
                      "arguments": call["arguments"]} for index, call in enumerate(message["tool_calls"])]
            cleaned.append({"role": "assistant", "tool_calls": calls})
        else:
            cleaned.append({"role": message["role"], "content": message["content"]})
    return cleaned


def question_key(messages: list[dict[str, Any]]) -> str:
    """Ratings with the same chat before the answer are answers to the same question."""
    return json.dumps(_clean_messages(messages), ensure_ascii=False, sort_keys=True)


def liked_records(ratings: list[dict[str, Any]], copies: int = LIKE_COPIES) -> list[dict[str, Any]]:
    """Each liked answer as a training conversation, ``copies`` times."""
    records = []
    for rating in ratings:
        if rating["liked"]:
            messages = _clean_messages(rating["messages"]) + [{"role": "assistant", "content": rating["answer"].strip()}]
            records += [{"messages": messages, "source": "your likes"}] * copies
    return records


def preference_pairs(ratings: list[dict[str, Any]], per_question: int = PAIRS_PER_QUESTION) -> list[dict[str, Any]]:
    """Pairs of (liked, disliked) answers to the same question."""
    groups: dict[str, dict[str, list[str]]] = {}
    prompts: dict[str, list[dict[str, Any]]] = {}
    for rating in ratings:
        key = question_key(rating["messages"])
        prompts.setdefault(key, _clean_messages(rating["messages"]))
        side = groups.setdefault(key, {"liked": [], "disliked": []})["liked" if rating["liked"] else "disliked"]
        answer = rating["answer"].strip()
        if answer not in side:
            side.append(answer)
    pairs = []
    for key, sides in groups.items():
        made = 0
        for chosen in sides["liked"]:
            for rejected in sides["disliked"]:
                if made < per_question and chosen != rejected:
                    pairs.append({"messages": prompts[key], "chosen": chosen, "rejected": rejected})
                    made += 1
    return pairs


def prepare(path: Path | None, out_dir: Path, *, min_likes: int | None = None,
            touches_held_out=None) -> dict[str, Any]:
    """Reads the ratings and writes ``likes.jsonl`` and ``pairs.jsonl`` to ``out_dir``.

    Returns a summary: ``status`` is ``ready`` when there are enough likes to
    use, otherwise why not (``missing``, ``unreadable``, ``off``,
    ``too-few``). Old files in ``out_dir`` are removed first, so a session
    never trains on likes you've since taken back or turned off.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("likes.jsonl", "pairs.jsonl"):
        (out_dir / name).unlink(missing_ok=True)
    if min_likes is None:
        min_likes = MIN_LIKES
    ratings, state = read_ratings(path)
    summary: dict[str, Any] = {"status": state, "likes": 0, "dislikes": 0, "left_out_held_out": 0,
                               "liked_records": 0, "pairs": 0, "min_likes": min_likes}
    if state != "on":
        return summary
    touches = touches_held_out or held_out_filter()
    kept = [rating for rating in ratings if not touches(rating)]
    summary["left_out_held_out"] = len(ratings) - len(kept)
    summary["likes"] = sum(1 for rating in kept if rating["liked"])
    summary["dislikes"] = len(kept) - summary["likes"]
    if summary["likes"] < min_likes:
        summary["status"] = "too-few"
        return summary
    records, pairs = liked_records(kept), preference_pairs(kept)
    with (out_dir / "likes.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (out_dir / "pairs.jsonl").open("w", encoding="utf-8") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
    summary.update(status="ready", liked_records=len(records), pairs=len(pairs))
    return summary


def describe(summary: dict[str, Any] | None) -> str:
    """One plain line for the session report."""
    if not summary:
        return ""
    status = summary.get("status")
    if status == "missing":
        return "No likes or dislikes saved in the app yet."
    if status == "unreadable":
        return "The app's ratings file couldn't be read, so this session left it alone."
    if status == "off":
        return "Learning from likes is switched off in the app."
    likes, dislikes = summary.get("likes", 0), summary.get("dislikes", 0)
    if status == "too-few":
        return (f"{likes} likes and {dislikes} dislikes saved; training starts using them at "
                f"{summary.get('min_likes', MIN_LIKES)} likes.")
    line = f"Practised on {likes} liked answers"
    if summary.get("pairs"):
        line += f" and {summary['pairs']} liked-vs-disliked pairs"
    return line + "."
