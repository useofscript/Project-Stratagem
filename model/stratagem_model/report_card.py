"""Stratagem's report card: a fixed set of test questions it is scored on after training.

The questions live in ``model/stratagem_model/eval/report_card.jsonl`` (see docs/REPORT_CARD.md).
They are held out: they must never appear in training data. Two things keep
them out:

- ``drop_leaks`` removes any training conversation that contains a question
  (the chat data builder calls it), and a test checks the generated tool
  practice data;
- ``LeakScan`` reads the training files on the training PC and finds any
  question that is in them anyway. A question found there is left out of the
  score and named on the report, so a leak can never make a score look better.

Every question has a mechanical check (a word, a number, the right tool) and
a reference answer. Two scores come out of a report card:

- **right answers**: the share of questions whose answer passes its check;
- **error score on the right answers**: how surprised the model is by the
  reference answers, in nats per byte of answer text (lower is better). It
  improves long before answers come out right, and it means the same thing
  whatever tokenizer a checkpoint uses, so it can be compared across a
  tokenizer change.

Scoring uses greedy decoding, so the same checkpoint always gets the same card.
Loading questions and scanning for leaks use only the standard library;
scoring needs PyTorch.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

CARD = Path(__file__).resolve().with_name("eval") / "report_card.jsonl"
SUBJECTS = {
    "facts": "Facts",
    "maths": "Maths",
    "code": "Code (Luau and Python)",
    "tools": "Picking the right tool",
    "chat": "Following instructions",
    "files": "Reading files",
    "gnb": "Guts & Bolts",
}
CHECK_KEYS = ("any", "all", "number", "order", "none", "tool", "no_tool")
MAX_TOKENS = 96
LEAK_NGRAM = 8
HISTORY_ROWS = 10

# Tools a question can offer. The built-in ones come from builtin_tools.json;
# the others are the kind an MCP server might offer.
EXTRA_TOOLS = {
    "get_weather": {"name": "get_weather", "description": "Current weather for a city.",
                    "parameters": {"properties": {"city": {}}}},
    "read_file": {"name": "read_file", "description": "Read a text file.",
                  "parameters": {"properties": {"path": {}}}},
}


class CardError(ValueError):
    """The question file is broken."""


# ---------------------------------------------------------------- questions

def _strings(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)


def load_card(path: str | Path = CARD) -> tuple[list[dict[str, Any]], str]:
    """The questions and the SHA-256 of the file (scores only compare on the same file)."""
    path = Path(path)
    raw = path.read_bytes()
    questions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CardError(f"{where}: invalid JSON: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise CardError(f"{where}: each question must be an object")
        qid, subject, question = item.get("id"), item.get("category"), item.get("question")
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise CardError(f"{where}: id must be a new, non-empty string")
        seen.add(qid)
        if subject not in SUBJECTS:
            raise CardError(f"{where}: category must be one of {', '.join(SUBJECTS)}")
        if not isinstance(question, str) or not question.strip():
            raise CardError(f"{where}: question must be a non-empty string")
        if not any(key in item for key in CHECK_KEYS):
            raise CardError(f"{where}: needs a check ({', '.join(CHECK_KEYS)})")
        for key in ("any", "all", "order", "none"):
            if key in item and not _strings(item[key]):
                raise CardError(f"{where}: {key} must be a list of non-empty strings")
        if "number" in item and not re.fullmatch(r"-?\d+(\.\d+)?", str(item["number"])):
            raise CardError(f"{where}: number must be a number written as text")
        tools = item.get("tools")
        if tools is not None:
            if not _strings(tools):
                raise CardError(f"{where}: tools must be a list of tool names")
            unknown = [name for name in tools if name not in all_tools()]
            if unknown:
                raise CardError(f"{where}: unknown tool {unknown[0]!r}")
        if ("tool" in item or item.get("no_tool")) and not tools:
            raise CardError(f"{where}: a tool question needs a tools list")
        if "tool" in item and item["tool"] not in (tools or []):
            raise CardError(f"{where}: the right tool must be one of the tools offered")
        answer = item.get("answer")
        if "tool" in item:
            if not isinstance(answer, dict) or answer.get("name") != item["tool"]:
                raise CardError(f"{where}: answer must be the right tool call")
        elif not isinstance(answer, str) or not answer.strip():
            raise CardError(f"{where}: answer (a reference answer) must be a non-empty string")
        file = item.get("file")
        if file is not None and (not isinstance(file, dict) or not isinstance(file.get("name"), str)
                                 or not isinstance(file.get("text"), str) or not file["text"].strip()):
            raise CardError(f"{where}: file must have a name and some text")
        questions.append(item)
    if not questions:
        raise CardError(f"{path.name} has no questions")
    return questions, hashlib.sha256(raw).hexdigest()


def all_tools() -> dict[str, dict[str, Any]]:
    from .chat_format import builtin_tools

    return {**{tool["name"]: tool for tool in builtin_tools()}, **EXTRA_TOOLS}


def question_messages(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The question as chat messages, with an attached file sent the way the desktop app sends one."""
    messages: list[dict[str, Any]] = []
    if item.get("system"):
        messages.append({"role": "system", "content": item["system"]})
    file = item.get("file")
    if file:
        data = base64.b64encode(file["text"].encode("utf-8")).decode("ascii")
        content: Any = [{"type": "text", "text": item["question"]},
                        {"type": "file", "file": {"filename": file["name"],
                                                  "file_data": f"data:text/plain;base64,{data}"}}]
    else:
        content = item["question"]
    messages.append({"role": "user", "content": content})
    return messages


def question_tools(item: dict[str, Any]) -> list[dict[str, Any]] | None:
    if not item.get("tools"):
        return None
    tools = all_tools()
    return [tools[name] for name in item["tools"]]


def reference_text(item: dict[str, Any]) -> str:
    """What the model should write after ``\\n<assistant`` (an answer or a tool call)."""
    from .chat_format import CALL_TAIL, TEXT_TAIL, call_body

    if "tool" in item:
        return CALL_TAIL + call_body([item["answer"]])
    return TEXT_TAIL + item["answer"]


# ---------------------------------------------------------------- checking

def _pattern(needle: str) -> re.Pattern[str]:
    """Match ``needle`` ignoring case, as a whole word when it starts or ends with a letter or digit."""
    body = re.escape(needle.casefold())
    start = r"(?<!\w)" if needle[:1].isalnum() else ""
    end = r"(?!\w)" if needle[-1:].isalnum() else ""
    return re.compile(start + body + end)


def has(text: str, needle: str) -> bool:
    return _pattern(needle).search(text.casefold()) is not None


def has_number(text: str, number: str) -> bool:
    """``number`` appears as a number of its own: 84 matches "84." and "1,084"? no; "184"? no."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    pattern = r"(?<![\d.])" + re.escape(number) + r"(?!\d|\.\d)"
    return re.search(pattern, cleaned) is not None


def check_text(item: dict[str, Any], text: str) -> bool:
    if "any" in item and not any(has(text, needle) for needle in item["any"]):
        return False
    if "all" in item and not all(has(text, needle) for needle in item["all"]):
        return False
    if "number" in item and not has_number(text, str(item["number"])):
        return False
    if "none" in item and any(has(text, needle) for needle in item["none"]):
        return False
    if "order" in item:
        position = 0
        folded = text.casefold()
        for needle in item["order"]:
            found = _pattern(needle).search(folded, position)
            if found is None:
                return False
            position = found.end()
    return True


def check_reply(item: dict[str, Any], content: str | None, calls: list[dict[str, Any]] | None) -> bool:
    """A reply when tools were offered: the right call, or (for no_tool) a good answer with no call."""
    if item.get("no_tool"):
        return not calls and check_text(item, content or "")
    if not calls:
        return False
    call = calls[0]
    if call.get("name") != item["tool"]:
        return False
    arguments = call.get("arguments") or {}
    for name, needles in (item.get("args_contain") or {}).items():
        value = json.dumps(arguments.get(name, ""), ensure_ascii=False) if not isinstance(arguments.get(name), str) \
            else arguments[name]
        found = [needle.casefold() in value.casefold() for needle in needles]
        if not (any(found) if item.get("args_any") else all(found)):
            return False
    return True


# ---------------------------------------------------------------- scoring

def answer_loss(model: Any, tokenizer: Any, item: dict[str, Any]) -> float | None:
    """Total surprise (nats) at the reference answer, divided by its length in bytes."""
    import torch
    import torch.nn.functional as F

    from .chat_format import ASSISTANT_OPEN
    from .serve import encode_chat_prompt, fit_files

    tools = question_tools(item)
    messages = question_messages(item)
    prompt = fit_files(lambda chars, query: encode_chat_prompt(messages, tokenizer, file_chars=chars, query=query,
                                                               tools=tools or None),
                       messages, model.config.context_length)
    if not tools:
        # encode_chat_prompt already added TEXT_TAIL; score only the answer.
        reference = item["answer"]
    else:
        reference = reference_text(item)
    target = tokenizer.encode(reference) + [tokenizer.eos_id]
    ids = (list(prompt) + target)[-model.config.context_length:]
    if len(target) >= len(ids):
        return None
    device = next(model.parameters()).device
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(tokens)
    logits = logits[0, -len(target) - 1:-1].float()
    loss = F.cross_entropy(logits, torch.tensor(target, dtype=torch.long, device=device), reduction="sum")
    size = len(reference.encode("utf-8")) + 1  # +1 for the end of the answer
    return float(loss.item()) / size


def answer(model: Any, tokenizer: Any, item: dict[str, Any], max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    from .serve import generate_completion, generate_reply

    messages = question_messages(item)
    tools = question_tools(item)
    if tools:
        # No second tries: the card scores the model's first answer, so cards stay comparable.
        reply = generate_reply(model, tokenizer, messages, tools, max_tokens=max_tokens, temperature=0, call_retries=0)
        calls = reply["tool_calls"]
        passed = check_reply(item, reply["content"], calls)
        said = ("(uses a tool) " + "; ".join(f"{c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}"
                                             for c in calls)) if calls else (reply["content"] or "")
    else:
        said, _, _ = generate_completion(model, tokenizer, messages, max_tokens=max_tokens, temperature=0)
        passed = check_text(item, said)
    return {"passed": passed, "said": said.strip()}


def take(checkpoint: str | Path, *, card: str | Path = CARD, device: str = "auto", leaked: Iterable[str] = (),
         max_tokens: int = MAX_TOKENS, time_limit: float = 300.0) -> dict[str, Any]:
    """Score the checkpoint on every question that hasn't been found in training data."""
    import torch

    from .serve import load_model

    questions, card_sha = load_card(card)
    leaked = set(leaked)
    model, tokenizer, resolved = load_model(checkpoint, device)
    torch.manual_seed(0)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for item in questions:
        if item["id"] in leaked:
            continue
        if time.perf_counter() - started > time_limit:
            raise TimeoutError(f"the report card took longer than {time_limit:.0f} seconds")
        result = {"id": item["id"], "subject": item["category"], "question": item["question"]}
        result.update(answer(model, tokenizer, item, max_tokens))
        result["loss"] = answer_loss(model, tokenizer, item)
        results.append(result)
    subjects: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["subject"]].append(result)
    for subject in SUBJECTS:
        items = grouped.get(subject, [])
        if not items:
            continue
        losses = [r["loss"] for r in items if r["loss"] is not None]
        subjects[subject] = {"right": sum(r["passed"] for r in items), "total": len(items),
                             "loss": sum(losses) / len(losses) if losses else None}
    losses = [r["loss"] for r in results if r["loss"] is not None]
    return {
        "card_sha256": card_sha,
        "checkpoint": str(checkpoint),
        "tokenizer": getattr(tokenizer, "__class__", type(tokenizer)).__name__,
        "vocab_size": tokenizer.vocab_size,
        "device": str(resolved),
        "seconds": round(time.perf_counter() - started, 1),
        "right": sum(r["passed"] for r in results),
        "total": len(results),
        "loss": sum(losses) / len(losses) if losses else None,
        "subjects": subjects,
        "left_out": sorted(leaked & {item["id"] for item in questions}),
        "results": results,
    }


# ---------------------------------------------------------------- leaks

_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def question_text(item: dict[str, Any]) -> str:
    """The text that must not be in training data: the question and its answer."""
    answer = item["answer"] if isinstance(item["answer"], str) else json.dumps(item["answer"], ensure_ascii=False)
    return f"{item['question']}\n{answer}"


class LeakFinder:
    """Finds report-card questions inside training text.

    A question is found when any run of ``n`` words of its question-and-answer
    text appears in the training text (or all of it, for texts shorter than
    ``n`` words). Case and punctuation are ignored.
    """

    def __init__(self, questions: list[dict[str, Any]], n: int = LEAK_NGRAM) -> None:
        self.n = n
        self.grams: dict[int, dict[tuple[str, ...], set[str]]] = defaultdict(lambda: defaultdict(set))
        for item in questions:
            words = _words(question_text(item))
            size = min(n, len(words))
            for start in range(len(words) - size + 1):
                self.grams[size][tuple(words[start:start + size])].add(item["id"])
        self.sizes = sorted(self.grams)

    def find_in_words(self, words: list[str]) -> set[str]:
        found: set[str] = set()
        for size in self.sizes:
            table = self.grams[size]
            if len(words) < size:
                continue
            windows = zip(*(words[offset:] for offset in range(size)))
            if table.keys().isdisjoint(windows):
                continue
            for window in zip(*(words[offset:] for offset in range(size))):
                if window in table:
                    found |= table[window]
        return found

    def find(self, text: str) -> set[str]:
        return self.find_in_words(_words(text))


def _record_text(record: Any) -> str:
    if not isinstance(record, dict):
        return ""
    parts = []
    for message in record.get("messages") or []:
        if isinstance(message, dict):
            if isinstance(message.get("content"), str):
                parts.append(message["content"])
            if message.get("tool_calls"):
                parts.append(json.dumps(message["tool_calls"], ensure_ascii=False))
    if isinstance(record.get("text"), str):
        parts.append(record["text"])
    return "\n".join(parts)


def drop_leaks(records: list[dict[str, Any]], card: str | Path = CARD) -> tuple[list[dict[str, Any]], int]:
    """Training conversations without any that contain a report-card question."""
    finder = LeakFinder(load_card(card)[0])
    kept = [record for record in records if not finder.find(_record_text(record))]
    return kept, len(records) - len(kept)


def _chunks(path: Path, offset: int, chunk_bytes: int) -> Iterator[tuple[str, int]]:
    """Text from ``offset`` on, in pieces that end at a line break, with the offset after each."""
    with path.open("rb") as stream:
        stream.seek(offset)
        while True:
            lines = stream.readlines(chunk_bytes)
            if not lines:
                return
            yield b"".join(lines).decode("utf-8", errors="replace"), stream.tell()


class LeakScan:
    """Reads training files for report-card questions, a little each session.

    Progress is kept in a small JSON file, so a big corpus is read across
    several sessions within a time limit each, and a file is read again only
    when it changes (or the questions change).
    """

    def __init__(self, questions: list[dict[str, Any]], card_sha: str, state_path: Path) -> None:
        self.finder = LeakFinder(questions)
        self.card_sha = card_sha
        self.state_path = state_path
        try:
            self.state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.state = {}
        if not isinstance(self.state, dict) or self.state.get("card_sha256") != card_sha:
            self.state = {"card_sha256": card_sha, "files": {}}

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")
        temporary.replace(self.state_path)

    def run(self, paths: Iterable[Path], seconds: float, chunk_bytes: int = 8 << 20) -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        files = self.state["files"]
        current = {}
        read_some = False  # always read at least one piece, so a scan never stalls
        for path in paths:
            path = Path(path)
            if not path.is_file():
                continue
            stat = path.stat()
            key = str(path.resolve())
            entry = files.get(key)
            if not entry or entry.get("size") != stat.st_size or entry.get("mtime_ns") != stat.st_mtime_ns:
                entry = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "offset": 0, "found": []}
            current[key] = entry
            if entry["offset"] >= stat.st_size or (read_some and time.monotonic() >= deadline):
                continue
            found = set(entry["found"])
            jsonl = path.suffix.lower() == ".jsonl"
            for text, offset in _chunks(path, entry["offset"], chunk_bytes):
                if jsonl:
                    for line in text.splitlines():
                        try:
                            found |= self.finder.find(_record_text(json.loads(line)))
                        except ValueError:
                            found |= self.finder.find(line)
                else:
                    found |= self.finder.find(text)
                entry["offset"], entry["found"] = offset, sorted(found)
                read_some = True
                if time.monotonic() >= deadline:
                    break
        self.state["files"] = current
        self._save()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        files = self.state.get("files", {})
        total = sum(entry["size"] for entry in files.values())
        done = sum(min(entry["offset"], entry["size"]) for entry in files.values())
        leaked: dict[str, list[str]] = defaultdict(list)
        for key, entry in files.items():
            for qid in entry["found"]:
                leaked[qid].append(Path(key).name)
        return {"files": len(files), "bytes": total, "checked_bytes": done,
                "complete": done >= total, "leaked": dict(sorted(leaked.items()))}


def training_files(root: Path) -> list[Path]:
    """The training files on the PC: the corpus, the chat data, and any other training text in the folder."""
    paths: list[Path] = []
    corpus = os.environ.get("STRATAGEM_CORPUS_PATH")
    paths.append(Path(corpus) if corpus else root / "corpus.txt")
    for folder in [root, *(child for child in sorted(root.iterdir()) if child.is_dir()
                           and child.name not in {"logs", "checkpoints"})] if root.is_dir() else []:
        for pattern in ("*.txt", "*train*.jsonl", "conversations.jsonl"):
            paths.extend(sorted(folder.glob(pattern)))
    extra = os.environ.get("STRATAGEM_REPORT_CARD_SCAN", "")
    paths.extend(Path(part) for part in extra.split(os.pathsep) if part.strip())
    unique: dict[str, Path] = {}
    for path in paths:
        name = path.name.lower()
        if "validation" in name or name.endswith(".sources.json"):
            continue
        unique.setdefault(str(path.resolve()), path)
    return list(unique.values())


# ---------------------------------------------------------------- history and report

def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percent(right: Any, total: Any) -> str:
    right, total = _number(right), _number(total)
    return "-" if right is None or not total else f"{right / total:.0%}"


def _loss(value: Any) -> str:
    number = _number(value)
    return "-" if number is None else f"{number:.2f}"


def read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def history_row(card: dict[str, Any], model: str, when: str | None = None) -> dict[str, Any]:
    return {
        "finished": when or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "card_sha256": card["card_sha256"],
        "step": card.get("step"),
        "tokenizer": card.get("tokenizer"),
        "right": card["right"],
        "total": card["total"],
        "loss": card.get("loss"),
        "subjects": card["subjects"],
        "left_out": card.get("left_out", []),
    }


def _same(row: dict[str, Any], card: dict[str, Any], model: str) -> bool:
    return row.get("model") == model and row.get("card_sha256") == card["card_sha256"]


def _change(now: Any, before: Any, *, lower_is_better: bool = False) -> str:
    now, before = _number(now), _number(before)
    if now is None or before is None:
        return ""
    if abs(now - before) < 1e-9:
        return "same"
    better = now < before if lower_is_better else now > before
    return "better" if better else "worse"


def render(card: dict[str, Any], model: str, earlier: list[dict[str, Any]], scan: dict[str, Any] | None = None,
           examples: int = 4) -> str:
    """The report card section for a session's summary page."""
    name = "chat model (the one the app uses)" if model == "chat" else "book-and-code model"
    previous = [row for row in earlier if _same(row, card, model)]
    last = previous[-1] if previous else None
    lines = [f"### Report card: {name}", "",
             f"**{card['right']} of {card['total']} right ({_percent(card['right'], card['total'])}).** "
             f"Error score on the right answers: {_loss(card.get('loss'))} (lower is better)."
             + (f" Last time: {last['right']} of {last['total']} right, error score {_loss(last.get('loss'))}."
                if last else " This is its first report card."), "",
             "| Subject | Right | Last time | Error score on the right answers |", "|---|---|---|---|"]
    for subject, title in SUBJECTS.items():
        now = card["subjects"].get(subject)
        if not now:
            continue
        before = (last or {}).get("subjects", {}).get(subject)
        change = _change(now["loss"], (before or {}).get("loss"), lower_is_better=True)
        earlier_right = f"{before['right']} of {before['total']}" if before else "-"
        lines.append(f"| {title} | {now['right']} of {now['total']} | {earlier_right} | "
                     f"{_loss(now['loss'])}{f' ({change})' if change else ''} |")
    lines.append("")
    trend = (previous + [history_row(card, model)])[-HISTORY_ROWS:]
    if len(trend) > 1:
        lines += [f"**Trend, last {len(trend)} report cards:** right answers "
                  + " → ".join(_percent(row["right"], row["total"]) for row in trend)
                  + "; error score " + " → ".join(_loss(row.get("loss")) for row in trend), ""]
    shown = card.get("results", [])
    picks = [r for r in shown if r["passed"]][:1] + [r for r in shown if not r["passed"]][:max(0, examples - 1)]
    if picks:
        lines += ["| Question | Stratagem said | |", "|---|---|---|"]
        for result in picks:
            said = re.sub(r"\s+", " ", result["said"].replace("|", "/").replace("`", "'"))[:120] or "(nothing)"
            question = result["question"].replace("|", "/")[:90]
            lines.append(f"| {question} | {said} | {'right' if result['passed'] else 'wrong'} |")
        lines.append("")
    if card.get("left_out"):
        lines += [f"Left out because they were found in the training text: {', '.join(card['left_out'])}.", ""]
    if scan is not None and not scan.get("complete"):
        share = scan["checked_bytes"] / scan["bytes"] if scan.get("bytes") else 1.0
        lines += [f"Checked {share:.0%} of the training text for test questions so far "
                  "(a bit more is checked every session).", ""]
    return "\n".join(lines)


def session_card(root: Path, checkpoint: Path, model: str, *, step: int | None = None,
                 scan_seconds: float = 90.0, workspace: Path | None = None) -> str:
    """Scan for leaks, score the checkpoint, save the result and return the Markdown section."""
    questions, card_sha = load_card()
    logs = root / "logs"
    scan = LeakScan(questions, card_sha, logs / "report-card-leak-scan.json").run(training_files(root), scan_seconds)
    card = {**take(checkpoint, leaked=scan["leaked"]), "step": step}
    history_path = logs / "report-card.jsonl"
    earlier = read_history(history_path)
    markdown = render(card, model, earlier, scan)
    row = history_row(card, model)
    logs.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    full = {**card, "model": model, "leak_scan": scan, "finished": row["finished"]}
    (logs / "report-card-latest.json").write_text(json.dumps(full, indent=1, ensure_ascii=False) + "\n",
                                                  encoding="utf-8")
    if workspace is not None:
        (workspace / "report-card.json").write_text(json.dumps(full, indent=1, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
    return markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path, help="model folder to score")
    parser.add_argument("--card", type=Path, default=CARD, help="question file (default: the built-in card)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--scan", action="append", type=Path, default=[],
                        help="training file to check for test questions first; repeatable")
    parser.add_argument("--output", type=Path, help="write the full result as JSON here")
    args = parser.parse_args(argv)
    questions, card_sha = load_card(args.card)
    leaked: dict[str, list[str]] = {}
    if args.scan:
        finder = LeakFinder(questions)
        for path in args.scan:
            for text, _ in _chunks(path, 0, 8 << 20):
                for qid in finder.find(text):
                    leaked.setdefault(qid, []).append(path.name)
    card = take(args.checkpoint, card=args.card, device=args.device, leaked=leaked)
    print(render(card, "chat" if "chat" in args.checkpoint.name else "book", []))
    if args.output:
        args.output.write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
