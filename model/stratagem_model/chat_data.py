"""Openly licensed chat examples for teaching Stratagem to answer like an assistant.

Source: OpenAssistant OASST2 (Apache-2.0). Volunteers wrote both the questions
and the answers by hand, and each message was reviewed and ranked by other
volunteers. Messages that OASST marks as synthetic (written by a model) are
left out, so no text written by another company's AI ends up in the data.

What this module does:

1. Downloads OASST2's "ready" message trees from Hugging Face, after checking
   that the dataset card still says Apache-2.0.
2. Leaves out messages most raters flagged (spam, rude, off-task, wrong
   language, personal details) or rated very low quality (``low_rated``).
   Walks each English tree along the best-ranked remaining replies and turns it into
   chat conversations in Stratagem's format
   (``{"messages": [...], "metadata": {...}}``).
3. Fits every conversation into the model's context (512 bytes for the
   current 60M model). Long answers are cut at the end of a sentence; answers
   that can't be cut cleanly are left out.
4. Splits the result into ``train.jsonl`` and a held-out ``validation.jsonl``
   with ``prepare_sft_dataset`` and writes ``SOURCES.json`` with the licence.

Uses only the standard library, so it runs on the training PC before
anything else is installed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

try:  # imported as part of the package
    from .bulk_books import _get
    from .dataset_prep import prepare_sft_dataset
except ImportError:  # run as a plain script from its own folder
    from bulk_books import _get  # type: ignore
    from dataset_prep import prepare_sft_dataset  # type: ignore

OASST_DATASET = "OpenAssistant/oasst2"
OASST_API = f"https://huggingface.co/api/datasets/{OASST_DATASET}"
OASST_FILE_URL = f"https://huggingface.co/datasets/{OASST_DATASET}/resolve/main/{{name}}"
OASST_LICENSE = "Apache-2.0"
ALLOWED_LICENSES = {"apache-2.0"}
OASST_TREES_PATTERN = re.compile(r"(^|/)[^/]*ready\.trees\.jsonl\.gz$")

DEFAULT_CONTEXT = 512
# Bump when the records change, so the training PC rebuilds its chat data.
# 2: tool-use practice and tool lists added.
# 3: worked maths, calculator practice and GSM8K added (math_data.py).
# 4: practice for run_python, search_memory and second tries added (tool_skills.py).
# 5: run_shell practice added (tool_skills.py).
# 6: server_stats and server_job practice added (server_practice.py).
# 7: messages that OASST's volunteers rated low quality, spam, rude or off-task left out.
# 8: Guts & Bolts game planning practice added (game_design.py).
# 9: practice for answering from what the app looked up first (lookup_practice.py).
# 10: building, testing and fixing games with Guts & Bolts Studio's tools (studio_practice.py);
#     every game is now one Model the build tool makes.
DATA_FORMAT = 10
TOOL_PRACTICE_SHARE = 0.25  # generated tool conversations, per human-written one
TOOL_SKILLS_SHARE = 0.15  # generated run_python / search_memory / second-try chats, per human-written one
SERVER_PRACTICE_SHARE = 0.04  # generated server_stats / server_job chats, per human-written one
GAME_PLANNING_SHARE = 0.05  # generated Guts & Bolts game plans, per human-written one
LOOKUP_PRACTICE_SHARE = 0.05  # generated "answer from what was looked up" chats, per human-written one
STUDIO_PRACTICE_SHARE = 0.05  # generated Guts & Bolts Studio build / test / fix chats, per human-written one
TOOL_LIST_SHARE = 0.2  # human-written conversations also shown with a tool list
# Maths, per human-written conversation: generated worked examples and
# calculator calls, and GSM8K's human-written word problems (training split).
MATHS_PRACTICE_SHARE = 0.15
GSM8K_SHARE = 0.1
MIN_ANSWER_BYTES = 120
SYSTEM_PROMPT_SHARE = 0.25
# Short, plain setup lines, so the model also learns to answer when the app
# sends a system prompt. They carry no facts beyond the assistant's name.
SYSTEM_PROMPTS = (
    "You are Stratagem, a helpful assistant.",
    "You are Stratagem. Answer clearly and briefly.",
    "You are a helpful assistant.",
)
# Answers that name another assistant would teach Stratagem the wrong name.
_OTHER_IDENTITY = re.compile(
    r"open[\s-]?assistant|\blaion\b|\bchatgpt\b|\bopenai\b|as an ai language model", re.I
)
_SENTENCE_END = re.compile(r"(?<=[.!?:])\s|\n")


class ChatDataError(RuntimeError):
    """The source could not be used as expected (licence changed, file missing)."""


def message_cost(role: str, text: str) -> int:
    """Tokens one message takes with the byte tokenizer: header, text, end token."""
    return len(f"\n<{role}>\n".encode("utf-8")) + len(text.encode("utf-8")) + 1


def conversation_cost(messages: list[dict[str, str]]) -> int:
    """Tokens a whole conversation takes, including the start token."""
    return 1 + sum(message_cost(m["role"], m["content"]) for m in messages)


def trim_answer(text: str, budget: int, minimum: int = MIN_ANSWER_BYTES) -> str | None:
    """Cut ``text`` at a sentence end so it is at most ``budget`` UTF-8 bytes.

    Returns ``None`` when no clean cut keeps at least ``minimum`` bytes, or
    the cut would end inside a code block.
    """
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    if budget < minimum:
        return None
    head = raw[:budget].decode("utf-8", errors="ignore")
    cuts = [match.start() for match in _SENTENCE_END.finditer(head)]
    for cut in reversed(cuts):
        kept = head[:cut].rstrip()
        if len(kept.encode("utf-8")) < minimum:
            return None
        if kept.count("```") % 2 == 0:
            return kept
    return None


# OASST volunteers labelled messages with scores from 0 to 1 (the share of
# raters who ticked a flag, or an average rating). A message is left out when
# most raters flagged it, or rated its quality very low. Messages without
# labels are kept, as before.
BAD_FLAGS = ("spam", "fails_task", "lang_mismatch", "pii", "not_appropriate", "hate_speech",
             "sexual_content", "toxicity")
FLAG_LIMIT = 0.5
LOWEST_QUALITY = 0.25


def label_scores(node: dict[str, Any]) -> dict[str, float]:
    """A message's labels as {name: score}. OASST stores them as parallel lists."""
    labels = node.get("labels")
    if not isinstance(labels, dict):
        return {}
    names, values = labels.get("name"), labels.get("value")
    if isinstance(names, list) and isinstance(values, list):
        pairs = zip(names, values)
    else:
        pairs = labels.items()
    return {str(name): float(value) for name, value in pairs
            if isinstance(value, (int, float)) and not isinstance(value, bool)}


def low_rated(node: dict[str, Any]) -> bool:
    """True when OASST's raters flagged the message, or rated its quality very low."""
    scores = label_scores(node)
    if any(scores.get(flag, 0.0) >= FLAG_LIMIT for flag in BAD_FLAGS):
        return True
    return scores.get("quality", 1.0) < LOWEST_QUALITY


def _usable(node: dict[str, Any]) -> bool:
    text = node.get("text")
    return (
        isinstance(text, str) and bool(text.strip())
        and node.get("lang") == "en"
        and not node.get("deleted")
        and not node.get("synthetic")
        and node.get("review_result", True) is not False
        and not low_rated(node)
    )


def count_low_rated(node: dict[str, Any]) -> int:
    """How many messages in a tree (this one and every reply) are low rated."""
    total, waiting = 0, [node]
    while waiting:
        current = waiting.pop()
        total += low_rated(current)
        waiting.extend(reply for reply in current.get("replies") or [] if isinstance(reply, dict))
    return total


def _ranked(replies: Iterable[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    usable = [r for r in replies or [] if r.get("role") == role and _usable(r)]
    return sorted(usable, key=lambda r: (r.get("rank") is None, r.get("rank") or 0))


def _role(oasst_role: str) -> str:
    return "user" if oasst_role == "prompter" else "assistant"


def fit_conversation(turns: list[dict[str, str]], context: int,
                     system: str | None = None) -> list[dict[str, str]] | None:
    """Keep as many whole turns as fit, ending on an assistant answer.

    ``turns`` alternates user, assistant. The last kept answer may be cut at
    a sentence end. Returns ``None`` if not even the first answer fits.
    """
    limit = context + 1  # one training window holds context + 1 tokens
    messages: list[dict[str, str]] = [{"role": "system", "content": system}] if system else []
    kept: list[dict[str, str]] = []
    for index in range(0, len(turns) - 1, 2):
        user, answer = turns[index], turns[index + 1]
        base = conversation_cost(messages + kept + [user]) + message_cost("assistant", "")
        room = limit - base
        if room <= 0:
            break
        text = trim_answer(answer["content"], room)
        if text is None:
            break
        kept += [user, {"role": "assistant", "content": text}]
        if text != answer["content"]:
            break  # a cut answer ends the conversation
    if not kept:
        return None
    return messages + kept


def tree_conversations(tree: dict[str, Any]) -> Iterator[list[dict[str, str]]]:
    """Conversations from one OASST tree: the best path, plus the second-best
    first answer on its own."""
    root = tree.get("prompt") or {}
    if root.get("role") != "prompter" or not _usable(root):
        return
    answers = _ranked(root.get("replies"), "assistant")
    for position, answer in enumerate(answers[:2]):
        turns = [{"role": "user", "content": root["text"].strip()},
                 {"role": "assistant", "content": answer["text"].strip()}]
        if _OTHER_IDENTITY.search(answer["text"]):
            continue
        node = answer
        while position == 0:  # follow the best path only from the best answer
            follow = _ranked(node.get("replies"), "prompter")
            if not follow:
                break
            reply = _ranked(follow[0].get("replies"), "assistant")
            if not reply or _OTHER_IDENTITY.search(reply[0]["text"]):
                break
            turns += [{"role": "user", "content": follow[0]["text"].strip()},
                      {"role": "assistant", "content": reply[0]["text"].strip()}]
            node = reply[0]
        yield turns


def build_records(trees: Iterable[dict[str, Any]], context: int = DEFAULT_CONTEXT,
                  seed: int = 1337) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Chat records that fit ``context``, with counts of what was kept and why."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    counts = {"trees": 0, "english_trees": 0, "conversations": 0, "kept": 0,
              "kept_whole": 0, "kept_cut": 0, "too_long": 0, "low_rated_messages": 0}
    for tree in trees:
        counts["trees"] += 1
        if (tree.get("prompt") or {}).get("lang") != "en":
            continue
        counts["english_trees"] += 1
        counts["low_rated_messages"] += count_low_rated(tree.get("prompt") or {})
        tree_id = str(tree.get("message_tree_id") or "unknown")
        for turns in tree_conversations(tree):
            counts["conversations"] += 1
            system = rng.choice(SYSTEM_PROMPTS) if rng.random() < SYSTEM_PROMPT_SHARE else None
            messages = fit_conversation(turns, context, system)
            if messages is None and system:
                messages = fit_conversation(turns, context)
            if messages is None:
                counts["too_long"] += 1
                continue
            dialogue = [m for m in messages if m["role"] != "system"]
            whole = dialogue == turns[:len(dialogue)]
            counts["kept"] += 1
            counts["kept_whole" if whole else "kept_cut"] += 1
            records.append({
                "messages": messages,
                "metadata": {
                    "source": f"{OASST_DATASET} tree {tree_id}",
                    "license": OASST_LICENSE,
                    "domain": "chat",
                },
            })
    return records, counts


def _record_texts(record: dict[str, Any]) -> list[str]:
    texts = []
    for message in record["messages"]:
        texts.append(message.get("content") or "")
        texts += [json.dumps(call.get("arguments"), ensure_ascii=False) for call in message.get("tool_calls") or []]
    return texts


def read_trees(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def find_trees_file(info: dict[str, Any]) -> str:
    """Check the dataset card's licence and pick the reviewed trees file."""
    license_value = (info.get("cardData") or {}).get("license")
    licenses = {str(v).lower() for v in (license_value if isinstance(license_value, list) else [license_value])}
    if not licenses or not licenses <= ALLOWED_LICENSES:
        raise ChatDataError(f"{OASST_DATASET} licence is {license_value!r}, not Apache-2.0; not using it")
    names = sorted(s.get("rfilename", "") for s in info.get("siblings") or [])
    matches = [name for name in names if OASST_TREES_PATTERN.search(name)]
    if not matches:
        raise ChatDataError(f"no '*ready.trees.jsonl.gz' file found in {OASST_DATASET}")
    return matches[-1]


def fetch_oasst(cache_dir: Path, getter: Callable[..., bytes] = _get) -> tuple[Path, dict[str, Any]]:
    """Download OASST2's reviewed trees once. Returns the file and its source record."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    info = json.loads(getter(OASST_API, timeout=60.0).decode("utf-8"))
    name = find_trees_file(info)
    target = cache_dir / Path(name).name
    url = OASST_FILE_URL.format(name=name)
    if not target.exists():
        data = getter(url, timeout=600.0)
        gzip.decompress(data)  # fails early on a broken download
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(target)
    source = {
        "name": OASST_DATASET,
        "url": f"https://huggingface.co/datasets/{OASST_DATASET}",
        "file": url,
        "license": OASST_LICENSE,
        "license_checked": (info.get("cardData") or {}).get("license"),
        "revision": info.get("sha"),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "written_by": "human volunteers; messages marked synthetic were left out",
        "downloaded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return target, source


def prepare_chat_data(out_dir: Path, trees_path: Path, source: dict[str, Any], *,
                      context: int = DEFAULT_CONTEXT, validation_fraction: float = 0.05,
                      seed: int = 1337, gsm8k_path: Path | None = None,
                      gnb_dir: Path | None = None) -> dict[str, Any]:
    """Build, split and record the chat data. Writes COMPLETE.json last.

    ``gnb_dir`` is the Guts & Bolts pack (``gnb_knowledge``); when it has
    been built, its practice conversations are added (never its held-out ones).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    records, counts = build_records(read_trees(trees_path), context=context, seed=seed)
    if not records:
        raise ChatDataError("no chat conversations fit the model's context")
    from . import (game_design, lookup_practice, math_data, server_practice, studio_practice,  # torch-free
                   tool_data, tool_skills)

    rng = random.Random(seed + 1)
    shown_with_tools = 0
    for index, record in enumerate(records):
        if rng.random() < TOOL_LIST_SHARE:
            changed = tool_data.with_tool_list(record, rng, context)
            if changed is not None:
                records[index] = changed
                shown_with_tools += 1
    human = len(records)
    practice = tool_data.generate(max(1, int(human * TOOL_PRACTICE_SHARE)), context=context, seed=seed)
    # Generated sums must not give away the report card's maths questions.
    practice = [r for r in practice if not math_data.is_held_out(_record_texts(r))]
    gsm8k = math_data.read_gsm8k(gsm8k_path) if gsm8k_path else []
    maths, maths_counts = math_data.chat_records(
        max(1, int(human * MATHS_PRACTICE_SHARE)), context=context, seed=seed, gsm8k=gsm8k,
        gsm8k_count=int(human * GSM8K_SHARE))
    # The newer tools (sandbox, old-chat search, second tries). Most don't fit the
    # old 512-letter window; they're meant for the word-piece model's longer one.
    skills = tool_skills.generate(max(1, int(human * TOOL_SKILLS_SHARE)), context=context, seed=seed,
                                  is_held_out=math_data.is_held_out)
    # Watching and managing the server the app runs on (docs/SERVER.md).
    server = server_practice.generate(max(1, int(human * SERVER_PRACTICE_SHARE)), context=context, seed=seed,
                                      is_held_out=math_data.is_held_out)
    # Planning small Guts & Bolts games step by step (docs/GAME_BUILDING.md).
    games = game_design.generate(max(1, int(human * GAME_PLANNING_SHARE)), context=context, seed=seed,
                                 is_held_out=math_data.is_held_out)
    # Answering from what the app looked up in the user's files and chats (src/lookup.rs).
    lookup = lookup_practice.generate(max(1, int(human * LOOKUP_PRACTICE_SHARE)), context=context, seed=seed,
                                      is_held_out=math_data.is_held_out)
    records += practice + skills + server + games + lookup + maths
    # Building, testing and fixing them with Guts & Bolts Studio's tools.
    studio = studio_practice.generate(max(1, int(human * STUDIO_PRACTICE_SHARE)), context=context, seed=seed,
                                      is_held_out=math_data.is_held_out)
    records += practice + skills + server + games + studio + maths
    from . import gnb_knowledge

    gnb = gnb_knowledge.pack_records(gnb_dir, context) if gnb_dir is not None else None
    if gnb is not None:
        records += gnb["records"]
    # The report card's test questions must never be trained on (docs/REPORT_CARD.md).
    from .report_card import drop_leaks

    records, counts["report_card_dropped"] = drop_leaks(records)
    counts["chat_shown_with_tools"] = shown_with_tools
    counts["tool_practice"] = len(practice)
    counts["tool_skills_practice"] = len(skills)
    counts["server_practice"] = len(server)
    counts["game_planning_practice"] = len(games)
    counts["lookup_practice"] = len(lookup)
    counts["studio_practice"] = len(studio)
    counts.update(maths_counts)
    if gnb is not None:
        counts["gnb_practice"] = len(gnb["records"])
        counts["gnb_left_out_too_long"] = gnb["dropped"]
    raw = out_dir / "conversations.jsonl"
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    manifest = prepare_sft_dataset([raw], out_dir, validation_fraction=validation_fraction, seed=seed)
    sources = {"sources": [{**source, **{k: v for k, v in counts.items()}}], "context_bytes": context}
    (out_dir / "SOURCES.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    tool_source = {"name": tool_data.SOURCE, "license": tool_data.LICENSE, "count": len(practice),
                   "written_by": "templates and word lists in tool_data.py"}
    sources["sources"].append(tool_source)
    sources["sources"].append({"name": math_data.SOURCE, "license": math_data.LICENSE,
                               "count": maths_counts["maths_worked"] + maths_counts["maths_calculator"],
                               "written_by": "templates and word lists in math_data.py; answers worked out by code"})
    sources["sources"].append({"name": tool_skills.SOURCE, "license": tool_skills.LICENSE, "count": len(skills),
                               "written_by": "templates in tool_skills.py; every program's output really run by Python"})
    sources["sources"].append({"name": server_practice.SOURCE, "license": server_practice.LICENSE, "count": len(server),
                               "written_by": "templates and made-up servers in server_practice.py, in the app's own wording"})
    sources["sources"].append({"name": game_design.SOURCE, "license": game_design.LICENSE, "count": len(games),
                               "written_by": "templates in game_design.py; scripts written for Guts & Bolts' own API"})
    sources["sources"].append({"name": lookup_practice.SOURCE, "license": lookup_practice.LICENSE, "count": len(lookup),
                               "written_by": "templates and made-up facts in lookup_practice.py, in the app's own wording"})
    sources["sources"].append({"name": studio_practice.SOURCE, "license": studio_practice.LICENSE, "count": len(studio),
                               "written_by": "templates in studio_practice.py; Studio's own tool list and error wording"})
    if maths_counts["maths_gsm8k"]:
        sources["sources"].append({"name": math_data.GSM8K_NAME, "url": math_data.GSM8K_URL,
                                   "file": math_data.GSM8K_TRAIN_URL, "license": math_data.GSM8K_LICENSE,
                                   "sha256": math_data.GSM8K_TRAIN_SHA256, "count": maths_counts["maths_gsm8k"],
                                   "written_by": "people (grade-school maths problems and worked answers)"})
    if gnb is not None:
        sources["sources"].append({"name": gnb_knowledge.SOURCE, "license": gnb_knowledge.LICENSE,
                                   "count": len(gnb["records"]), "pack_chat_sha256": gnb["chat_sha256"],
                                   "written_by": "the Guts & Bolts repository's own text; moderation posts "
                                                 "from templates in gnb_knowledge.py"})
    (out_dir / "SOURCES.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    summary = {
        "format": DATA_FORMAT,
        "context_bytes": context,
        "train_records": manifest["train_records"],
        "validation_records": manifest["validation_records"],
        "train_sha256": manifest["train_sha256"],
        "validation_sha256": manifest["validation_sha256"],
        "gnb_chat_sha256": gnb["chat_sha256"] if gnb is not None else None,
        **counts,
    }
    (out_dir / "COMPLETE.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="where train.jsonl, validation.jsonl and SOURCES.json go")
    parser.add_argument("--cache-dir", help="where the downloaded OASST2 file is kept (default: OUT_DIR/download)")
    parser.add_argument("--trees", help="use this OASST trees file instead of downloading")
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT, help="model context in tokens (bytes)")
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--gsm8k", help="GSM8K training file to use instead of downloading it")
    parser.add_argument("--no-gsm8k", action="store_true", help="leave GSM8K out")
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.out_dir)
    if args.trees:
        trees = Path(args.trees)
        source = {"name": OASST_DATASET, "license": OASST_LICENSE, "file": str(trees),
                  "sha256": hashlib.sha256(trees.read_bytes()).hexdigest()}
    else:
        trees, source = fetch_oasst(Path(args.cache_dir) if args.cache_dir else out_dir / "download")
    from . import math_data

    if args.no_gsm8k:
        gsm8k = None
    elif args.gsm8k:
        gsm8k = Path(args.gsm8k)
    else:
        gsm8k = math_data.try_fetch_gsm8k(Path(args.cache_dir) if args.cache_dir else out_dir / "download")
    summary = prepare_chat_data(out_dir, trees, source, context=args.context,
                                validation_fraction=args.validation_fraction, seed=args.seed, gsm8k_path=gsm8k)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
