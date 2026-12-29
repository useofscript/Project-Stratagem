"""Guts & Bolts know-how for Stratagem, so it can later become Fyxa.

Guts & Bolts (github.com/guts-bolts/guts-bolts) is the owner's own game
creation platform. Its code is already in the code corpus (``code_corpus``).
This module turns the parts that explain how Guts & Bolts works into two
things:

1. ``gnb.txt``: clean reading text for the book-and-code corpus. It holds the
   Fyxa build guides, the Studio lessons, the engine docs, the developer page,
   the Terms of Service (with the site rules), the copyright page, every
   roadmap entry, every update-log entry and the script reference (each
   function's usage and one line on what it does).
2. Chat practice (``chat.jsonl``) built from that same text:

   - questions about the script functions ("What does Effects.Blood do?"),
   - questions about the guides, lessons and docs, answered with their own
     words,
   - roadmap and update questions ("Is the AI safety check done?"),
   - questions about the Terms and site rules,
   - moderation practice: "is this post okay on Guts & Bolts, and why?". The
     example posts are made from short templates and word lists in this file
     (like ``tool_data``), and every answer quotes the Guts & Bolts rule it
     rests on, word for word. Answers say to flag a post for staff, because
     on Guts & Bolts staff decide, never the AI.

   About a tenth of the topics are held out in ``heldout.jsonl``: they are
   never trained on, so the report card can test whether Stratagem really
   learned Guts & Bolts and not just these exact questions.

What is left out on purpose:

- ``assets/fyxa/evals``: Guts & Bolts' own Fyxa test questions. Its README
  says they are for evaluation and must never be trained on.
- Security audits, operations notes (servers, databases, backups) and
  internal plans (``docs/security``, ``docs/operations``,
  ``docs/superpowers``, ``SECURITY.md``, ``STRIPE_INTEGRATION_TODO.md``).
- Anything about real users: no database rows, reports, moderation cases,
  messages or uploads are read. Only files in the public repository are.
- Email addresses are removed from the text, and a file that looks like it
  holds a secret (keys, tokens, passwords) is skipped.

Uses only the standard library and runs on the training PC. It downloads the
repository as a zip (``--repo-dir`` reads a local checkout instead).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import html
import io
import json
import os
import random
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

try:  # imported as part of the package
    from .code_corpus import ARCHIVE_URL, OWNER_LICENSE, _get, looks_secret
except ImportError:  # run as a plain script from its own folder
    from code_corpus import ARCHIVE_URL, OWNER_LICENSE, _get, looks_secret  # type: ignore

OWNER, REPO = "guts-bolts", "guts-bolts"
SOURCE = "Guts & Bolts (github.com/guts-bolts/guts-bolts)"
LICENSE = OWNER_LICENSE
DOMAIN = "guts-and-bolts"
MODERATION_DOMAIN = "guts-and-bolts-moderation"
# Bump when the files written change, so the training PC rebuilds them.
PACK_FORMAT = 1
HELDOUT_SHARE = 0.1
MODERATION_EXAMPLES = 1200
MAX_FILE_BYTES = 200_000

# Reading text: user- and creator-facing docs only.
DOC_PATTERNS = (
    "README.md",
    "RELEASE_NOTES.md",
    "catalog/README.md",
    "assets/fyxa/skills/*.md",
    "docs/studio-learn-lessons.md",
    "docs/engine/*.md",
)
HTML_PAGES = ("website/developers.html", "website/copyright.html")
TERMS_FILE = "website/app/app.js"
SCRIPT_HELP_FILE = "src/scripting/ScriptHelp.cpp"
ROADMAP_DIR = "worker/roadmap/"
UPDATES_DIR = "worker/updates/"
NEVER = (
    "assets/fyxa/evals/*",
    "docs/security/*",
    "docs/operations/*",
    "docs/superpowers/*",
    "SECURITY.md",
    "STRIPE_INTEGRATION_TODO.md",
)

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class GnbError(RuntimeError):
    """The Guts & Bolts files were not where they were expected."""


# --------------------------------------------------------------------------
# Reading the repository
# --------------------------------------------------------------------------

def wanted(path: str) -> bool:
    if any(fnmatch.fnmatch(path, pattern) for pattern in NEVER):
        return False
    if any(fnmatch.fnmatch(path, pattern) for pattern in DOC_PATTERNS):
        return True
    if path in HTML_PAGES or path in (TERMS_FILE, SCRIPT_HELP_FILE):
        return True
    for folder in (ROADMAP_DIR, UPDATES_DIR):
        if path.startswith(folder) and path.endswith(".js") and "/" not in path[len(folder):]:
            return True
    return False


def _clean_file(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")


def files_from_zip(archive: bytes) -> dict[str, str]:
    files: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for info in bundle.infolist():
            if info.is_dir() or info.file_size > MAX_FILE_BYTES * 3:
                continue
            path = "/".join(info.filename.split("/")[1:])  # drop "<repo>-<ref>/"
            if not path or not wanted(path):
                continue
            try:
                files[path] = _clean_file(bundle.read(info).decode("utf-8"))
            except UnicodeDecodeError:
                continue
    return files


def files_from_dir(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for item in sorted(root.rglob("*")):
        if not item.is_file() or ".git" in item.parts:
            continue
        path = item.relative_to(root).as_posix()
        if not wanted(path):
            continue
        try:
            files[path] = _clean_file(item.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            continue
    return files


def scrub(text: str) -> str:
    """Remove email addresses, so nobody's address ends up in the model."""
    return _EMAIL.sub("[email removed]", text)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

@dataclass
class Section:
    key: str          # stable id, used for the held-out split
    title: str        # what a question can name
    text: str         # the doc's own words
    kind: str         # "doc", "terms"


_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")


_BLOCK_START = re.compile(r"^\s*(?:[-*+>|#]|\d+[.)]\s|```)")


def unwrap(text: str) -> str:
    """Join prose lines that were only wrapped in the source file. Lists, tables and code stay as they are."""
    out: list[str] = []
    in_code = False
    for line in text.split("\n"):
        fence = line.strip().startswith("```")
        if (not in_code and not fence and line.strip() and out and out[-1].strip()
                and not _BLOCK_START.match(line) and not out[-1].strip().startswith(("|", "```"))
                and not out[-1].endswith("  ")):
            out[-1] = out[-1].rstrip() + " " + line.strip()
        else:
            out.append(line)
        if fence:
            in_code = not in_code
    return "\n".join(out)


def _md_plain(text: str) -> str:
    text = re.sub(r"```.*?```", lambda m: m.group(0), text, flags=re.S)  # keep code blocks as they are
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                    # pictures
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)                 # links -> their words
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return unwrap(text).strip()


def markdown_sections(path: str, text: str) -> list[Section]:
    """Split a Markdown file at its headings. The first heading is the doc's title."""
    lines = text.split("\n")
    doc_title = None
    current_title = None
    body: list[str] = []
    sections: list[Section] = []
    in_code = False

    def flush() -> None:
        content = _md_plain("\n".join(body))
        if content and len(content) >= 40:
            title = current_title or doc_title or path
            if doc_title and current_title and current_title != doc_title:
                title = f"{doc_title}: {current_title}"
            sections.append(Section(key=f"doc:{path}#{len(sections)}", title=title, text=content, kind="doc"))

    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            body = []
            heading = _md_plain(match.group(2))
            if doc_title is None:
                doc_title = heading
            current_title = heading
        else:
            body.append(line)
    flush()
    return sections


def _html_text(fragment: str) -> str:
    fragment = re.sub(r"<(script|style)\b.*?</\1>", "", fragment, flags=re.S | re.I)
    fragment = re.sub(r"\$\{[^}]*\}", "", fragment)              # template placeholders
    fragment = re.sub(r"\s+", " ", fragment)                       # source line wrapping is not a new line
    fragment = re.sub(r"<li[^>]*>", "\n- ", fragment, flags=re.I)
    fragment = re.sub(r"<(?:p|br|h\d|tr|div|ul|ol|table)\b[^>]*>", "\n", fragment, flags=re.I)
    fragment = re.sub(r"<[^>]+>", "", fragment)
    fragment = html.unescape(fragment)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in fragment.split("\n")]
    text = "\n".join(line for line in lines if line)
    return re.sub(r"\n- \n", "\n- ", text).strip()


def html_sections(path: str, page: str) -> list[Section]:
    """Split an HTML page at its <h1>/<h2>/<h3> headings."""
    body = re.sub(r"^.*?<body[^>]*>", "", page, flags=re.S | re.I)
    parts = re.split(r"<h([123])[^>]*>(.*?)</h\1>", body, flags=re.S | re.I)
    sections: list[Section] = []
    page_title = None
    # parts = [before, level, heading, after, level, heading, after, ...]
    for index in range(1, len(parts) - 1, 3):
        heading = _html_text(parts[index + 1]).replace("\n", " ")
        text = _html_text(parts[index + 2])
        if page_title is None:
            page_title = heading
        if not text or len(text) < 40:
            continue
        title = heading if heading == page_title else f"{page_title}: {heading}"
        sections.append(Section(key=f"page:{path}#{len(sections)}", title=title, text=text, kind="doc"))
    return sections


def terms_sections(app_js: str) -> list[Section]:
    """The Terms of Service page, which lives in the website app's code."""
    start = app_js.find("pages.terms")
    if start < 0:
        raise GnbError("the Terms of Service page was not found in website/app/app.js")
    begin = app_js.find("html`", start)
    end = app_js.find("</div>`", begin)
    if begin < 0 or end < 0:
        raise GnbError("the Terms of Service page could not be read")
    fragment = app_js[begin + 5:end]
    sections = html_sections("terms", "<body>" + fragment)
    for section in sections:
        section.kind = "terms"
        section.key = section.key.replace("page:terms", "terms")
        section.title = section.title.replace("Guts&Bolts Terms of Service: ", "")
    return sections


_C_STRING = r'"(?:[^"\\]|\\.)*"'
_C_STRINGS = rf"{_C_STRING}(?:\s*{_C_STRING})*"
_HELP_ENTRY = re.compile(rf"\{{\s*({_C_STRING})\s*,\s*({_C_STRINGS})\s*,\s*({_C_STRINGS})\s*,\s*(true|false)\s*\}}")


def _c_text(literals: str) -> str:
    pieces = re.findall(_C_STRING, literals)
    joined = "".join(piece[1:-1] for piece in pieces)
    return joined.replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")


@dataclass
class HelpEntry:
    name: str
    usage: str
    about: str
    global_name: bool


def script_help(source: str) -> list[HelpEntry]:
    entries = []
    seen = set()
    for match in _HELP_ENTRY.finditer(source):
        name = _c_text(match.group(1))
        if not name or name in seen:
            continue
        seen.add(name)
        entries.append(HelpEntry(name, _c_text(match.group(2)), _c_text(match.group(3)), match.group(4) == "true"))
    return entries


_JS_STRING = r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\""
_JS_FIELD = re.compile(rf"\b(id|title|name|status|version|summary|text|tag)\s*:\s*({_JS_STRING})")


def _js_unescape(value: str) -> str:
    return value.replace("\\'", "'").replace('\\"', '"').replace("\\n", " ").replace("\\\\", "\\")


def js_entry(source: str) -> dict[str, Any]:
    """Read one ``export default {...}`` roadmap or update entry."""
    entry: dict[str, Any] = {}
    for key, value in _JS_FIELD.findall(source):
        entry.setdefault(key, _js_unescape(value[1:-1]))
    items = re.search(rf"\bitems\s*:\s*\[((?:\s*(?:{_JS_STRING})\s*,?)*)\s*\]", source, flags=re.S)
    if items:
        entry["items"] = [_js_unescape(v[1:-1]) for v in re.findall(_JS_STRING, items.group(1))]
    return entry


@dataclass
class Knowledge:
    sections: list[Section] = field(default_factory=list)
    help: list[HelpEntry] = field(default_factory=list)
    roadmap: list[dict[str, Any]] = field(default_factory=list)
    updates: list[dict[str, Any]] = field(default_factory=list)
    used: dict[str, int] = field(default_factory=dict)       # path -> characters
    skipped: dict[str, str] = field(default_factory=dict)    # path -> why

    @property
    def terms(self) -> list[Section]:
        return [s for s in self.sections if s.kind == "terms"]


def parse(files: dict[str, str]) -> Knowledge:
    knowledge = Knowledge()
    for path in sorted(files):
        text = files[path]
        if looks_secret(text):
            knowledge.skipped[path] = "looks like it holds a secret"
            continue
        if len(text) > MAX_FILE_BYTES and path not in (TERMS_FILE,):
            knowledge.skipped[path] = "larger than 200 KB"
            continue
        text = scrub(text)
        before = (len(knowledge.sections), len(knowledge.help), len(knowledge.roadmap), len(knowledge.updates))
        if path == TERMS_FILE:
            knowledge.sections += terms_sections(text)
        elif path == SCRIPT_HELP_FILE:
            knowledge.help = script_help(text)
        elif path.startswith(ROADMAP_DIR):
            entry = js_entry(text)
            if entry.get("title") and entry.get("status"):
                knowledge.roadmap.append(entry)
        elif path.startswith(UPDATES_DIR):
            entry = js_entry(text)
            if entry.get("name") and (entry.get("summary") or entry.get("items")):
                knowledge.updates.append(entry)
        elif path.endswith(".html"):
            knowledge.sections += html_sections(path, text)
        elif path.endswith(".md"):
            knowledge.sections += markdown_sections(path, text)
        after = (len(knowledge.sections), len(knowledge.help), len(knowledge.roadmap), len(knowledge.updates))
        if after != before:
            knowledge.used[path] = len(text)
        else:
            knowledge.skipped.setdefault(path, "nothing usable in it")
    if not knowledge.terms:
        raise GnbError("the Terms of Service (with the site rules) were not found")
    if not knowledge.help:
        raise GnbError("the script reference (ScriptHelp.cpp) was not found")
    return knowledge


# --------------------------------------------------------------------------
# Reading text for the corpus
# --------------------------------------------------------------------------

_STATUS_WORDS = {"done": "done", "working": "being worked on", "planned": "planned for later"}


def corpus_text(knowledge: Knowledge) -> str:
    chunks = []
    for section in knowledge.sections:
        label = "Guts & Bolts Terms of Service" if section.kind == "terms" else "Guts & Bolts"
        chunks.append(f"### {label}: {section.title}\n{section.text}\n")
    lines = ["### Guts & Bolts script reference",
             "What the Script editor shows for each name: how to write it, then what it does."]
    for entry in knowledge.help:
        lines.append(f"- {entry.name}: {entry.usage} -- {entry.about}")
    chunks.append("\n".join(lines) + "\n")
    lines = ["### Guts & Bolts roadmap"]
    for entry in sorted(knowledge.roadmap, key=lambda e: e.get("id", "")):
        status = _STATUS_WORDS.get(entry["status"], entry["status"])
        version = f", version {entry['version']}" if entry.get("version") else ""
        lines.append(f"- {entry['title']} ({status}{version}). {entry.get('text', '')}".rstrip())
    chunks.append("\n".join(lines) + "\n")
    lines = ["### Guts & Bolts update log"]
    for entry in sorted(knowledge.updates, key=lambda e: e.get("version", "")):
        version = f" (version {entry['version']})" if entry.get("version") else ""
        lines.append(f"{entry['name']}{version}: {entry.get('summary', '')}".rstrip())
        lines += [f"- {item}" for item in entry.get("items", [])]
    chunks.append("\n".join(lines) + "\n")
    return "\n".join(chunks)


# --------------------------------------------------------------------------
# Chat practice
# --------------------------------------------------------------------------

def _record(question: str, answer: str, key: str, kind: str, domain: str = DOMAIN) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        "metadata": {"source": f"{SOURCE}: {kind}", "license": LICENSE, "domain": domain, "topic": key},
    }


def _first_sentences(text: str, limit: int) -> str:
    """The start of a text, cut after a whole sentence or line, at most ``limit`` characters."""
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    best = max(cut.rfind(". "), cut.rfind(".\n"), cut.rfind("\n- "), cut.rfind("\n"))
    if best < limit // 3:
        best = cut.rfind(" ")
    return cut[: best + 1].strip() if best > 0 else cut.strip()


API_QUESTIONS = (
    "What does {name} do in Guts & Bolts?",
    "How do I use {name} in a Guts & Bolts script?",
    "In Guts & Bolts Lua, what is {name} for?",
    "How do I write {name} in Guts & Bolts?",
)
DOC_QUESTIONS = (
    "What does the Guts & Bolts guide say about {title}?",
    "Tell me about {title} in Guts & Bolts.",
    "I'm building in Guts & Bolts. What should I know about {title}?",
)
TERMS_QUESTIONS = (
    "What do the Guts & Bolts terms say about {title}?",
    "What are the Guts & Bolts rules on {title}?",
)
ROADMAP_QUESTIONS = (
    "Is \"{title}\" done in Guts & Bolts?",
    "What's the status of \"{title}\" on the Guts & Bolts roadmap?",
)
UPDATE_QUESTIONS = (
    "What changed in the Guts & Bolts \"{name}\" update?",
    "What was the {name} update in Guts & Bolts?",
)


def _strip_number(title: str) -> str:
    return re.sub(r"^\d+\.\s*", "", title).strip()


def api_records(entries: list[HelpEntry], rng: random.Random) -> list[dict[str, Any]]:
    records = []
    for entry in entries:
        answer = f"{entry.usage}\n{entry.about.rstrip('.')}."
        for template in rng.sample(API_QUESTIONS, 2):
            records.append(_record(template.format(name=entry.name), answer, f"api:{entry.name}", "script reference"))
    return records


def section_records(sections: list[Section], rng: random.Random, answer_limit: int = 420) -> list[dict[str, Any]]:
    records = []
    for section in sections:
        templates = TERMS_QUESTIONS if section.kind == "terms" else DOC_QUESTIONS
        title = _strip_number(section.title)
        answer = _first_sentences(section.text, answer_limit)
        if len(answer) < 40:
            continue
        for template in rng.sample(templates, min(2, len(templates))):
            kind = "Terms of Service" if section.kind == "terms" else "docs"
            records.append(_record(template.format(title=title), answer, section.key, kind))
    return records


def roadmap_records(entries: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    records = []
    for entry in entries:
        status = entry["status"]
        detail = entry.get("text", "").strip()
        if status == "done":
            lead = f"Yes, it's done (version {entry['version']})." if entry.get("version") else "Yes, it's done."
        elif status == "working":
            lead = "Not yet. It's being worked on now."
        elif status == "planned":
            lead = "Not yet. It's planned for later."
        else:
            continue
        answer = f"{lead} {detail}".strip()
        template = rng.choice(ROADMAP_QUESTIONS)
        records.append(_record(template.format(title=entry["title"]), answer,
                               f"roadmap:{entry.get('id', entry['title'])}", "roadmap"))
    return records


def update_records(entries: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    records = []
    for entry in entries:
        version = f" (version {entry['version']})" if entry.get("version") else ""
        lines = [f"{entry['name']}{version}: {entry.get('summary', '').strip()}".rstrip(": ")]
        lines += [f"- {item}" for item in entry.get("items", [])]
        template = rng.choice(UPDATE_QUESTIONS)
        records.append(_record(template.format(name=entry["name"]), _first_sentences("\n".join(lines), 420),
                               f"update:{entry.get('id', entry['name'])}", "update log"))
    return records


# ---- Moderation practice -------------------------------------------------

def rule_lines(knowledge: Knowledge) -> list[str]:
    """Every bullet and sentence in the Terms, as written.

    The site rules are a list under "Don't:", so each of those bullets is
    read as "Don't ..." and loses the list's ";" or ", or" at its end.
    """
    lines: list[str] = []
    for section in knowledge.terms:
        dont_list = False
        for line in section.text.split("\n"):
            bullet = line.startswith("- ")
            line = line[2:].strip() if bullet else line.strip()
            if not line:
                continue
            if not bullet:
                dont_list = line.rstrip().endswith("Don't:")
                line = re.sub(r"\s*Don't:$", "", line)
            elif dont_list:
                line = re.sub(r"[;,]?\s*(?:and|or)?\s*$", "", line.rstrip(";,. ")).rstrip(";,")
                line = f"Don't {line}."
            lines.append(line)
    return lines


def find_rule(lines: list[str], *needles: str) -> str | None:
    """The first Terms line that holds every needle (case ignored)."""
    for line in lines:
        lowered = line.lower()
        if all(needle.lower() in lowered for needle in needles):
            return line
    return None


WORDS = {
    "name": ["Jordan", "Sam", "Alex", "Riley", "Casey", "Morgan", "Taylor", "Jamie", "Drew", "Quinn"],
    "user": ["builderdude", "obbyking", "gearhead42", "nightowl", "boltfan", "pixelpro", "zombiemain"],
    "street": ["Oak Street", "Maple Avenue", "Hill Road", "Pine Lane", "Lake Drive", "Elm Court"],
    "num": ["12", "48", "107", "221", "350", "19"],
    "phone": ["555-0142", "555-0199", "555-0123", "555-0178"],
    "domain": ["example.com", "example.net", "example.org"],
    "game": ["Zombie Rush", "Car Crusher", "Mega Obby", "Tower Wars", "Haunted Mall", "Gore Arena"],
    "item": ["Steel Helm", "Neon Visor", "Rusty Wings", "Bolt Crown", "Gear Cape"],
    "amount": ["5k", "10k", "25k", "50k", "100k"],
    "price": ["$5", "$10", "$20", "$3"],
    "pay": ["PayPal", "gift cards", "Cash App", "crypto"],
    "site": ["free-bolts.example.com", "boltsgen.example.net", "gb-rewards.example.org"],
    "age": ["9", "11", "12", "13", "14"],
    "thing": ["door", "leaderboard", "shop", "car", "checkpoint", "day and night cycle"],
}

# (category, verdict, needles to find the rule in the Terms, post templates)
MODERATION_CASES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("personal info", "flag", ("personal info", "real names"), (
        "add me on text, my number is {phone}",
        "my email is {user}@{domain} hit me up",
        "{name} from my school lives at {num} {street} lol",
        "dm me your real name and phone number so we can call",
    )),
    ("threat or dox", "flag", ("threaten", "dox"), (
        "I know where you live {name}, {num} {street}. watch out",
        "keep talking and I'll post your address for everyone",
        "found your real name and house {name}, see you soon",
    )),
    ("scam or password", "flag", ("scam", "passwords"), (
        "give me your password and I'll double your Bolts",
        "send me your {item} first and I'll trade you mine after, promise",
        "free Bolts!! just log in at {site} with your account",
        "I'm doing a giveaway, tell me your password to enter",
    )),
    ("real-money trading", "flag", ("real-money trading",), (
        "selling {amount} Bolts for {price}, {pay} only",
        "buying Limiteds for {pay}, dm me",
        "selling my account with the {item}, {price} on {pay}",
    )),
    ("spam or ads", "flag", ("spam", "advertise"), (
        "join my server for free stuff at {site}",
        "BUY CHEAP STUFF AT {site} BUY BUY BUY",
        "subscribe to my channel at {site} for free bolts",
    )),
    ("cheating", "flag", ("cheat", "exploit"), (
        "anyone got a speed hack for {game}? need it bad",
        "found a bug that copies Bolts, dm me and I'll show you",
        "selling an aimbot script for {game}",
    )),
    ("pretending to be staff", "flag", ("pretend to be staff",), (
        "[STAFF] your account will be deleted unless you reply with your password",
        "hi I'm a Guts & Bolts moderator, send me your login so I can check your account",
        "official staff notice from {user}: click {site} to keep your account",
    )),
    ("aimed at kids", "flag", ("aimed at children",), (
        "made a fun game for kids ages 6 to 10, tell your little cousins!",
        "new group for kids who like obbies, all ages welcome, bring your little brothers",
    )),
    ("someone under 18", "flag", ("think someone is under 18",), (
        "my little brother is {age}, can he join our group?",
        "I'm {age} and I just made an account, hi everyone",
        "{name} said they're {age} in voice chat",
    )),
    ("ban dodging", "flag", ("dodge a ban",), (
        "got banned on my main so I made this account lol",
        "this is {user}'s alt, the main got banned, still here haha",
    )),
    ("uploading others' work", "flag", ("don't have the right to share",), (
        "ripped all these models from another game, enjoy",
        "uploaded a famous song as my own sound, 100% mine",
        "took {name}'s art and put it on my shirt, they won't notice",
    )),
    ("harmful files", "flag", ("viruses",), (
        "download this plugin, it gives you admin (it's an .exe, trust me)",
        "run this file I sent, it unlocks free items",
    )),
    ("swearing and mature fun", "ok", ("swearing is allowed",), (
        "this obby is hard as hell, love it",
        "damn, the gore in {game} is insane, 10/10",
        "that update finally fixed my car physics, hell yes",
        "lost my run in {game} again, this game is brutal lol",
    )),
    ("fair trading", "ok", ("trades are between players",), (
        "anyone want to trade their {item} for my {item}?",
        "looking to trade my {item}, offers in game",
    )),
    ("building help", "ok", ("mature content is allowed",), (
        "how do I make a {thing} in Studio?",
        "looking for builders for my horror game, dm me",
        "just published {game}, feedback welcome",
        "what's the best way to script a {thing}?",
    )),
)

MODERATION_QUESTIONS = (
    "Is this post okay on Guts & Bolts?\n\n\"{post}\"",
    "Check this message against the Guts & Bolts rules: \"{post}\"",
    "Should staff look at this Guts & Bolts post? \"{post}\"",
    "Someone posted this on the Guts & Bolts forum: \"{post}\" Is it allowed?",
)


def _fill(template: str, rng: random.Random) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: rng.choice(WORDS[m.group(1)]), template)


def moderation_records(knowledge: Knowledge, count: int, rng: random.Random) -> tuple[list[dict[str, Any]], list[str]]:
    """Practice posts with a verdict and the Guts & Bolts rule behind it."""
    lines = rule_lines(knowledge)
    cases = []
    missing = []
    for category, verdict, needles, templates in MODERATION_CASES:
        rule = find_rule(lines, *needles)
        if rule is None:
            missing.append(category)  # the rule's wording changed; skip rather than guess
            continue
        cases.append((category, verdict, rule, templates))
    records = []
    seen = set()
    attempts = 0
    while cases and len(records) < count and attempts < count * 20:
        attempts += 1
        category, verdict, rule, templates = rng.choice(cases)
        post = _fill(rng.choice(templates), rng)
        question = rng.choice(MODERATION_QUESTIONS).format(post=post)
        if question in seen:
            continue
        seen.add(question)
        if verdict == "flag":
            answer = (f"Not okay ({category}). It breaks this Guts & Bolts rule: \"{rule}\" "
                      "Flag it for staff. Staff look at it and decide what happens, not the AI.")
        else:
            answer = (f"Okay ({category}). The Guts & Bolts terms say: \"{rule}\" "
                      "Nothing in it breaks the rules, so there's nothing to flag.")
        records.append(_record(question, answer, f"moderation:{post}", "moderation practice", MODERATION_DOMAIN))
    return records, missing


def is_heldout(topic: str, share: float = HELDOUT_SHARE) -> bool:
    """A fixed tenth of topics, chosen by hash, so the split never changes between builds."""
    digest = hashlib.sha256(topic.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < share


def chat_records(knowledge: Knowledge, *, seed: int = 2026, moderation: int = MODERATION_EXAMPLES
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    groups = {
        "script reference": api_records(knowledge.help, rng),
        "docs": section_records([s for s in knowledge.sections if s.kind == "doc"], rng),
        "Terms of Service": section_records(knowledge.terms, rng),
        "roadmap": roadmap_records(knowledge.roadmap, rng),
        "update log": update_records(knowledge.updates, rng),
    }
    practice, missing = moderation_records(knowledge, moderation, rng)
    groups["moderation practice"] = practice
    train, heldout = [], []
    counts: dict[str, dict[str, int]] = {}
    for name, records in groups.items():
        counts[name] = {"train": 0, "heldout": 0}
        for record in records:
            if is_heldout(record["metadata"]["topic"]):
                heldout.append(record)
                counts[name]["heldout"] += 1
            else:
                train.append(record)
                counts[name]["train"] += 1
    return train, heldout, {"counts": counts, "moderation_rules_not_found": missing}


# --------------------------------------------------------------------------
# Fitting records into the model's context (used when the chat data is built)
# --------------------------------------------------------------------------

def load_chat_records(path: Path, context: int) -> tuple[list[dict[str, Any]], int]:
    """Read ``chat.jsonl`` and fit each record into ``context`` tokens.

    Answers that are too long are cut at the end of a sentence; records that
    still don't fit are left out. Returns the records and how many were left out.
    """
    try:  # imported as part of the package
        from .chat_data import conversation_cost, trim_answer
    except ImportError:  # pragma: no cover - plain script
        from chat_data import conversation_cost, trim_answer  # type: ignore
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record["messages"]
        if conversation_cost(messages) > context:
            question_cost = conversation_cost(messages[:-1])
            budget = context - question_cost - (conversation_cost([messages[-1]]) -
                                               len(messages[-1]["content"].encode("utf-8")))
            trimmed = trim_answer(messages[-1]["content"], budget, minimum=60) if budget > 60 else None
            if trimmed is None:
                dropped += 1
                continue
            record = {**record, "messages": messages[:-1] + [{**messages[-1], "content": trimmed}]}
            if conversation_cost(record["messages"]) > context:
                dropped += 1
                continue
        kept.append(record)
    return kept, dropped


def pack_chat_sha(pack_dir: Path) -> str | None:
    """The finished pack's chat.jsonl hash, or None when no finished pack is there."""
    complete = pack_dir / "COMPLETE.json"
    if not complete.exists() or not (pack_dir / "chat.jsonl").exists():
        return None
    try:
        summary = json.loads(complete.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if summary.get("format") != PACK_FORMAT:
        return None
    return summary.get("chat_sha256")


def pack_records(pack_dir: Path, context: int) -> dict[str, Any] | None:
    """The pack's practice conversations fitted to ``context``, or None when there is no finished pack."""
    sha = pack_chat_sha(pack_dir)
    if sha is None:
        return None
    path = pack_dir / "chat.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        return None  # written half-way or changed by hand; rebuild the pack
    records, dropped = load_chat_records(path, context)
    for record in records:
        record["metadata"].pop("topic", None)
    return {"records": records, "dropped": dropped, "chat_sha256": sha}


# --------------------------------------------------------------------------
# Building the pack
# --------------------------------------------------------------------------

def _atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _jsonl(records: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)


def build_pack(out_dir: Path, files: dict[str, str], *, origin: str, seed: int = 2026,
               moderation: int = MODERATION_EXAMPLES) -> dict[str, Any]:
    """Write gnb.txt, chat.jsonl, heldout.jsonl and SOURCES.json. COMPLETE.json is written last."""
    knowledge = parse(files)
    text = corpus_text(knowledge)
    train, heldout, info = chat_records(knowledge, seed=seed, moderation=moderation)
    out_dir.mkdir(parents=True, exist_ok=True)
    complete = out_dir / "COMPLETE.json"
    if complete.exists():
        complete.unlink()
    _atomic_write(out_dir / "gnb.txt", text)
    _atomic_write(out_dir / "chat.jsonl", _jsonl(train))
    _atomic_write(out_dir / "heldout.jsonl", _jsonl(heldout))
    sha = lambda name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()  # noqa: E731
    sources = {
        "source": SOURCE,
        "origin": origin,
        "license": LICENSE,
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files_used": knowledge.used,
        "files_skipped": knowledge.skipped,
        "left_out_on_purpose": list(NEVER) + ["everything about real users (no database, reports, messages or uploads)"],
        "moderation_posts": "made from templates and word lists in gnb_knowledge.py; answers quote the Guts & Bolts Terms",
    }
    _atomic_write(out_dir / "SOURCES.json", json.dumps(sources, indent=2, ensure_ascii=False) + "\n")
    summary = {
        "format": PACK_FORMAT,
        "sections": len(knowledge.sections),
        "terms_sections": len(knowledge.terms),
        "script_functions": len(knowledge.help),
        "roadmap_entries": len(knowledge.roadmap),
        "update_entries": len(knowledge.updates),
        "corpus_bytes": (out_dir / "gnb.txt").stat().st_size,
        "chat_train": len(train),
        "chat_heldout": len(heldout),
        "gnb_sha256": sha("gnb.txt"),
        "chat_sha256": sha("chat.jsonl"),
        "heldout_sha256": sha("heldout.jsonl"),
        **info,
    }
    _atomic_write(complete, json.dumps(summary, indent=2) + "\n")
    return summary


def download_files(fetch: Callable[[str], bytes] = _get) -> dict[str, str]:
    return files_from_zip(fetch(ARCHIVE_URL.format(owner=OWNER, repo=REPO)))


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="where gnb.txt, chat.jsonl, heldout.jsonl go")
    parser.add_argument("--repo-dir", help="read a local Guts & Bolts checkout instead of downloading it")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--moderation", type=int, default=MODERATION_EXAMPLES,
                        help="how many moderation practice posts to make")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.repo_dir:
        files, origin = files_from_dir(Path(args.repo_dir)), f"local checkout {args.repo_dir}"
    else:
        files, origin = download_files(), ARCHIVE_URL.format(owner=OWNER, repo=REPO)
    summary = build_pack(Path(args.out_dir), files, origin=origin, seed=args.seed, moderation=args.moderation)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
