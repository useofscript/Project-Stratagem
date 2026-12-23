"""Download thousands of public-domain English books for pretraining.

Project Gutenberg publishes a catalog of every book it holds. This module
reads that catalog, picks English texts, and downloads them from Project
Gutenberg's mirrors (its robot policy asks bulk downloads to use mirrors),
falling back to the main site only when a mirror lacks a book. Every book:

- must be marked public domain in the USA: a file whose header says it is
  copyrighted is skipped;
- must be in English according to its own header;
- has Project Gutenberg's header, footer and license removed;
- is skipped if it repeats a book already kept, either the same title and
  author (another edition) or the same text at three sample points.

After the hand-picked books, non-fiction comes first: science, history,
maths, technology, philosophy, how-to and reference books, taken in turn
from each Library of Congress subject class so no one subject crowds out the
rest. Novels, poetry and plays follow.

Downloads are cached one file per book, so an interrupted run picks up where
it stopped. Uses only the Python standard library, so it runs as a script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

try:  # imported as part of the package
    from .public_corpus import BOOKS, LICENSE, SourceCheckError, strip_gutenberg
except ImportError:  # run as a plain script from its own folder
    from public_corpus import BOOKS, LICENSE, SourceCheckError, strip_gutenberg  # type: ignore

CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
MIRRORS = ("https://aleph.gutenberg.org", "https://gutenberg.pglaf.org")
MAIN_SITE = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
USER_AGENT = "Mozilla/5.0 (compatible; stratagem-corpus-fetcher/0.3)"
MIN_BOOK_CHARS = 20_000
_LANGUAGE = re.compile(r"^Language:\s*(.+)$", re.M)
# Library of Congress class letters, as Project Gutenberg's catalog lists them.
SUBJECT_CLASSES = {
    "A": "general works and reference", "B": "philosophy, psychology and religion",
    "C": "history: auxiliary sciences", "D": "world history", "E": "history of the Americas",
    "F": "history of the Americas", "G": "geography and anthropology", "H": "social sciences",
    "J": "political science", "K": "law", "L": "education", "M": "music", "N": "fine arts",
    "Q": "science and maths", "R": "medicine", "S": "agriculture", "T": "technology and how-to",
    "U": "military science", "V": "naval science", "Z": "libraries and bibliography",
}
_STORY_SUBJECTS = re.compile(r"\b(fiction|poetry|poems|drama|plays|juvenile|fairy tales|short stories)\b", re.I)
_COPYRIGHTED = re.compile(r"\bcopyrighted project gutenberg\b|\bthis is a copyrighted\b", re.I)


def mirror_paths(book_id: int) -> list[str]:
    """Paths of a book's plain-text files in Project Gutenberg's mirror layout."""
    digits = str(book_id)
    folder = "/".join(digits[:-1]) if len(digits) > 1 else "0"
    base = f"{folder}/{digits}/{digits}"
    return [f"{base}-0.txt", f"{base}.txt", f"{base}-8.txt"]


def candidate_urls(book_id: int) -> list[str]:
    urls = [f"{mirror}/{path}" for mirror in MIRRORS for path in mirror_paths(book_id)]
    urls.append(MAIN_SITE.format(id=book_id))
    return urls


def decode(raw: bytes, url: str) -> str:
    if url.endswith("-8.txt"):
        return raw.decode("latin-1")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse_catalog(text: str) -> list[dict]:
    """English text entries from pg_catalog.csv, in catalog order."""
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if row.get("Type") != "Text":
            continue
        languages = [part.strip() for part in (row.get("Language") or "").split(";")]
        if "en" not in languages:
            continue
        try:
            book_id = int(row["Text#"])
        except (KeyError, ValueError):
            continue
        rows.append({"id": book_id, "title": (row.get("Title") or "").strip(),
                     "author": (row.get("Authors") or "").strip(),
                     "subject": subject_class(row.get("LoCC") or "", row.get("Subjects") or "")})
    return rows


def subject_class(locc: str, subjects: str) -> str:
    """The non-fiction class letter of a catalog entry, or "" for stories and unclassified books."""
    if _STORY_SUBJECTS.search(subjects):
        return ""
    letters = [code.strip()[:1].upper() for code in locc.split(";") if code.strip()]
    if not letters or any(letter == "P" for letter in letters):
        return ""
    return letters[0] if letters[0] in SUBJECT_CLASSES else ""


def ordered_ids(catalog: list[dict]) -> list[dict]:
    """The hand-picked books, then non-fiction one subject at a time in turn, then the rest by number."""
    by_id = {entry["id"]: entry for entry in catalog}
    first = [by_id.get(book.gutenberg_id, {"id": book.gutenberg_id, "title": book.title, "author": book.author,
                                           "subject": ""})
             for book in BOOKS]
    chosen = {book.gutenberg_id for book in BOOKS}
    rest = sorted((entry for entry in catalog if entry["id"] not in chosen), key=lambda entry: entry["id"])
    queues: dict[str, list[dict]] = {}
    for entry in rest:
        if entry.get("subject"):
            queues.setdefault(entry["subject"], []).append(entry)
    nonfiction: list[dict] = []
    for depth in range(max((len(queue) for queue in queues.values()), default=0)):
        nonfiction.extend(queues[letter][depth] for letter in sorted(queues) if depth < len(queues[letter]))
    stories = [entry for entry in rest if not entry.get("subject")]
    return first + nonfiction + stories


def edition_key(title: str, author: str) -> str:
    title = re.sub(r"[^a-z0-9 ]+", " ", title.lower().split("\n")[0])
    title = re.sub(r"\b(?:the|a|an|volume|vol|part|edition|illustrated)\b", " ", title)
    author = re.sub(r"[^a-z ]+", " ", author.lower().split(";")[0])
    return " ".join(title.split()) + "|" + " ".join(author.split())


def fingerprints(text: str) -> list[str]:
    """Hashes of 50 words at the quarter, half and three-quarter points."""
    words = text.split()
    if len(words) < 400:
        return []
    marks = (len(words) // 4, len(words) // 2, 3 * len(words) // 4)
    return [hashlib.sha256(" ".join(words[m:m + 50]).lower().encode("utf-8")).hexdigest()[:16] for m in marks]


def check_book(raw: str) -> str:
    header = raw[:20000]
    if _COPYRIGHTED.search(header):
        raise SourceCheckError("marked as copyrighted")
    language = _LANGUAGE.search(header)
    if language and "english" not in language.group(1).casefold():
        raise SourceCheckError(f"not English ({language.group(1).strip()})")
    text = strip_gutenberg(raw)
    if len(text) < MIN_BOOK_CHARS:
        raise SourceCheckError("shorter than 20,000 characters")
    return text


def _is_certificate_error(exc: BaseException) -> bool:
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(exc)


def _curl_get(url: str, timeout: float) -> bytes:
    """Download with the system curl, which on Windows checks certificates
    against the Windows certificate store (as browsers do). Verification
    stays on; this only uses a different, system-provided trust store."""
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("certificate check failed and no system curl is available")
    result = subprocess.run(
        [curl, "--fail", "--location", "--silent", "--show-error", "--max-time", str(int(timeout)),
         "--user-agent", USER_AGENT, url],
        capture_output=True, check=False,
    )
    if result.returncode != 0:
        raise OSError(f"curl exit {result.returncode}: {result.stderr.decode('utf-8', 'replace').strip()[:200]}")
    return result.stdout


def _get(url: str, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https hosts
            return response.read()
    except Exception as exc:
        # Python ships its own idea of which certificates to trust. When it
        # can't verify a site that the system itself trusts, ask the system.
        if _is_certificate_error(exc):
            return _curl_get(url, timeout)
        raise


class Cache:
    """One cleaned text file per book plus an index of what was decided."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.books = root / "books"
        self.books.mkdir(parents=True, exist_ok=True)
        self.index_path = root / "index.jsonl"
        self.entries: dict[int, dict] = {}
        if self.index_path.exists():
            for line in self.index_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.entries[entry["id"]] = entry

    def record(self, entry: dict) -> None:
        self.entries[entry["id"]] = entry
        with self.index_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def kept(self) -> list[dict]:
        return sorted((e for e in self.entries.values() if e.get("status") == "kept"), key=lambda e: e["order"])


def fetch_books(cache_dir: Path, *, target_chars: int, max_minutes: float | None = None,
                fetch: Callable[[str], bytes] = _get, delay: float = 1.0,
                catalog_text: str | None = None, log: Callable[[str], None] = lambda message: None) -> dict:
    cache = Cache(cache_dir)
    if catalog_text is None:
        catalog_path = cache_dir / "pg_catalog.csv"
        if not catalog_path.exists() or time.time() - catalog_path.stat().st_mtime > 7 * 86400:
            catalog_path.write_bytes(fetch(CATALOG_URL))
        catalog_text = catalog_path.read_text(encoding="utf-8")
    plan = ordered_ids(parse_catalog(catalog_text))
    order = {entry["id"]: position for position, entry in enumerate(plan)}

    kept = cache.kept()
    total = sum(entry["characters"] for entry in kept)
    editions = {entry["edition"] for entry in kept}
    seen_prints = {fp for entry in kept for fp in entry.get("fingerprints", [])}
    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    stopped = "target reached"

    for entry in plan:
        if total >= target_chars:
            break
        if deadline and time.monotonic() >= deadline:
            stopped = "time limit reached"
            break
        book_id = entry["id"]
        if book_id in cache.entries:
            continue
        key = edition_key(entry["title"], entry["author"])
        base = {"id": book_id, "title": entry["title"], "author": entry["author"], "order": order[book_id],
                "subject": entry.get("subject", "")}
        if key in editions:
            cache.record({**base, "status": "skipped", "reason": "another edition already kept"})
            continue
        text, used, reasons = None, "", []
        for url in candidate_urls(book_id):
            try:
                raw = decode(fetch(url), url)
            except Exception as exc:  # missing on this mirror: try the next address
                reasons.append(f"{type(exc).__name__}")
                continue
            used = url
            try:
                text = check_book(raw)
            except SourceCheckError as exc:
                reasons.append(str(exc))
            break
        if delay:
            time.sleep(delay)
        if text is None:
            cache.record({**base, "status": "skipped", "reason": "; ".join(reasons) or "not found"})
            continue
        prints = fingerprints(text)
        if sum(fp in seen_prints for fp in prints) >= 2:
            cache.record({**base, "status": "skipped", "reason": "same text as a book already kept"})
            continue
        (cache.books / f"{book_id}.txt").write_text(text, encoding="utf-8", newline="\n")
        cache.record({**base, "status": "kept", "source": used, "license": LICENSE, "characters": len(text),
                      "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "edition": key,
                      "fingerprints": prints})
        editions.add(key)
        seen_prints.update(prints)
        total += len(text)
        kept_count = sum(1 for e in cache.entries.values() if e.get("status") == "kept")
        if kept_count % 50 == 0:
            log(f"{kept_count} books kept, {total / 1e6:,.0f} million characters")
    else:
        stopped = "catalog exhausted"
    kept = cache.kept()
    return {"books": len(kept), "characters": sum(e["characters"] for e in kept), "stopped": stopped,
            "subjects": subject_totals(kept, plan)}


def subject_totals(kept: list[dict], plan: list[dict] | None = None) -> dict:
    """Characters kept per subject, in millions; books cached before subjects were recorded are looked up."""
    lookup = {entry["id"]: entry.get("subject", "") for entry in plan or []}
    totals: dict[str, float] = {}
    for entry in kept:
        letter = entry.get("subject") or lookup.get(entry["id"], "")
        name = SUBJECT_CLASSES.get(letter, "stories and other books")
        totals[name] = totals.get(name, 0) + entry["characters"]
    return {name: round(chars / 1e6, 1) for name, chars in sorted(totals.items(), key=lambda item: -item[1])}


def build_books(cache_dir: Path, output: Path) -> dict:
    """Join every kept book into one corpus file, with a sources record."""
    cache = Cache(cache_dir)
    kept = cache.kept()
    if not kept:
        raise RuntimeError("No books in the cache yet; run the fetch step first.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for position, entry in enumerate(kept):
            if position:
                stream.write("\n\n")
            stream.write((cache.books / f"{entry['id']}.txt").read_text(encoding="utf-8").strip())
        stream.write("\n")
    os.replace(temporary, output)
    catalog_path = cache_dir / "pg_catalog.csv"
    lookup = ({entry["id"]: entry["subject"] for entry in parse_catalog(catalog_path.read_text(encoding="utf-8"))}
              if catalog_path.exists() else {})
    sources = [{**{key: entry[key] for key in ("id", "title", "author", "source", "license", "characters", "sha256")},
                "subject": SUBJECT_CLASSES.get(entry.get("subject") or lookup.get(entry["id"], ""), "")}
               for entry in kept]
    report = {"format_version": 1, "output": str(output), "books": len(kept), "bytes": output.stat().st_size,
              "sha256": _file_sha256(output), "sources": sources}
    output.with_suffix(output.suffix + ".sources.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_cmd = sub.add_parser("fetch", help="download books into the cache (resumable)")
    fetch_cmd.add_argument("--cache", required=True)
    fetch_cmd.add_argument("--target-mb", type=float, default=1500, help="stop once this many MB of text are kept")
    fetch_cmd.add_argument("--max-minutes", type=float, help="stop after this many minutes; run again to continue")
    fetch_cmd.add_argument("--delay", type=float, default=1.0)
    build_cmd = sub.add_parser("build", help="join the cached books into one file")
    build_cmd.add_argument("--cache", required=True)
    build_cmd.add_argument("--output", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "fetch":
        result = fetch_books(Path(args.cache), target_chars=int(args.target_mb * 1e6), max_minutes=args.max_minutes,
                             delay=args.delay, log=lambda message: print(message, flush=True))
    else:
        result = build_books(Path(args.cache), Path(args.output))
        result = {k: v for k, v in result.items() if k != "sources"}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
