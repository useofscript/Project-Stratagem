"""Download openly licensed web text (FineWeb-Edu) and turn it into training text.

FineWeb-Edu is educational web pages picked out of Common Crawl by Hugging
Face: about 1.3 trillion words, released under the Open Data Commons
Attribution License (ODC-By) v1.0, and also subject to Common Crawl's terms of
use. This module uses its 10-billion-token random sample (``sample/10BT``),
which comes as fourteen files of about 2 GB.

``fetch`` works one file at a time, so it never needs much disk:

1. Read the dataset card's licence. If it is not ODC-By, stop.
2. Download the next file (resumable), check its SHA-256 against the one the
   site lists, and read its pages with ``pyarrow`` (the only extra package,
   needed because the files are Parquet).
3. Keep each page that passes the checks: educational score at least 3 of 5,
   long enough, not an exact copy of a page kept before, and no report-card
   question in it (so report card scores stay honest).
4. Append the kept pages to the output text file, record what was kept in
   ``<output>.sources.json``, and delete the downloaded file.

It stops when the output reaches ``--target-mb``, the time limit is reached,
or free disk space runs low. Running it again carries on with the next file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator

LICENSE = "ODC-By 1.0 (Open Data Commons Attribution License), also subject to Common Crawl's terms of use"
CARD_LICENSE = "odc-by"
DATASET = "HuggingFaceFW/fineweb-edu"
SAMPLE = "sample/10BT"
API = "https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu"
FILES = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"
USER_AGENT = "stratagem-dataset-fetch/1.0"
ATTRIBUTION = ("FineWeb-Edu by Hugging Face (https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), "
               "ODC-By 1.0; built from Common Crawl")

MIN_SCORE = 3
MIN_WORDS = 50
MAX_CHARS = 200_000
MIN_FREE_GB = 30.0
KEY_BYTES = 12

_WORD = re.compile(r"\w+")
_BLANK_RUNS = re.compile(r"\n{3,}")
_TRAILING_SPACE = re.compile(r"[ \t]+\n")


# --- What is kept -----------------------------------------------------------

def clean(text: str) -> str:
    """Tidy one page: no trailing spaces, at most one blank line in a row."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _TRAILING_SPACE.sub("\n", text)
    return _BLANK_RUNS.sub("\n\n", text).strip()


def page_key(words: list[str]) -> bytes:
    """Same words in the same order (ignoring case and punctuation) = same page."""
    return hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=KEY_BYTES).digest()


class QuestionFilter:
    """Finds report-card questions in a page, fast enough for millions of pages.

    A page leaks a question when any run of ``n`` words of the question and
    its answer appears in it, the same rule as ``report_card.LeakFinder``.
    Each run is indexed by its longest word, so most pages are ruled out with
    one set intersection, and only pages holding every word of some run are
    checked word by word.
    """

    def __init__(self, questions: list[dict[str, Any]], n: int | None = None) -> None:
        from .report_card import LEAK_NGRAM, LeakFinder, question_text

        self.finder = LeakFinder(questions, n or LEAK_NGRAM)
        self.by_anchor: dict[str, list[frozenset[str]]] = {}
        for item in questions:
            words = _WORD.findall(question_text(item).casefold())
            size = min(self.finder.n, len(words))
            for start in range(len(words) - size + 1):
                run = words[start:start + size]
                anchor = max(run, key=len)
                self.by_anchor.setdefault(anchor, []).append(frozenset(run))
        self.anchors = frozenset(self.by_anchor)

    def leaks(self, words: list[str]) -> bool:
        present = set(words)
        hits = self.anchors & present
        if not hits:
            return False
        if not any(run <= present for anchor in hits for run in self.by_anchor[anchor]):
            return False
        return bool(self.finder.find_in_words(words))


def keep_pages(rows: Iterable[tuple[str, int | None]], seen: set[bytes], questions: QuestionFilter | None,
               counts: dict[str, int], min_score: int = MIN_SCORE) -> Iterator[str]:
    """Pages from ``(text, educational score)`` rows that pass every check."""
    for text, score in rows:
        counts["read"] = counts.get("read", 0) + 1
        if not isinstance(text, str):
            counts["empty"] = counts.get("empty", 0) + 1
            continue
        if score is not None and score < min_score:
            counts["low_score"] = counts.get("low_score", 0) + 1
            continue
        if len(text) > MAX_CHARS:
            counts["too_long"] = counts.get("too_long", 0) + 1
            continue
        text = clean(text)
        words = _WORD.findall(text.casefold())
        if len(words) < MIN_WORDS:
            counts["too_short"] = counts.get("too_short", 0) + 1
            continue
        key = page_key(words)
        if key in seen:
            counts["duplicate"] = counts.get("duplicate", 0) + 1
            continue
        if questions is not None and questions.leaks(words):
            counts["report_card"] = counts.get("report_card", 0) + 1
            continue
        seen.add(key)
        counts["kept"] = counts.get("kept", 0) + 1
        yield text


def parquet_rows(path: Path, batch_rows: int = 2048) -> Iterator[tuple[str, int | None]]:
    """(text, int_score) of every page in one Parquet file."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the PC
        raise SystemExit("Reading FineWeb-Edu needs the pyarrow package: python -m pip install pyarrow") from exc
    reader = pq.ParquetFile(path)
    names = set(reader.schema_arrow.names)
    if "text" not in names:
        raise ValueError(f"{path.name} has no text column")
    columns = ["text"] + (["int_score"] if "int_score" in names else [])
    for batch in reader.iter_batches(batch_size=batch_rows, columns=columns):
        texts = batch.column("text").to_pylist()
        scores = batch.column("int_score").to_pylist() if "int_score" in columns else [None] * len(texts)
        yield from zip(texts, scores)


# --- Downloading --------------------------------------------------------------

def _get_json(url: str, timeout: float = 60) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def card_licence(info: dict[str, Any]) -> list[str]:
    value = (info.get("cardData") or {}).get("license")
    if isinstance(value, str):
        return [value.lower()]
    if isinstance(value, list):
        return [str(item).lower() for item in value]
    return []


def check_licence(info: dict[str, Any]) -> None:
    found = card_licence(info)
    if found != [CARD_LICENSE]:
        raise SystemExit(f"FineWeb-Edu's dataset card says its licence is {found or 'missing'}, not "
                         f"{CARD_LICENSE}. Nothing was downloaded; check the licence before using it.")


def list_files(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The sample's Parquet files, in order, with size and SHA-256."""
    files = []
    for entry in entries:
        path = entry.get("path", "")
        if entry.get("type") != "file" or not path.endswith(".parquet"):
            continue
        lfs = entry.get("lfs") or {}
        files.append({"path": path, "size": int(lfs.get("size") or entry.get("size") or 0),
                      "sha256": lfs.get("oid")})
    return sorted(files, key=lambda item: item["path"])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(entry: dict[str, Any], folder: Path, log=print) -> Path:
    """Download one file into ``folder``, carrying on a part-done download, and check it."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / Path(entry["path"]).name
    if target.is_file() and (not entry.get("sha256") or file_sha256(target) == entry["sha256"]):
        return target
    partial = target.with_name(target.name + ".partial")
    for attempt in range(5):
        start = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if start:
            headers["Range"] = f"bytes={start}-"
        request = urllib.request.Request(FILES + entry["path"], headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if start and response.status != 206:
                    start = 0  # the server sent the whole file again
                with partial.open("ab" if start else "wb") as sink:
                    shutil.copyfileobj(response, sink, 1 << 20)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            log(f"download of {entry['path']} broke off ({exc}); trying again ({attempt + 1}/5)")
            time.sleep(min(60, 5 * 2 ** attempt))
    else:
        raise SystemExit(f"could not download {entry['path']}")
    if entry.get("sha256") and file_sha256(partial) != entry["sha256"]:
        partial.unlink()
        raise SystemExit(f"{entry['path']} did not match its SHA-256; deleted it, run again to retry")
    os.replace(partial, target)
    return target


# --- The whole job --------------------------------------------------------------

def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def load_report(output: Path) -> dict[str, Any]:
    path = output.with_name(output.name + ".sources.json")
    if path.is_file() and output.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"dataset": DATASET, "sample": SAMPLE, "license": LICENSE, "attribution": ATTRIBUTION,
            "files": [], "pages": 0, "bytes": 0}


def save_report(output: Path, report: dict[str, Any]) -> None:
    path = output.with_name(output.name + ".sources.json")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def keys_path(output: Path) -> Path:
    return output.with_name(output.name + ".keys")


def seen_keys(output: Path) -> set[bytes]:
    """Page keys of everything already in the output (kept in ``<output>.keys``),
    so a re-run doesn't add a page twice."""
    path = keys_path(output)
    if not (output.is_file() and path.is_file()):
        return set()
    data = path.read_bytes()
    return {data[i:i + KEY_BYTES] for i in range(0, len(data) - KEY_BYTES + 1, KEY_BYTES)}


def add_pages(output: Path, pages: Iterable[str]) -> tuple[int, int]:
    """Append pages to the output, one blank line apart (like the other
    corpus files), and their keys to ``<output>.keys``."""
    count = written = 0
    with output.open("a", encoding="utf-8", newline="\n") as sink, keys_path(output).open("ab") as keys:
        for page in pages:
            data = page + "\n\n"
            sink.write(data)
            keys.write(page_key(_WORD.findall(page.casefold())))
            count += 1
            written += len(data.encode("utf-8"))
    return count, written


def fetch(output: Path, cache: Path, target_mb: float, max_minutes: float | None = None,
          min_free_gb: float = MIN_FREE_GB, keep_downloads: bool = False, log=print,
          api: str = API) -> dict[str, Any]:
    started = time.monotonic()
    info = _get_json(api)
    check_licence(info)
    files = list_files(_get_json(f"{api}/tree/main/{SAMPLE}"))
    if not files:
        raise SystemExit(f"found no Parquet files in {DATASET} {SAMPLE}")
    from .report_card import load_card

    questions = QuestionFilter(load_card()[0])
    report = load_report(output)
    done = {item["path"] for item in report["files"]}
    seen = seen_keys(output)
    target = target_mb * 1e6
    for entry in files:
        if entry["path"] in done:
            continue
        if output.is_file() and output.stat().st_size >= target:
            log(f"web text is {output.stat().st_size / 1e6:,.0f} MB; target of {target_mb:,.0f} MB reached")
            break
        if max_minutes is not None and time.monotonic() - started > max_minutes * 60:
            log("time limit reached; run again to carry on")
            break
        need = min_free_gb + 2.5 * entry["size"] / 1e9
        if free_gb(cache) < need:
            log(f"only {free_gb(cache):.0f} GB free; stopping (needs {need:.0f} GB to carry on safely)")
            break
        log(f"downloading {entry['path']} ({entry['size'] / 1e9:.2f} GB)")
        local = download(entry, cache, log)
        counts: dict[str, int] = {}
        before = output.stat().st_size if output.is_file() else 0
        pages, written = add_pages(output, keep_pages(parquet_rows(local), seen, questions, counts))
        report["files"].append({"path": entry["path"], "sha256": entry["sha256"], "pages": pages,
                                "bytes": written, "counts": counts,
                                "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        report["pages"] += pages
        report["bytes"] = output.stat().st_size
        save_report(output, report)
        log(f"{entry['path']}: kept {pages:,} of {counts.get('read', 0):,} pages "
            f"({(output.stat().st_size - before) / 1e6:,.0f} MB); "
            f"left out {counts.get('duplicate', 0):,} copies, {counts.get('too_short', 0):,} short, "
            f"{counts.get('report_card', 0):,} with a report card question")
        if not keep_downloads:
            local.unlink()
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="text file the kept pages are added to")
    parser.add_argument("--cache", required=True, help="folder for the file being downloaded")
    parser.add_argument("--target-mb", type=float, default=5000, help="stop once the output is this big")
    parser.add_argument("--max-minutes", type=float, help="stop starting new files after this long")
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB,
                        help="leave at least this much disk free")
    parser.add_argument("--keep-downloads", action="store_true", help="keep the Parquet files")
    args = parser.parse_args(argv)
    report = fetch(Path(args.output), Path(args.cache), args.target_mb, args.max_minutes,
                   args.min_free_gb, args.keep_downloads)
    print(json.dumps({"pages": report["pages"], "bytes": report["bytes"], "files": len(report["files"])}))


if __name__ == "__main__":
    sys.exit(main())
