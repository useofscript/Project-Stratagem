"""Find evaluation examples whose text also appears in training data.

A validation or benchmark score means little if the model saw the same text
while training. This check splits text into lowercase word n-grams (13 words
by default, a common size for this kind of check) and reports, for every
evaluation document, the share of its n-grams that also occur anywhere in the
training data. Documents shorter than ``n`` words are compared as whole
normalized texts instead.

Plain-text files are split into documents at blank lines. JSONL files are
read as conversation records with a ``messages`` array; all message text and
tool-call arguments are included. Nothing is fetched or uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Document:
    source: str
    location: str
    text: str


@dataclass(frozen=True)
class Finding:
    source: str
    location: str
    words: int
    ngrams: int
    matched_ngrams: int
    overlap: float
    exact_match: bool
    flagged: bool


def normalize_words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def _digest(words: Iterable[str]) -> bytes:
    return hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest()


def ngram_digests(words: list[str], n: int) -> set[bytes]:
    return {_digest(words[i : i + n]) for i in range(len(words) - n + 1)}


def _record_text(record: Any, location: str) -> str:
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        raise ValueError(f"{location}: expected a JSON object with a messages array")
    parts: list[str] = []
    for message in record["messages"]:
        if not isinstance(message, dict):
            raise ValueError(f"{location}: each message must be an object")
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            parts.append(json.dumps(calls, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def read_documents(path: str | Path) -> Iterator[Document]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                location = f"line {line_number}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
                yield Document(str(path), location, _record_text(record, f"{path}:{line_number}"))
        return
    block: list[str] = []
    start = 0
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                if not block:
                    start = line_number
                block.append(line)
            elif block:
                yield Document(str(path), f"line {start}", "".join(block))
                block = []
    if block:
        yield Document(str(path), f"line {start}", "".join(block))


class TrainingIndex:
    """Hashed n-grams and whole-document fingerprints of the training data."""

    def __init__(self, n: int = 13) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = n
        self.ngrams: set[bytes] = set()
        self.documents: set[bytes] = set()
        self.document_count = 0

    def add(self, text: str) -> None:
        words = normalize_words(text)
        if not words:
            return
        self.document_count += 1
        self.documents.add(_digest(words))
        self.ngrams.update(ngram_digests(words, self.n))

    def check(self, document: Document, threshold: float) -> Finding:
        words = normalize_words(document.text)
        exact = bool(words) and _digest(words) in self.documents
        grams = ngram_digests(words, self.n)
        matched = len(grams & self.ngrams)
        overlap = matched / len(grams) if grams else (1.0 if exact else 0.0)
        return Finding(
            source=document.source,
            location=document.location,
            words=len(words),
            ngrams=len(grams),
            matched_ngrams=matched,
            overlap=round(overlap, 6),
            exact_match=exact,
            flagged=exact or (bool(grams) and overlap >= threshold),
        )


def check_contamination(
    training_paths: list[str | Path],
    evaluation_paths: list[str | Path],
    n: int = 13,
    threshold: float = 0.5,
) -> dict[str, Any]:
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be greater than 0 and at most 1")
    resolved_training = {Path(path).resolve() for path in training_paths}
    overlap = resolved_training & {Path(path).resolve() for path in evaluation_paths}
    if overlap:
        raise ValueError(f"a file cannot be both training and evaluation data: {sorted(map(str, overlap))[0]}")
    index = TrainingIndex(n)
    for path in training_paths:
        for document in read_documents(path):
            index.add(document.text)
    findings = [
        index.check(document, threshold)
        for path in evaluation_paths
        for document in read_documents(path)
        if normalize_words(document.text)
    ]
    flagged = [finding for finding in findings if finding.flagged]
    return {
        "ngram_words": n,
        "threshold": threshold,
        "training_documents": index.document_count,
        "evaluation_documents": len(findings),
        "flagged_documents": len(flagged),
        "flagged": [asdict(finding) for finding in flagged],
        "max_overlap": max((finding.overlap for finding in findings), default=0.0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", action="append", required=True, help="training .txt or .jsonl; repeatable")
    parser.add_argument("--eval", action="append", required=True, help="evaluation .txt or .jsonl; repeatable")
    parser.add_argument("--ngram", type=int, default=13, help="words per n-gram (default 13)")
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="flag a document when at least this share of its n-grams is in training data",
    )
    parser.add_argument("--report", help="write the full JSON report to this path")
    parser.add_argument(
        "--fail-on-contamination", action="store_true",
        help="exit with status 1 when any evaluation document is flagged",
    )
    args = parser.parse_args(argv)
    try:
        report = check_contamination(args.train, args.eval, n=args.ngram, threshold=args.threshold)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Checked {report['evaluation_documents']} evaluation documents against "
        f"{report['training_documents']} training documents ({report['ngram_words']}-word n-grams)."
    )
    print(f"Flagged {report['flagged_documents']} (threshold {report['threshold']:.0%}).")
    for finding in report["flagged"][:20]:
        reason = "exact copy" if finding["exact_match"] else f"{finding['overlap']:.0%} overlap"
        print(f"  {finding['source']} {finding['location']}: {reason}")
    if report["flagged_documents"] > 20:
        print(f"  ... {report['flagged_documents'] - 20} more in the JSON report")
    return 1 if args.fail_on_contamination and report["flagged_documents"] else 0


if __name__ == "__main__":
    sys.exit(main())
