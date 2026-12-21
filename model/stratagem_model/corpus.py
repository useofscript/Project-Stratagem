"""Prepare clean text corpora from local JSONL instruction/response files.

The importer accepts the Sysfix/Fyxa schema (user, fyxa, optional reward)
without depending on Sysfix at runtime or copying its application code.
Source datasets stay outside this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

# Conservative first-pass filter; human review is still required.
_RISK_PATTERNS = (
    re.compile(r"\brm\s+[^\n]*-(?:[a-z]*r[a-z]*f|[a-z]*f[a-z]*r)\b", re.I),
    re.compile(r"\bdd\s+[^\n]*\bof=/dev/", re.I),
    re.compile(r"\b(?:mkfs(?:\.\w+)?|wipefs)\b", re.I),
    re.compile(r"\b(?:fdisk|sfdisk|parted|gdisk)\s+/dev/", re.I),
    re.compile(r"\biptables\s+(?:-F|--flush)\b", re.I),
    re.compile(r"\bnft\s+flush\s+ruleset\b", re.I),
    re.compile(r"\bufw\s+reset\b", re.I),
    re.compile(r"\bsystemctl\s+(?:stop|disable|mask)\s+(?:NetworkManager|systemd-networkd|systemd-resolved|sshd|firewalld)\b", re.I),
    re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
    re.compile(r"\b(?:api[_ -]?key|password|secret)\s*[:=]\s*['\"]?[^\s'\"]{12,}", re.I),
)


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _risk_reason(answer: str) -> str | None:
    for pattern in _RISK_PATTERNS:
        if pattern.search(answer):
            return f"matched safety filter: {pattern.pattern}"
    return None


def prepare_corpus(inputs: list[Path], output: Path, *, min_reward: float = 0.8,
                   allow_risky: bool = False) -> dict[str, Any]:
    """Convert compatible JSONL records to separated user/assistant text."""
    if not 0.0 <= min_reward <= 1.0:
        raise ValueError("min_reward must be between 0 and 1")
    seen: set[str] = set()
    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for source in inputs:
        if not source.is_file():
            rejected.append({"source": str(source), "line": 0, "reason": "file not found"})
            continue
        source_name = source.stem
        for line_number, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                rejected.append({"source": str(source), "line": line_number, "reason": f"invalid JSON: {exc.msg}"})
                continue
            if not isinstance(item, dict):
                rejected.append({"source": str(source), "line": line_number, "reason": "record is not an object"})
                continue

            question, answer = item.get("user"), item.get("fyxa")
            if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
                rejected.append({"source": str(source), "line": line_number, "reason": "missing non-empty user/fyxa strings"})
                continue
            try:
                reward = float(item.get("reward", 1.0))
            except (TypeError, ValueError):
                rejected.append({"source": str(source), "line": line_number, "reason": "invalid reward"})
                continue
            if not 0.0 <= reward <= 1.0 or reward < min_reward:
                rejected.append({"source": str(source), "line": line_number, "reason": f"reward {reward:g} below threshold or outside range"})
                continue

            risk = _risk_reason(answer)
            if risk and not allow_risky:
                rejected.append({"source": str(source), "line": line_number, "reason": risk})
                continue

            digest = hashlib.sha256((_normalise(question) + "\0" + _normalise(answer)).encode("utf-8")).hexdigest()
            if digest in seen:
                rejected.append({"source": str(source), "line": line_number, "reason": "duplicate example"})
                continue
            seen.add(digest)
            accepted.append(f"### Source: {source_name}\n### User\n{question.strip()}\n### Assistant\n{answer.strip()}\n")
            source_counts[source_name] = source_counts.get(source_name, 0) + 1

    if not accepted:
        raise ValueError("No training examples passed validation; inspect the report and source files.")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("\n".join(accepted), encoding="utf-8", newline="\n")
    os.replace(temporary, output)

    report = {
        "format_version": 1, "output": str(output), "accepted": len(accepted),
        "rejected": len(rejected), "source_counts": source_counts,
        "min_reward": min_reward, "allow_risky": allow_risky,
        "rejections": rejected,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    report_path = output.with_suffix(output.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="JSONL source file; repeat for multiple files")
    parser.add_argument("--output", required=True, help="Destination UTF-8 text corpus")
    parser.add_argument("--min-reward", type=float, default=0.8)
    parser.add_argument("--allow-risky", action="store_true", help="Include filtered examples only after manual review")
    args = parser.parse_args()
    report = prepare_corpus([Path(value) for value in args.input], Path(args.output),
                            min_reward=args.min_reward, allow_risky=args.allow_risky)
    print(json.dumps({key: value for key, value in report.items() if key != "rejections"}, indent=2))
    print(f"Full filtering report: {args.output}.report.json")


if __name__ == "__main__":
    main()
