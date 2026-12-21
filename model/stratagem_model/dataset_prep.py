"""Validate, deduplicate, and reproducibly split Stratagem SFT JSONL data."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from .contamination import normalize_words
from .near_duplicates import NearDuplicateIndex, shingles

_ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
    temporary.replace(path)


def validate_record(record: Any, source_path: Path, line_number: int) -> dict[str, Any]:
    location = f"{source_path}:{line_number}"
    if not isinstance(record, dict):
        raise ValueError(f"{location}: record must be a JSON object")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{location}: messages must be a non-empty array")
    has_assistant = False
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{location}: message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in _ALLOWED_ROLES:
            raise ValueError(f"{location}: message {index} has unsupported role {role!r}")
        if role == "assistant" and "tool_calls" in message:
            calls = message["tool_calls"]
            if not isinstance(calls, list) or not calls:
                raise ValueError(f"{location}: assistant tool_calls must be a non-empty array")
            for call_index, call in enumerate(calls):
                if not isinstance(call, dict):
                    raise ValueError(f"{location}: tool call {call_index} must be an object")
                if not isinstance(call.get("id"), str) or not call["id"].strip():
                    raise ValueError(f"{location}: tool call {call_index} needs an id")
                if not isinstance(call.get("name"), str) or not call["name"].strip():
                    raise ValueError(f"{location}: tool call {call_index} needs a name")
                if not isinstance(call.get("arguments"), dict):
                    raise ValueError(f"{location}: tool call {call_index} arguments must be an object")
            if content is not None and (not isinstance(content, str) or not content.strip()):
                raise ValueError(f"{location}: assistant content must be non-empty text when provided")
        elif not isinstance(content, str) or not content.strip():
            raise ValueError(f"{location}: message {index} content must be non-empty text")
        elif "tool_calls" in message:
            raise ValueError(f"{location}: tool_calls are only valid on assistant messages")
        has_assistant = has_assistant or role == "assistant"
    if not has_assistant:
        raise ValueError(f"{location}: conversation has no assistant response")

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{location}: metadata object is required")
    for field in ("source", "license"):
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{location}: metadata.{field} must be a non-empty string")
    domain = metadata.get("domain", "general")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(f"{location}: metadata.domain must be a non-empty string")
    normalized = dict(record)
    normalized["metadata"] = {**metadata, "domain": domain.strip()}
    return normalized


def _conversation_text(messages: list[dict[str, Any]]) -> str:
    parts = []
    for message in messages:
        if isinstance(message.get("content"), str):
            parts.append(message["content"])
        if "tool_calls" in message:
            parts.append(_canonical(message["tool_calls"]))
    return "\n".join(parts)


def prepare_sft_dataset(
    inputs: list[str | Path],
    output_dir: str | Path,
    *,
    validation_fraction: float = 0.1,
    seed: int = 1337,
    near_duplicate_threshold: float | None = None,
) -> dict[str, Any]:
    if not inputs:
        raise ValueError("at least one input file is required")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    rejected_duplicates = 0
    near_index = NearDuplicateIndex(near_duplicate_threshold) if near_duplicate_threshold is not None else None
    locations: list[str] = []
    near_duplicates: list[dict[str, Any]] = []
    input_hashes: dict[str, str] = {}
    source_count = 0

    for raw_path in inputs:
        path = Path(raw_path)
        raw_bytes = path.read_bytes()
        input_hashes[str(path)] = hashlib.sha256(raw_bytes).hexdigest()
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                source_count += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
                normalized = validate_record(record, path, line_number)
                key = hashlib.sha256(_canonical(normalized["messages"]).encode("utf-8")).hexdigest()
                if key in seen:
                    rejected_duplicates += 1
                    continue
                seen.add(key)
                location = f"{path}:{line_number}"
                if near_index is not None:
                    items = shingles(normalize_words(_conversation_text(normalized["messages"])))
                    match = near_index.find(items)
                    if match is not None:
                        near_duplicates.append({
                            "removed": location,
                            "kept": locations[match[0]],
                            "similarity": round(match[1], 4),
                        })
                        continue
                    near_index.add(items)
                locations.append(location)
                records.append(normalized)

    if not records:
        raise ValueError("no valid unique records were found")

    rng = random.Random(seed)
    rng.shuffle(records)
    validation_count = int(len(records) * validation_fraction)
    if validation_fraction > 0 and len(records) > 1:
        validation_count = max(1, validation_count)
    validation = records[:validation_count]
    training = records[validation_count:]

    output = Path(output_dir)
    train_text = "".join(_canonical(item) + "\n" for item in training)
    validation_text = "".join(_canonical(item) + "\n" for item in validation)
    _atomic_write(output / "train.jsonl", train_text)
    _atomic_write(output / "validation.jsonl", validation_text)

    domain_counts = Counter(item["metadata"]["domain"] for item in records)
    manifest = {
        "format": "stratagem-sft-dataset-v1",
        "seed": seed,
        "validation_fraction_requested": validation_fraction,
        "source_records": source_count,
        "unique_records": len(records),
        "duplicates_removed": rejected_duplicates,
        "near_duplicate_threshold": near_duplicate_threshold,
        "near_duplicates_removed": len(near_duplicates),
        "near_duplicates": near_duplicates,
        "train_records": len(training),
        "validation_records": len(validation),
        "domain_counts": dict(sorted(domain_counts.items())),
        "input_sha256": input_hashes,
        "train_sha256": hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "validation_sha256": hashlib.sha256(validation_text.encode("utf-8")).hexdigest(),
        "provenance_policy": "Every record must declare metadata.source and metadata.license.",
    }
    _atomic_write(output / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="input JSONL; repeat for multiple files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--near-duplicate-threshold", type=float,
        help="also drop conversations at least this similar (0-1, e.g. 0.7) to an earlier one; off by default",
    )
    args = parser.parse_args()
    try:
        manifest = prepare_sft_dataset(
            args.input,
            args.output_dir,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            near_duplicate_threshold=args.near_duplicate_threshold,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
