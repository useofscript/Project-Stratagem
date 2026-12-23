"""Curate explicitly approved, passing coding repairs into reviewable SFT JSONL.

This tool never edits a training corpus or launches training. Every record is
linked to the exact source task, repair report, checkpoint, candidate hash,
and user-declared provenance. Held-out task IDs and canonical task fingerprints
are rejected before any output is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

MAX_INPUT_BYTES = 32 * 1024 * 1024


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _read_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError(f"{path} exceeds the {MAX_INPUT_BYTES}-byte input limit")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _read_tasks(path: Path) -> tuple[dict[str, dict[str, str]], str]:
    raw = path.read_bytes()
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError(f"{path} exceeds the {MAX_INPUT_BYTES}-byte input limit")
    tasks: dict[str, dict[str, str]] = {}
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_no}: task must be an object")
        task_id = item.get("id")
        if not isinstance(task_id, str) or not task_id.strip() or task_id in tasks:
            raise ValueError(f"{path}:{line_no}: task id must be unique non-empty text")
        language, prompt, tests = item.get("language"), item.get("prompt"), item.get("tests")
        if language not in {"python", "rust"}:
            raise ValueError(f"{path}:{line_no}: language must be python or rust")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_no}: prompt must be non-empty text")
        if not isinstance(tests, str) or not tests.strip():
            raise ValueError(f"{path}:{line_no}: tests must be non-empty text")
        tasks[task_id] = {"language": language, "prompt": prompt, "tests": tests}
    if not tasks:
        raise ValueError(f"{path}: no coding tasks found")
    return tasks, _sha256_bytes(raw)


def _task_fingerprint(task: dict[str, str]) -> str:
    return _sha256_bytes(_canonical(task).encode("utf-8"))


def _read_approvals(path: Path) -> list[str]:
    raw = path.read_bytes()
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError(f"{path} exceeds the {MAX_INPUT_BYTES}-byte input limit")
    ids: list[str] = []
    seen: set[str] = set()
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        if value in seen:
            raise ValueError(f"{path}:{line_no}: duplicate approved task id {value!r}")
        seen.add(value)
        ids.append(value)
    if not ids:
        raise ValueError("approval file contains no task IDs")
    return ids


def curate_code_repairs(
    tasks_path: str | Path,
    report_path: str | Path,
    approvals_path: str | Path,
    output_path: str | Path,
    *,
    source: str,
    license_name: str,
    heldout_paths: list[str | Path] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write approved passing repairs as SFT conversations and a provenance manifest."""
    tasks_file, report_file, approvals_file, output_file = map(
        Path, (tasks_path, report_path, approvals_path, output_path)
    )
    if not source.strip() or not license_name.strip():
        raise ValueError("source and license_name must be explicit non-empty declarations")
    manifest_path = output_file.with_suffix(output_file.suffix + ".manifest.json")
    if not overwrite and (output_file.exists() or manifest_path.exists()):
        raise FileExistsError(f"{output_file} or its manifest already exists; pass overwrite=True to replace")
    if output_file.resolve() in {
        tasks_file.resolve(), report_file.resolve(), approvals_file.resolve(),
        *(Path(p).resolve() for p in (heldout_paths or [])),
    }:
        raise ValueError("output path must not overwrite an input file")

    tasks, tasks_hash = _read_tasks(tasks_file)
    report = _read_json(report_file)
    evaluation = report.get("evaluation")
    if not isinstance(evaluation, dict) or evaluation.get("dataset_sha256") != tasks_hash:
        raise ValueError("repair report dataset fingerprint does not match the supplied task dataset")
    checkpoint = report.get("checkpoint")
    checkpoint_hash = checkpoint.get("model_sha256") if isinstance(checkpoint, dict) else None
    if not isinstance(checkpoint_hash, str) or len(checkpoint_hash) != 64:
        raise ValueError("repair report is missing a valid checkpoint model SHA-256")
    results = report.get("results")
    if not isinstance(results, list):
        raise ValueError("repair report results must be an array")
    result_by_id: dict[str, dict[str, Any]] = {}
    for result in results:
        if not isinstance(result, dict):
            raise ValueError("repair report contains a malformed result")
        task_id = result.get("id")
        if not isinstance(task_id, str) or not task_id.strip() or task_id in result_by_id:
            raise ValueError("repair report task IDs must be unique non-empty strings")
        result_by_id[task_id] = result

    heldout_ids: set[str] = set()
    heldout_fingerprints: set[str] = set()
    for raw_path in heldout_paths or []:
        heldout, _ = _read_tasks(Path(raw_path))
        heldout_ids.update(heldout)
        heldout_fingerprints.update(_task_fingerprint(task) for task in heldout.values())

    approvals = _read_approvals(approvals_file)
    unknown = sorted(set(approvals) - set(tasks))
    if unknown:
        raise ValueError(f"approved task IDs are not in the source dataset: {', '.join(unknown)}")

    records: list[dict[str, Any]] = []
    for task_id in approvals:
        task = tasks[task_id]
        if task_id in heldout_ids or _task_fingerprint(task) in heldout_fingerprints:
            raise ValueError(f"approved task {task_id!r} overlaps held-out evaluation data")
        result = result_by_id.get(task_id)
        if result is None:
            raise ValueError(f"approved task {task_id!r} has no repair result")
        if result.get("language") not in (None, task["language"]):
            raise ValueError(f"approved task {task_id!r} repair language does not match its source task")
        attempts = result.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError(f"approved task {task_id!r} has no recorded attempts")
        final = attempts[-1]
        if not isinstance(final, dict) or result.get("passed") is not True or final.get("passed") is not True:
            raise ValueError(f"approved task {task_id!r} did not finish with a passing attempt")
        candidate = final.get("source")
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError(f"approved task {task_id!r} has an empty final candidate")
        candidate_hash = _sha256_bytes(candidate.encode("utf-8"))
        if final.get("source_sha256") != candidate_hash:
            raise ValueError(f"approved task {task_id!r} candidate hash does not match its source")
        records.append({
            "messages": [
                {"role": "user", "content": task["prompt"]},
                {"role": "assistant", "content": candidate},
            ],
            "metadata": {
                "source": source.strip(),
                "license": license_name.strip(),
                "domain": "coding",
                "curation": {
                    "task_id": task_id,
                    "language": task["language"],
                    "tests_sha256": _sha256_bytes(task["tests"].encode("utf-8")),
                    "task_sha256": _task_fingerprint(task),
                    "candidate_sha256": candidate_hash,
                    "repair_report_sha256": _sha256_bytes(report_file.read_bytes()),
                    "task_dataset_sha256": tasks_hash,
                    "checkpoint_model_sha256": checkpoint_hash,
                    "attempt_count": len(attempts),
                    "final_attempt": final.get("attempt"),
                    "human_approved": True,
                },
            },
        })

    rendered = "".join(_canonical(record) + "\n" for record in records)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=output_file.parent,
        prefix=output_file.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(rendered)
        handle.flush()
    temporary.replace(output_file)
    manifest = {
        "format": "stratagem-approved-code-sft-v1",
        "output": str(output_file),
        "records": len(records),
        "output_sha256": _sha256_bytes(rendered.encode("utf-8")),
        "task_dataset_sha256": tasks_hash,
        "repair_report_sha256": _sha256_bytes(report_file.read_bytes()),
        "checkpoint_model_sha256": checkpoint_hash,
        "approval_file_sha256": _sha256_bytes(approvals_file.read_bytes()),
        "heldout_files_checked": [str(Path(p)) for p in (heldout_paths or [])],
        "approved_task_ids": approvals,
        "provenance": {"source": source.strip(), "license": license_name.strip()},
        "training_action": "none; output is a review artifact and is not ingested automatically",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path, help="original coding-task JSONL used by repair")
    parser.add_argument("--report", required=True, type=Path, help="stratagem-code-repair JSON report")
    parser.add_argument("--approved-ids", required=True, type=Path, help="human-reviewed task IDs, one per line")
    parser.add_argument("--heldout", action="append", default=[], type=Path, help="held-out coding-task JSONL; repeatable")
    parser.add_argument("--source", required=True, help="human-declared source/provenance label")
    parser.add_argument("--license", required=True, dest="license_name", help="human-declared SPDX/license or user-owned status")
    parser.add_argument("--output", required=True, type=Path, help="reviewable SFT JSONL output; never auto-ingested")
    parser.add_argument("--force", action="store_true", help="replace an existing output and manifest")
    args = parser.parse_args()
    try:
        manifest = curate_code_repairs(
            args.tasks, args.report, args.approved_ids, args.output,
            source=args.source, license_name=args.license_name, heldout_paths=args.heldout,
            overwrite=args.force,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
