"""Deterministic, dataset-driven capability checks for native Stratagem checkpoints.

This harness measures explicit, mechanically checkable criteria. It does not
claim to judge open-ended answer quality or general intelligence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .serve import generate_completion, load_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tasks(path: Path) -> tuple[list[dict[str, Any]], str]:
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(task, dict):
                raise ValueError(f"line {line_number}: each task must be an object")
            task_id = task.get("id")
            category = task.get("category")
            prompt = task.get("prompt")
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError(f"line {line_number}: id must be a non-empty string")
            if task_id in seen:
                raise ValueError(f"line {line_number}: duplicate task id {task_id!r}")
            seen.add(task_id)
            if not isinstance(category, str) or not category.strip():
                raise ValueError(f"line {line_number}: category must be a non-empty string")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"line {line_number}: prompt must be a non-empty string")
            messages = task.get("messages", [{"role": "user", "content": prompt}])
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"line {line_number}: messages must be a non-empty array")
            for index, message in enumerate(messages):
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"system", "user", "assistant", "tool"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                ):
                    raise ValueError(f"line {line_number}: invalid message at index {index}")
            required = task.get("expected_contains", [])
            if (
                not isinstance(required, list)
                or any(not isinstance(item, str) or not item.strip() for item in required)
            ):
                raise ValueError(f"line {line_number}: expected_contains must be an array of non-empty strings")
            exact = task.get("expected_exact")
            if exact is not None and (not isinstance(exact, str) or not exact.strip()):
                raise ValueError(f"line {line_number}: expected_exact must be a non-empty string")
            has_expected_json = "expected_json" in task
            if not required and exact is None and not has_expected_json:
                raise ValueError(f"line {line_number}: each task needs expected_contains, expected_exact, or expected_json")
            flags = task.get("ignore_case", True)
            if not isinstance(flags, bool):
                raise ValueError(f"line {line_number}: ignore_case must be a boolean")
            tasks.append({
                "id": task_id,
                "category": category,
                "messages": messages,
                "expected_contains": required,
                "expected_exact": exact,
                "expected_json": task.get("expected_json"),
                "has_expected_json": has_expected_json,
                "ignore_case": flags,
            })
    if not tasks:
        raise ValueError("evaluation dataset contains no tasks")
    return tasks, sha256_file(path)


def score_response(task: dict[str, Any], response: str) -> dict[str, Any]:
    actual = response.casefold() if task["ignore_case"] else response
    missing = [
        expected for expected in task["expected_contains"]
        if (expected.casefold() if task["ignore_case"] else expected) not in actual
    ]
    exact = task["expected_exact"]
    exact_match = None
    if exact is not None:
        left = response.strip().casefold() if task["ignore_case"] else response.strip()
        right = exact.strip().casefold() if task["ignore_case"] else exact.strip()
        exact_match = left == right
    json_valid = None
    json_match = None
    if task.get("has_expected_json", "expected_json" in task):
        try:
            parsed = json.loads(response.strip())
            json_valid = True
            actual_json = json.dumps(parsed, sort_keys=True, separators=(",", ":"), allow_nan=False)
            expected_json = json.dumps(
                task["expected_json"], sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            json_match = actual_json == expected_json
        except (json.JSONDecodeError, TypeError, ValueError):
            json_valid = False
            json_match = False
    checks = (
        len(task["expected_contains"])
        + (1 if exact is not None else 0)
        + (1 if task.get("has_expected_json", "expected_json" in task) else 0)
    )
    failed_checks = len(missing) + (1 if exact_match is False else 0) + (1 if json_match is False else 0)
    return {
        "passed": failed_checks == 0,
        "checks_passed": checks - failed_checks,
        "checks_total": checks,
        "missing_required_phrases": missing,
        "exact_match": exact_match,
        "json_valid": json_valid,
        "json_match": json_match,
    }


def evaluate_checkpoint(
    checkpoint: Path,
    dataset: Path,
    *,
    device: str = "auto",
    max_tokens: int = 128,
    seed: int = 1337,
) -> dict[str, Any]:
    if not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be between 1 and 512")
    tasks, dataset_hash = load_tasks(dataset)
    model, tokenizer, resolved_device = load_model(checkpoint, device)
    model_hash = sha256_file(checkpoint / "model.pt")
    results: list[dict[str, Any]] = []
    by_category: dict[str, list[bool]] = defaultdict(list)
    started = time.perf_counter()

    # Greedy decoding is deterministic; seed is still recorded for reproducibility.
    torch.manual_seed(seed)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    for task in tasks:
        response, prompt_tokens, completion_tokens = generate_completion(
            model,
            tokenizer,
            task["messages"],
            max_tokens=max_tokens,
            temperature=0,
        )
        score = score_response(task, response)
        by_category[task["category"]].append(score["passed"])
        results.append({
            "id": task["id"],
            "category": task["category"],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "response": response,
            **score,
        })

    total = len(results)
    passed = sum(item["passed"] for item in results)
    category_summary = {
        category: {
            "passed": sum(values),
            "total": len(values),
            "pass_rate": sum(values) / len(values),
        }
        for category, values in sorted(by_category.items())
    }
    return {
        "schema_version": 1,
        "evaluation": {
            "dataset": str(dataset),
            "dataset_sha256": dataset_hash,
            "task_count": total,
            "scoring": "all expected_contains phrases, optional expected_exact, and optional parsed expected_json must match",
            "limitations": [
                "Mechanical checks do not assess semantic correctness unless the dataset encodes it.",
                "expected_json requires the entire response to be valid JSON; it does not validate tool permissions or execute tools.",
                "A passing result is not evidence of general intelligence or production readiness.",
                "Compare only runs using the same dataset hash and compatible decoding settings.",
            ],
        },
        "checkpoint": {
            "path": str(checkpoint),
            "model_sha256": model_hash,
            "config_sha256": sha256_file(checkpoint / "config.json"),
            "tokenizer_sha256": sha256_file(checkpoint / "tokenizer.json"),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "config": {
                "vocab_size": model.config.vocab_size,
                "context_length": model.config.context_length,
                "d_model": model.config.d_model,
                "n_heads": model.config.n_heads,
                "n_layers": model.config.n_layers,
            },
        },
        "run": {
            "device": str(resolved_device),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(resolved_device) if resolved_device.type == "cuda" else None,
            "seed": seed,
            "decoding": "greedy",
            "max_tokens": max_tokens,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "summary": {
            "passed": passed,
            "total": total,
            "pass_rate": passed / total,
            "by_category": category_summary,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="UTF-8 JSONL task set")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=Path, help="write full JSON report to this path")
    args = parser.parse_args()
    try:
        report = evaluate_checkpoint(
            args.checkpoint,
            args.dataset,
            device=args.device,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
