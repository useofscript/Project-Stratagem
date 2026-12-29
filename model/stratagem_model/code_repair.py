"""Bounded model-generate, sandbox-test, and repair loop for coding tasks.

Generated source and supplied tests execute only through the Docker runner.
This module does not execute candidate code in the host Python process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from .code_sandbox import CodeRun, run_code
from .serve import encode_chat_prompt, generate_completion, load_model

MAX_TASK_BYTES = 256 * 1024
MAX_ATTEMPTS = 5
MAX_FEEDBACK_CHARS = 4_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_code_tasks(path: Path) -> tuple[list[dict[str, Any]], str]:
    if path.stat().st_size > MAX_TASK_BYTES:
        raise ValueError(f"task dataset exceeds {MAX_TASK_BYTES} bytes")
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
                raise ValueError(f"line {line_number}: task must be an object")
            task_id, language = task.get("id"), task.get("language")
            prompt, tests = task.get("prompt"), task.get("tests", "")
            if not isinstance(task_id, str) or not task_id.strip() or task_id in seen:
                raise ValueError(f"line {line_number}: id must be a unique non-empty string")
            seen.add(task_id)
            if language not in {"python", "rust"}:
                raise ValueError(f"line {line_number}: language must be python or rust")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"line {line_number}: prompt must be a non-empty string")
            if not isinstance(tests, str) or not tests.strip():
                raise ValueError(f"line {line_number}: tests must be a non-empty string")
            if len(prompt.encode("utf-8")) + len(tests.encode("utf-8")) > 128 * 1024:
                raise ValueError(f"line {line_number}: prompt and tests exceed 128 KiB")
            tasks.append({"id": task_id, "language": language, "prompt": prompt, "tests": tests})
    if not tasks:
        raise ValueError("code evaluation dataset contains no tasks")
    return tasks, sha256_file(path)


def extract_source(response: str) -> str:
    """Remove one complete Markdown code fence; otherwise preserve raw output."""
    text = response.strip()
    match = re.fullmatch(r"```(?:python|py|rust|rs)?[ \t]*\n(.*?)\n```", text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else text


def _feedback(result: CodeRun, source: str) -> str:
    parts = [
        "The candidate did not pass. Correct the implementation using the diagnostics below.",
        f"Error: {result.error or 'none'}",
        f"Timed out: {result.timed_out}",
        "Previous candidate source:\n" + source[-MAX_FEEDBACK_CHARS:],
        "stdout (retained tail):\n" + result.stdout[-MAX_FEEDBACK_CHARS:],
        "stderr (retained tail):\n" + result.stderr[-MAX_FEEDBACK_CHARS:],
        "Return only the complete corrected source file. Do not use Markdown fences.",
    ]
    return "\n\n".join(parts)


def _messages_with_feedback(prompt: str, feedback: str, tokenizer: Any, context_length: int) -> list[dict[str, str]]:
    """Keep the original task in context and fit the newest diagnostics to the model window."""
    system = (
        "You are solving a programming task. Return a complete source file only. "
        "Do not include explanations or Markdown fences. The source will be compiled "
        "and tested in a restricted offline environment."
    )
    base = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if len(encode_chat_prompt(base, tokenizer)) > context_length:
        raise ValueError(
            f"task prompt exceeds the model context window ({context_length} tokens); shorten the prompt"
        )
    if not feedback:
        return base

    low, high = 0, len(feedback)
    best = base
    while low <= high:
        size = (low + high) // 2
        candidate_feedback = feedback[-size:] if size else ""
        candidate = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt + "\n\nPrevious attempt feedback:\n" + candidate_feedback},
        ]
        if len(encode_chat_prompt(candidate, tokenizer)) <= context_length:
            best = candidate
            low = size + 1
        else:
            high = size - 1
    return best


def run_repair_task(
    model: Any,
    tokenizer: Any,
    task: dict[str, Any],
    *,
    max_attempts: int = 3,
    max_tokens: int = 384,
    timeout_seconds: int = 10,
) -> dict[str, Any]:
    if not 1 <= max_attempts <= MAX_ATTEMPTS:
        raise ValueError(f"max_attempts must be between 1 and {MAX_ATTEMPTS}")
    if not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be between 1 and 512")
    if not 1 <= timeout_seconds <= 60:
        raise ValueError("timeout_seconds must be between 1 and 60")
    if task.get("language") not in {"python", "rust"}:
        raise ValueError("language must be python or rust")
    if not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(task.get("tests"), str) or not task["tests"].strip():
        raise ValueError("tests must be a non-empty string")
    if not isinstance(task.get("id"), str) or not task["id"].strip():
        raise ValueError("id must be a non-empty string")

    context_length = getattr(getattr(model, "config", None), "context_length", 512)
    task_prompt = f"Implement this task in {task['language']}.\n\n{task['prompt']}"
    messages = _messages_with_feedback(task_prompt, "", tokenizer, context_length)
    attempts: list[dict[str, Any]] = []
    started = time.perf_counter()
    for number in range(1, max_attempts + 1):
        response, prompt_tokens, completion_tokens = generate_completion(
            model, tokenizer, messages, max_tokens=max_tokens, temperature=0
        )
        source = extract_source(response)
        try:
            result = run_code(
                task["language"], source, task["tests"],
                timeout_seconds=timeout_seconds,
            )
        except ValueError as exc:
            result = CodeRun(
                language=task["language"], passed=False, exit_code=None,
                timed_out=False, elapsed_seconds=0.0, stdout="", stderr="",
                error=str(exc),
            )
        attempts.append({
            "attempt": number,
            "source": source,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "passed": result.passed,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "elapsed_seconds": result.elapsed_seconds,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "error": result.error,
        })
        if result.passed:
            break
        if number < max_attempts:
            messages = _messages_with_feedback(
                task_prompt, _feedback(result, source), tokenizer, context_length
            )
    return {
        "id": task["id"],
        "language": task["language"],
        "passed": bool(attempts and attempts[-1]["passed"]),
        "attempt_count": len(attempts),
        "elapsed_seconds": time.perf_counter() - started,
        "attempts": attempts,
    }


def evaluate_code_tasks(
    checkpoint: Path,
    dataset: Path,
    *,
    device: str = "auto",
    max_attempts: int = 3,
    max_tokens: int = 384,
    timeout_seconds: int = 10,
    seed: int = 1337,
) -> dict[str, Any]:
    tasks, dataset_hash = load_code_tasks(dataset)
    model, tokenizer, resolved_device = load_model(checkpoint, device)
    torch.manual_seed(seed)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    started = time.perf_counter()
    results = [
        run_repair_task(
            model, tokenizer, task, max_attempts=max_attempts,
            max_tokens=max_tokens, timeout_seconds=timeout_seconds,
        )
        for task in tasks
    ]
    passed = sum(result["passed"] for result in results)
    attempts = sum(result["attempt_count"] for result in results)
    return {
        "schema_version": 1,
        "evaluation": {
            "dataset_sha256": dataset_hash,
            "task_count": len(tasks),
            "limitations": [
                "Passing tests establish only the behaviors covered by the supplied tests.",
                "Docker shares the host kernel and is not a formally secure sandbox.",
                "The benchmark is only comparable when dataset, checkpoint, and settings are held fixed.",
            ],
        },
        "checkpoint": {
            "model_sha256": sha256_file(checkpoint / "model.pt"),
            "config_sha256": sha256_file(checkpoint / "config.json"),
            "tokenizer_sha256": sha256_file(checkpoint / "tokenizer.json"),
        },
        "run": {
            "device": str(resolved_device),
            "seed": seed,
            "decoding": "greedy",
            "max_attempts": max_attempts,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "summary": {
            "passed": passed,
            "total": len(results),
            "pass_rate": passed / len(results),
            "total_attempts": attempts,
            "mean_attempts": attempts / len(results),
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="UTF-8 JSONL coding tasks")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate_code_tasks(
            args.checkpoint, args.dataset, device=args.device,
            max_attempts=args.max_attempts, max_tokens=args.max_tokens,
            timeout_seconds=args.timeout, seed=args.seed,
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
