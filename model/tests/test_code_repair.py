import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import stratagem_model.code_repair as repair


def test_extracts_single_complete_code_fence():
    assert repair.extract_source("```python\nprint('ok')\n```") == "print('ok')"
    assert repair.extract_source("print('raw')") == "print('raw')"


def test_load_code_tasks_validates_and_fingerprints(tmp_path):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps({
        "id": "add", "language": "python", "prompt": "Write add",
        "tests": "assert add(1, 2) == 3",
    }) + "\n", encoding="utf-8")
    tasks, digest = repair.load_code_tasks(dataset)
    assert tasks[0]["id"] == "add"
    assert len(digest) == 64


@pytest.mark.parametrize("payload", [
    {"id": "x", "language": "javascript", "prompt": "x"},
    {"id": "x", "language": "python", "prompt": ""},
    {"id": "x", "language": "python", "prompt": "x", "tests": []},
])
def test_load_code_tasks_rejects_invalid_records(tmp_path, payload):
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        repair.load_code_tasks(dataset)


def test_repair_loop_retries_with_feedback_and_stops_on_success(monkeypatch):
    responses = iter(["def add(a, b): return a - b", "def add(a, b): return a + b"])
    prompts = []
    results = iter([
        SimpleNamespace(passed=False, exit_code=1, timed_out=False, elapsed_seconds=0.1,
                        stdout="", stderr="AssertionError", error="tests failed"),
        SimpleNamespace(passed=True, exit_code=0, timed_out=False, elapsed_seconds=0.1,
                        stdout="ok", stderr="", error=None),
    ])

    def fake_generate(model, tokenizer, messages, **kwargs):
        prompts.append(list(messages))
        return next(responses), 12, 8

    monkeypatch.setattr(repair, "generate_completion", fake_generate)
    monkeypatch.setattr(repair, "run_code", lambda *args, **kwargs: next(results))
    task = {"id": "add", "language": "python", "prompt": "Write add", "tests": "assert add(1, 2) == 3"}
    report = repair.run_repair_task(object(), object(), task, max_attempts=4)

    assert report["passed"]
    assert report["attempt_count"] == 2
    assert len(prompts) == 2
    assert prompts[1][-1]["role"] == "user"
    assert "AssertionError" in prompts[1][-1]["content"]


def test_repair_loop_honors_attempt_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(
        repair, "generate_completion",
        lambda *args, **kwargs: ("pass", 1, 1),
    )
    monkeypatch.setattr(
        repair, "run_code",
        lambda *args, **kwargs: (
            calls.append(True) or SimpleNamespace(
                passed=False, exit_code=1, timed_out=False, elapsed_seconds=0.1,
                stdout="", stderr="failure", error="failed",
            )
        ),
    )
    task = {"id": "x", "language": "python", "prompt": "pass", "tests": ""}
    report = repair.run_repair_task(object(), object(), task, max_attempts=2)
    assert not report["passed"]
    assert report["attempt_count"] == 2
    assert len(calls) == 2


@pytest.mark.parametrize("attempts", [0, 6])
def test_repair_loop_rejects_unbounded_attempt_counts(attempts):
    task = {"id": "x", "language": "python", "prompt": "pass", "tests": ""}
    with pytest.raises(ValueError, match="max_attempts"):
        repair.run_repair_task(object(), object(), task, max_attempts=attempts)
