import json
from types import SimpleNamespace

import pytest

import stratagem_model.code_repair as repair


class ByteTokenizer:
    bos_id = 1
    eos_id = 2

    def encode(self, text):
        return list(text.encode("utf-8"))


def test_messages_with_feedback_preserves_task_and_fits_context():
    tokenizer = ByteTokenizer()
    prompt = "Implement a function that adds two integers."
    messages = repair._messages_with_feedback(prompt, "diagnostic " * 100, tokenizer, 512)
    assert messages[0]["role"] == "system"
    assert prompt in messages[1]["content"]
    assert len(repair.encode_chat_prompt(messages, tokenizer)) <= 512
    assert "diagnostic" in messages[1]["content"]


def test_messages_with_feedback_rejects_prompt_larger_than_context():
    with pytest.raises(ValueError, match="exceeds the model context"):
        repair._messages_with_feedback("x" * 1000, "", ByteTokenizer(), 512)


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
    {"id": "x", "language": "javascript", "prompt": "x", "tests": "assert True"},
    {"id": "x", "language": "python", "prompt": "", "tests": "assert True"},
    {"id": "x", "language": "python", "prompt": "x", "tests": []},
    {"id": "x", "language": "python", "prompt": "x", "tests": ""},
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
    monkeypatch.setattr(repair, "_messages_with_feedback", lambda prompt, feedback, tokenizer, context: [
        {"role": "system", "content": "system"}, {"role": "user", "content": prompt + feedback}
    ])
    monkeypatch.setattr(repair, "run_code", lambda *args, **kwargs: next(results))
    task = {"id": "add", "language": "python", "prompt": "Write add", "tests": "assert add(1, 2) == 3"}
    report = repair.run_repair_task(object(), object(), task, max_attempts=4)

    assert report["passed"]
    assert report["attempt_count"] == 2
    assert report["attempts"][0]["source"] == "def add(a, b): return a - b"
    assert report["attempts"][1]["source"] == "def add(a, b): return a + b"
    assert len(prompts) == 2
    assert "Implement this task in python." in prompts[0][-1]["content"]
    assert prompts[1][-1]["role"] == "user"
    assert "AssertionError" in prompts[1][-1]["content"]
    assert "def add(a, b): return a - b" in prompts[1][-1]["content"]


def test_repair_loop_honors_attempt_limit(monkeypatch):
    calls = []
    monkeypatch.setattr(
        repair, "generate_completion",
        lambda *args, **kwargs: ("pass", 1, 1),
    )
    monkeypatch.setattr(
        repair, "_messages_with_feedback", lambda prompt, feedback, tokenizer, context: [
            {"role": "system", "content": "system"}, {"role": "user", "content": prompt + feedback}
        ],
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
    task = {"id": "x", "language": "python", "prompt": "pass", "tests": "assert False"}
    report = repair.run_repair_task(object(), object(), task, max_attempts=2)
    assert not report["passed"]
    assert report["attempt_count"] == 2
    assert len(calls) == 2


@pytest.mark.parametrize("attempts", [0, 6])
def test_repair_loop_rejects_unbounded_attempt_counts(attempts):
    task = {"id": "x", "language": "python", "prompt": "pass", "tests": "assert True"}
    with pytest.raises(ValueError, match="max_attempts"):
        repair.run_repair_task(object(), object(), task, max_attempts=attempts)


def test_repair_loop_rejects_missing_tests_before_generation():
    task = {"id": "x", "language": "python", "prompt": "pass", "tests": ""}
    with pytest.raises(ValueError, match="tests must be a non-empty string"):
        repair.run_repair_task(object(), object(), task)


def test_empty_candidate_is_recorded_as_failure_and_retried(monkeypatch):
    responses = iter(["", "print('recovered')"])
    calls = []

    def fake_generate(*args, **kwargs):
        return next(responses), 2, 0

    def fake_run(language, source, tests, **kwargs):
        calls.append(source)
        if not source:
            raise ValueError("source must be a non-empty string")
        return SimpleNamespace(
            passed=True, exit_code=0, timed_out=False, elapsed_seconds=0.1,
            stdout="ok", stderr="", error=None,
        )

    monkeypatch.setattr(repair, "generate_completion", fake_generate)
    monkeypatch.setattr(repair, "_messages_with_feedback", lambda prompt, feedback, tokenizer, context: [
        {"role": "system", "content": "system"}, {"role": "user", "content": prompt + feedback}
    ])
    monkeypatch.setattr(repair, "run_code", fake_run)
    task = {"id": "recover", "language": "python", "prompt": "Print recovered", "tests": "assert True"}
    report = repair.run_repair_task(object(), object(), task, max_attempts=2)

    assert report["passed"]
    assert report["attempt_count"] == 2
    assert report["attempts"][0]["error"] == "source must be a non-empty string"
    assert calls == ["", "print('recovered')"]
