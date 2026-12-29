import json

import pytest

from stratagem_model.evaluation import load_tasks, score_response


def test_load_tasks_validates_and_hashes_dataset(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({
        "id": "math-001",
        "category": "reasoning",
        "prompt": "What is 2 + 2?",
        "expected_contains": ["4"],
    }) + "\n", encoding="utf-8")

    tasks, digest = load_tasks(path)
    assert len(digest) == 64
    assert tasks[0]["id"] == "math-001"
    assert tasks[0]["messages"] == [{"role": "user", "content": "What is 2 + 2?"}]


@pytest.mark.parametrize(
    "record, message",
    [
        ({"id": "", "category": "code", "prompt": "x"}, "id must"),
        ({"id": "x", "category": "", "prompt": "x"}, "category must"),
        ({"id": "x", "category": "code", "prompt": ""}, "prompt must"),
        ({"id": "x", "category": "code", "prompt": "x", "expected_contains": "no"}, "expected_contains"),
        ({"id": "x", "category": "code", "prompt": "x", "messages": []}, "messages"),
    ],
)
def test_load_tasks_rejects_invalid_records(tmp_path, record, message):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_tasks(path)



@pytest.mark.parametrize(
    "record, message",
    [
        ({
            "id": "empty-phrase",
            "category": "reasoning",
            "prompt": "Answer this",
            "expected_contains": ["   "],
        }, "expected_contains"),
        ({
            "id": "empty-exact",
            "category": "reasoning",
            "prompt": "Answer this",
            "expected_exact": "  ",
        }, "expected_exact must be a non-empty string"),
    ],
)
def test_load_tasks_rejects_blank_scoring_targets(tmp_path, record, message):
    path = tmp_path / "blank-target.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_tasks(path)


def test_load_tasks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    row = {"id": "same", "category": "writing", "prompt": "Write something", "expected_contains": ["something"]}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate task id"):
        load_tasks(path)


def test_score_response_requires_all_phrases_and_optional_exact_match():
    task = {
        "ignore_case": True,
        "expected_contains": ["def ", "return 4"],
        "expected_exact": None,
    }
    assert score_response(task, "def answer(): return 4")["passed"] is True
    failed = score_response(task, "def answer(): return 3")
    assert failed["passed"] is False
    assert failed["missing_required_phrases"] == ["return 4"]


def test_score_response_supports_exact_match_and_case_sensitive_mode():
    task = {
        "ignore_case": False,
        "expected_contains": ["Hello"],
        "expected_exact": "Hello world",
    }
    assert score_response(task, "Hello world")["passed"] is True
    assert score_response(task, "hello world")["passed"] is False


def test_load_tasks_rejects_tasks_without_scoring_criteria(tmp_path):
    path = tmp_path / "unscored.jsonl"
    path.write_text(json.dumps({
        "id": "unscored",
        "category": "reasoning",
        "prompt": "Solve this problem",
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs expected_contains, expected_exact, or expected_json"):
        load_tasks(path)



def test_load_tasks_accepts_expected_json_as_only_scoring_criterion(tmp_path):
    path = tmp_path / "json-task.jsonl"
    path.write_text(json.dumps({
        "id": "tool-json-001",
        "category": "tool_format",
        "prompt": "Return a JSON object with a tool name and arguments.",
        "expected_json": {"name": "lookup", "arguments": {"query": "weather"}},
    }) + "\n", encoding="utf-8")

    tasks, _ = load_tasks(path)

    assert tasks[0]["has_expected_json"] is True
    assert tasks[0]["expected_json"] == {
        "name": "lookup",
        "arguments": {"query": "weather"},
    }


def test_score_response_checks_complete_json_structure():
    task = {
        "ignore_case": True,
        "expected_contains": [],
        "expected_exact": None,
        "expected_json": {"name": "lookup", "arguments": {"query": "weather"}},
        "has_expected_json": True,
    }

    passed = score_response(
        task,
        '{"name":"lookup","arguments":{"query":"weather"}}',
    )
    assert passed["passed"] is True
    assert passed["json_valid"] is True
    assert passed["json_match"] is True
    assert passed["checks_total"] == 1

    wrong = score_response(
        task,
        '{"name":"lookup","arguments":{"query":"stocks"}}',
    )
    assert wrong["passed"] is False
    assert wrong["json_valid"] is True
    assert wrong["json_match"] is False



def test_score_response_does_not_treat_json_boolean_as_number():
    task = {
        "ignore_case": True,
        "expected_contains": [],
        "expected_exact": None,
        "expected_json": {"enabled": True},
        "has_expected_json": True,
    }

    result = score_response(task, '{"enabled": 1}')

    assert result["passed"] is False
    assert result["json_valid"] is True
    assert result["json_match"] is False

def test_score_response_rejects_invalid_or_extra_text_around_json():
    task = {
        "ignore_case": True,
        "expected_contains": [],
        "expected_exact": None,
        "expected_json": {"ok": True},
        "has_expected_json": True,
    }

    invalid = score_response(task, "Here is the JSON: {\"ok\": true}")
    assert invalid["passed"] is False
    assert invalid["json_valid"] is False
    assert invalid["json_match"] is False

def test_evaluate_checkpoint_reports_fingerprints_and_category_summary(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch
    import stratagem_model.evaluation as evaluation

    class FakeModel:
        config = SimpleNamespace(
            vocab_size=259,
            context_length=64,
            d_model=32,
            n_heads=4,
            n_layers=2,
        )

        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1))])

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.pt").write_bytes(b"deterministic test weights")
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(
        json.dumps({
            "id": "math-001",
            "category": "reasoning",
            "prompt": "What is 2 + 2?",
            "expected_exact": "4",
        }) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        evaluation,
        "load_model",
        lambda path, device: (FakeModel(), object(), torch.device("cpu")),
    )
    monkeypatch.setattr(
        evaluation,
        "generate_completion",
        lambda *args, **kwargs: ("4", 5, 1),
    )

    report = evaluation.evaluate_checkpoint(checkpoint, dataset, max_tokens=8)

    assert report["summary"]["passed"] == 1
    assert report["summary"]["total"] == 1
    assert report["summary"]["by_category"]["reasoning"]["pass_rate"] == 1.0
    assert report["results"][0]["exact_match"] is True
    assert len(report["checkpoint"]["model_sha256"]) == 64
    assert len(report["checkpoint"]["config_sha256"]) == 64
    assert len(report["checkpoint"]["tokenizer_sha256"]) == 64
    assert len(report["evaluation"]["dataset_sha256"]) == 64
    assert report["run"]["device"] == "cpu"
