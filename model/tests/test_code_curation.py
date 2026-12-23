import hashlib
import json

import pytest

from stratagem_model.code_curation import curate_code_repairs


def write_inputs(tmp_path, *, passed=True):
    tasks = tmp_path / "tasks.jsonl"
    task = {
        "id": "add", "language": "python",
        "prompt": "Implement add(a, b).",
        "tests": "assert add(2, 3) == 5",
    }
    raw_tasks = (json.dumps(task) + "\n").encode()
    tasks.write_bytes(raw_tasks)
    candidate = "def add(a, b):\n    return a + b\n"
    candidate_hash = hashlib.sha256(candidate.encode()).hexdigest()
    report = tmp_path / "repair.json"
    report.write_text(json.dumps({
        "evaluation": {"dataset_sha256": hashlib.sha256(raw_tasks).hexdigest()},
        "checkpoint": {"model_sha256": "a" * 64},
        "results": [{
            "id": "add", "passed": passed,
            "attempts": [{
                "attempt": 1, "passed": passed,
                "source": candidate, "source_sha256": candidate_hash,
            }],
        }],
    }), encoding="utf-8")
    approvals = tmp_path / "approved.txt"
    approvals.write_text("add\n", encoding="utf-8")
    return tasks, report, approvals


def test_curates_only_approved_passing_candidate_with_provenance(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    output = tmp_path / "review" / "curated.jsonl"
    manifest = curate_code_repairs(
        tasks, report, approvals, output,
        source="user-owned-project", license_name="user-owned",
    )
    record = json.loads(output.read_text(encoding="utf-8"))
    assert manifest["records"] == 1
    assert record["messages"][1]["content"].startswith("def add")
    metadata = record["metadata"]
    assert metadata["source"] == "user-owned-project"
    assert metadata["license"] == "user-owned"
    assert metadata["curation"]["human_approved"] is True
    assert metadata["curation"]["checkpoint_model_sha256"] == "a" * 64
    assert "training_action" in manifest
    assert "not ingested automatically" in manifest["training_action"]
    assert output.with_suffix(".jsonl.manifest.json").is_file()


def test_rejects_report_for_different_task_dataset(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    tasks.write_text(tasks.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="owned", license_name="user-owned",
        )


def test_rejects_heldout_task_id_overlap(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(tasks.read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="owned", license_name="user-owned", heldout_paths=[heldout],
        )


def test_rejects_identical_heldout_task_even_with_different_id(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    original = json.loads(tasks.read_text())
    original["id"] = "heldout-copy"
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(json.dumps(original) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="held-out"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="owned", license_name="user-owned", heldout_paths=[heldout],
        )


def test_rejects_non_passing_result(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path, passed=False)
    with pytest.raises(ValueError, match="passing"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="owned", license_name="user-owned",
        )


def test_rejects_candidate_hash_mismatch(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    data = json.loads(report.read_text())
    data["results"][0]["attempts"][0]["source"] = "tampered"
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="owned", license_name="user-owned",
        )


def test_requires_explicit_provenance(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    with pytest.raises(ValueError, match="source and license"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="", license_name="",
        )


def test_refuses_to_overwrite_existing_artifact_without_force(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    output = tmp_path / "existing.jsonl"
    output.write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        curate_code_repairs(
            tasks, report, approvals, output,
            source="owned", license_name="user-owned",
        )
    assert output.read_text(encoding="utf-8") == "keep me"


def test_rejects_repair_language_mismatch(tmp_path):
    tasks, report, approvals = write_inputs(tmp_path)
    data = json.loads(report.read_text())
    data["results"][0]["language"] = "rust"
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="language"):
        curate_code_repairs(
            tasks, report, approvals, tmp_path / "out.jsonl",
            source="owned", license_name="user-owned",
        )
