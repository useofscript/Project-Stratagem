import json

import pytest

from stratagem_model.dataset_prep import prepare_sft_dataset


def record(user, answer, domain="general"):
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {"domain": domain, "source": "owned-test-data", "license": "user-owned"},
    }


def test_prepare_sft_dataset_deduplicates_and_writes_manifest(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        "\n".join(json.dumps(item) for item in [
            record("Write Rust.", "fn main() {}", "code"),
            record("Write Rust.", "fn main() {}", "code"),
            record("Explain gravity.", "Mass attracts mass.", "science"),
        ]) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "prepared"
    manifest = prepare_sft_dataset([source], out, validation_fraction=0.5, seed=7)
    assert manifest["source_records"] == 3
    assert manifest["unique_records"] == 2
    assert manifest["duplicates_removed"] == 1
    assert manifest["train_records"] == 1
    assert manifest["validation_records"] == 1
    assert json.loads((out / "manifest.json").read_text())["seed"] == 7
    assert len((out / "train.jsonl").read_text().splitlines()) == 1
    assert len((out / "validation.jsonl").read_text().splitlines()) == 1


def test_prepare_sft_dataset_requires_license_provenance(tmp_path):
    source = tmp_path / "source.jsonl"
    item = record("Question", "Answer")
    del item["metadata"]["license"]
    source.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata.license"):
        prepare_sft_dataset([source], tmp_path / "out")


def test_prepare_sft_dataset_rejects_no_assistant_response(tmp_path):
    source = tmp_path / "source.jsonl"
    item = record("Question", "Answer")
    item["messages"] = [{"role": "user", "content": "Question"}]
    source.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no assistant response"):
        prepare_sft_dataset([source], tmp_path / "out")


def test_prepare_sft_dataset_one_record_keeps_train_split(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(record("Question", "Answer")) + "\n", encoding="utf-8")
    manifest = prepare_sft_dataset([source], tmp_path / "out", validation_fraction=0.2)
    assert manifest["train_records"] == 1
    assert manifest["validation_records"] == 0
