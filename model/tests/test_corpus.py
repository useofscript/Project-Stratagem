import json

import pytest

from stratagem_model.corpus import prepare_corpus


def test_prepare_corpus_converts_sysfix_records(tmp_path):
    source = tmp_path / "corpus_network2.jsonl"
    source.write_text(
        json.dumps({"user": "How do I check DNS?", "fyxa": "Use resolvectl status.", "reward": 1.0}) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "corpus.txt"

    report = prepare_corpus([source], output)

    assert report["accepted"] == 1
    assert report["rejected"] == 0
    content = output.read_text(encoding="utf-8")
    assert "### User\nHow do I check DNS?" in content
    assert "### Assistant\nUse resolvectl status." in content
    assert (tmp_path / "corpus.txt.report.json").is_file()


def test_prepare_corpus_deduplicates_and_filters_low_reward(tmp_path):
    source = tmp_path / "examples.jsonl"
    rows = [
        {"user": "Question", "fyxa": "A sufficiently useful answer.", "reward": 1.0},
        {"user": " question ", "fyxa": "A sufficiently useful answer.", "reward": 1.0},
        {"user": "Low quality", "fyxa": "Weak answer", "reward": 0.2},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = prepare_corpus([source], tmp_path / "out.txt")
    assert report["accepted"] == 1
    assert report["rejected"] == 2


def test_prepare_corpus_rejects_high_risk_commands_by_default(tmp_path):
    source = tmp_path / "danger.jsonl"
    source.write_text(
        json.dumps({"user": "Fix firewall", "fyxa": "Run sudo iptables -F to clear all rules.", "reward": 1.0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No training examples"):
        prepare_corpus([source], tmp_path / "out.txt")


def test_prepare_corpus_can_report_invalid_lines(tmp_path):
    source = tmp_path / "mixed.jsonl"
    source.write_text(
        "not-json\n" + json.dumps({"user": "Q", "fyxa": "A", "reward": 1.0}),
        encoding="utf-8",
    )
    report = prepare_corpus([source], tmp_path / "out.txt")
    assert report["accepted"] == 1
    assert report["rejected"] == 1
