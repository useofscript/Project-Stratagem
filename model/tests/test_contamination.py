import json

import pytest

from stratagem_model.contamination import check_contamination, main, normalize_words, read_documents

LONG = (
    "The quick brown fox jumps over the lazy dog while the farmer watches from "
    "the old wooden porch and drinks his morning coffee slowly"
)


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_normalization_ignores_case_and_punctuation():
    assert normalize_words("Hello, WORLD!  hello\tworld") == ["hello", "world", "hello", "world"]


def test_text_files_split_into_documents_at_blank_lines(tmp_path):
    path = _write(tmp_path / "eval.txt", "first doc\nstill first\n\n\nsecond doc\n")
    documents = list(read_documents(path))
    assert [d.location for d in documents] == ["line 1", "line 5"]
    assert documents[0].text == "first doc\nstill first\n"


def test_copied_evaluation_text_is_flagged_and_clean_text_is_not(tmp_path):
    train = _write(tmp_path / "train.txt", "Some unrelated opening.\n\n" + LONG + " and then it rains.\n")
    evaluation = _write(
        tmp_path / "eval.txt",
        LONG.upper() + "!\n\n"
        + "A completely different sentence about compilers, linkers, registers and memory "
        "allocation strategies used by modern operating systems today.\n",
    )
    report = check_contamination([train], [evaluation], n=8, threshold=0.5)
    assert report["evaluation_documents"] == 2
    assert report["flagged_documents"] == 1
    finding = report["flagged"][0]
    assert finding["location"] == "line 1"
    assert finding["overlap"] == 1.0 and not finding["exact_match"]


def test_short_documents_use_exact_match(tmp_path):
    train = _write(tmp_path / "train.txt", "What is two plus two?\n")
    evaluation = _write(tmp_path / "eval.txt", "what is TWO plus two\n\nwhat is three plus three\n")
    report = check_contamination([train], [evaluation], n=13)
    assert report["flagged_documents"] == 1
    assert report["flagged"][0]["exact_match"] is True
    assert report["flagged"][0]["ngrams"] == 0


def test_jsonl_conversations_include_messages_and_tool_calls(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"messages": [
        {"role": "user", "content": "Read the file"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "name": "read_file", "arguments": {"path": "/srv/notes/project/plan.md"}}
        ]},
    ]}) + "\n", encoding="utf-8")
    evaluation = _write(tmp_path / "eval.txt", "read_file path srv notes project plan md\n")
    report = check_contamination([train], [evaluation], n=4)
    assert report["flagged_documents"] == 1


def test_same_file_cannot_be_training_and_evaluation(tmp_path):
    path = _write(tmp_path / "data.txt", LONG)
    with pytest.raises(ValueError, match="both training and evaluation"):
        check_contamination([path], [path])


def test_invalid_jsonl_reports_location(tmp_path):
    bad = _write(tmp_path / "train.jsonl", '{"messages": []}\nnot json\n')
    evaluation = _write(tmp_path / "eval.txt", LONG)
    with pytest.raises(ValueError, match="train.jsonl:2: invalid JSON"):
        check_contamination([bad], [evaluation])


def test_cli_writes_report_and_can_fail(tmp_path, capsys):
    train = _write(tmp_path / "train.txt", LONG)
    evaluation = _write(tmp_path / "eval.txt", LONG)
    report_path = tmp_path / "report.json"
    args = ["--train", str(train), "--eval", str(evaluation), "--report", str(report_path)]
    assert main(args) == 0
    assert main([*args, "--fail-on-contamination"]) == 1
    assert json.loads(report_path.read_text(encoding="utf-8"))["flagged_documents"] == 1
    assert "exact copy" in capsys.readouterr().out
