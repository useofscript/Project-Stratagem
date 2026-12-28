import json
import os

import pytest
import torch

from stratagem_model import report_card, session_report
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.report_card import (
    CardError, LeakFinder, LeakScan, check_reply, check_text, drop_leaks, has_number, load_card, render,
    session_card, take,
)
from stratagem_model.tokenizer import ByteTokenizer


def write_card(path, *items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def tiny_checkpoint(directory, context=256):
    torch.manual_seed(3)
    directory.mkdir(parents=True, exist_ok=True)
    config = ModelConfig(vocab_size=259, context_length=context, d_model=16, n_heads=2, n_layers=1)
    config.save(directory / "config.json")
    ByteTokenizer().save(directory / "tokenizer.json")
    torch.save({"model": StratagemLM(config).state_dict()}, directory / "model.pt")
    return directory


def test_the_shipped_card_is_valid_and_covers_every_subject():
    questions, digest = load_card()
    assert len(digest) == 64
    assert len(questions) >= 50
    assert {item["category"] for item in questions} == set(report_card.SUBJECTS)


@pytest.mark.parametrize("item, message", [
    ({"id": "a", "category": "history", "question": "q", "answer": "a", "any": ["a"]}, "category"),
    ({"id": "a", "category": "facts", "question": "q", "answer": "a"}, "needs a check"),
    ({"id": "a", "category": "facts", "question": "q", "answer": "", "any": ["a"]}, "reference answer"),
    ({"id": "a", "category": "tools", "question": "q", "answer": {"name": "calculator"}, "tool": "calculator",
      "tools": ["get_time"]}, "one of the tools"),
    ({"id": "a", "category": "tools", "question": "q", "answer": "x", "tool": "nope", "tools": ["nope"]},
     "unknown tool"),
])
def test_broken_questions_are_refused(tmp_path, item, message):
    with pytest.raises(CardError, match=message):
        load_card(write_card(tmp_path / "card.jsonl", item))


def test_numbers_must_stand_on_their_own():
    assert has_number("12 times 7 is 84.", "84")
    assert not has_number("It is 184.", "84")
    assert not has_number("12-7 = 5", "84")
    assert has_number("about 1,084 of them", "1084")
    assert has_number("0.7 is bigger", "0.7")
    assert not has_number("0.75", "0.7")


def test_text_checks():
    assert check_text({"any": ["Pacific"]}, "The pacific ocean.")
    assert not check_text({"any": ["end"]}, "it is endless")  # whole words only
    assert check_text({"order": ["apple", "mango", "pear"]}, "apple, mango, pear")
    assert not check_text({"order": ["apple", "mango", "pear"]}, "pear, apple, mango")
    assert not check_text({"any": ["yes"], "none": ["no"]}, "yes and no")
    assert check_text({"all": ["def greet", "return"]}, "def greet():\n    return 'hello'")


def test_tool_checks():
    item = {"tool": "calculator", "args_contain": {"expression": ["46", "13"]}}
    assert check_reply(item, None, [{"name": "calculator", "arguments": {"expression": "46*13"}}])
    assert not check_reply(item, None, [{"name": "calculator", "arguments": {"expression": "46-1"}}])
    assert not check_reply(item, "598", None)
    loose = {"tool": "find_tools", "args_any": True, "args_contain": {"query": ["convert", "unit"]}}
    assert check_reply(loose, None, [{"name": "find_tools", "arguments": {"query": "units"}}])
    assert check_reply({"no_tool": True, "any": ["rain"]}, "Rain falls.", None)
    assert not check_reply({"no_tool": True, "any": ["rain"]}, None, [{"name": "get_time", "arguments": {}}])


def test_leak_finder_and_drop_leaks():
    questions, _ = load_card()
    finder = LeakFinder(questions)
    planted = "Some book text. Which planet is closest to the Sun? Mercury is the planet closest to the Sun."
    assert "facts-01" in finder.find(planted)
    assert not finder.find("Mercury is a planet. The Sun is a star.")
    records = [{"messages": [{"role": "user", "content": "Which planet is closest to the Sun?"},
                             {"role": "assistant", "content": "Mercury is the planet closest to the Sun."}]},
               {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}]
    kept, dropped = drop_leaks(records)
    assert dropped == 1 and kept == records[1:]


def test_generated_tool_practice_never_contains_a_test_question():
    from stratagem_model import tool_data

    finder = LeakFinder(load_card()[0])
    for seed in (1337, 4242):
        for record in tool_data.generate(3000, context=512, seed=seed):
            assert not finder.find(report_card._record_text(record)), record


def test_leak_scan_works_a_bit_at_a_time_and_restarts_when_a_file_changes(tmp_path):
    questions, digest = load_card()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("filler line\n" * 5000 + "Divide 56 by 8. 56 divided by 8 is 7.\n", encoding="utf-8")
    state = tmp_path / "logs" / "scan.json"
    first = LeakScan(questions, digest, state).run([corpus], seconds=0, chunk_bytes=1024)
    assert not first["complete"] and 0 < first["checked_bytes"] < first["bytes"]
    done = LeakScan(questions, digest, state).run([corpus], seconds=30, chunk_bytes=1024)
    assert done["complete"] and done["leaked"] == {"maths-04": ["corpus.txt"]}
    corpus.write_text("new text only\n", encoding="utf-8")
    os.utime(corpus, ns=(1, 1))
    assert LeakScan(questions, digest, state).run([corpus], seconds=30)["leaked"] == {}


def test_training_files_skip_logs_checkpoints_and_validation(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATAGEM_CORPUS_PATH", raising=False)
    for name in ("corpus.txt", "chat/train.jsonl", "chat/validation.jsonl", "logs/report-card.jsonl",
                 "checkpoints/x/notes.txt", "maths/maths.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x", encoding="utf-8")
    names = sorted(path.relative_to(tmp_path).as_posix() for path in report_card.training_files(tmp_path))
    assert names == ["chat/train.jsonl", "corpus.txt", "maths/maths.txt"]


def test_take_scores_a_checkpoint_and_leaves_leaked_questions_out(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path / "model")
    card = take(checkpoint, device="cpu", leaked=["facts-01"], max_tokens=4)
    questions, _ = load_card()
    assert card["total"] == len(questions) - 1 and card["left_out"] == ["facts-01"]
    assert set(card["subjects"]) == set(report_card.SUBJECTS)
    assert card["loss"] is not None and card["loss"] > 0
    assert all(isinstance(result["passed"], bool) for result in card["results"])


def test_render_compares_with_the_same_model_only():
    card = {"card_sha256": "abc", "right": 3, "total": 10, "loss": 2.0, "left_out": [],
            "subjects": {"maths": {"right": 3, "total": 10, "loss": 2.0}},
            "results": [{"question": "What is half of 90?", "said": "45", "passed": True}]}
    earlier = [{"model": "chat", "card_sha256": "abc", "right": 9, "total": 10, "loss": 0.5, "subjects": {}},
               {"model": "book", "card_sha256": "abc", "right": 1, "total": 10, "loss": 2.5,
                "subjects": {"maths": {"right": 1, "total": 10, "loss": 2.5}}}]
    text = render(card, "book", earlier)
    assert "3 of 10 right (30%)" in text and "Last time: 1 of 10 right" in text
    assert "| Maths | 3 of 10 | 1 of 10 | 2.00 (better) |" in text
    assert "10% → 30%" in text


def test_session_card_saves_history_and_shows_on_the_session_page(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATAGEM_CORPUS_PATH", raising=False)
    monkeypatch.setattr(report_card, "MAX_TOKENS", 2)
    root = tmp_path / "StratagemTraining"
    checkpoint = tiny_checkpoint(root / "checkpoints" / "stratagem-60m")
    (root / "corpus.txt").write_text("How many legs does a spider have? A spider has eight legs.\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("GITHUB_WORKSPACE", str(workspace))
    entry = {"kind": "text", "status": "success", "start_step": 0, "end_step": 7, "start_loss": 3, "end_loss": 2}
    report = session_report.build(entry, root / "logs" / "sessions.jsonl", sample_from=checkpoint,
                                  sampler=lambda path: [])
    assert "### Report card: book-and-code model" in report
    assert "Left out because they were found in the training text: facts-04." in report
    row = json.loads((root / "logs" / "report-card.jsonl").read_text(encoding="utf-8"))
    assert row["model"] == "book" and row["step"] == 7
    saved = json.loads((workspace / "report-card.json").read_text(encoding="utf-8"))
    assert saved["leak_scan"]["complete"]
    history = (root / "logs" / "sessions.jsonl").read_text(encoding="utf-8")
    assert "Report card" not in history  # the card has its own history file


def test_a_broken_report_card_never_fails_the_session_report(tmp_path):
    checkpoint = tiny_checkpoint(tmp_path / "checkpoints" / "stratagem-60m")

    def broken(*args):
        raise RuntimeError("out of memory")

    entry = {"kind": "text", "status": "success", "end_step": 1}
    report = session_report.build(entry, tmp_path / "logs" / "sessions.jsonl", sample_from=checkpoint,
                                  sampler=lambda path: [], grader=broken)
    assert "(No report card this time: RuntimeError: out of memory.)" in report


def test_session_card_is_quick_enough(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATAGEM_CORPUS_PATH", raising=False)
    root = tmp_path / "root"
    checkpoint = tiny_checkpoint(root / "checkpoints" / "stratagem-chat")
    text = session_card(root, checkpoint, "chat")
    assert "chat model (the one the app uses)" in text
