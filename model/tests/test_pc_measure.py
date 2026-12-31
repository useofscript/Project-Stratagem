import json

import torch

from stratagem_model import pc_measure
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.tokenizer import ByteTokenizer


def _tiny() -> StratagemLM:
    torch.manual_seed(0)
    return StratagemLM(ModelConfig(vocab_size=ByteTokenizer.vocab_size, context_length=64, d_model=16, n_heads=2, n_layers=1)).eval()


def _save(folder, model: StratagemLM) -> None:
    folder.mkdir(parents=True)
    model.config.save(folder / "config.json")
    torch.save({"model": model.state_dict()}, folder / "model.pt")
    tokenizer = ByteTokenizer()
    tokenizer.save(folder / "tokenizer.json")


def _card(model, right, when, step, sha="abc"):
    return {"finished": when, "model": model, "card_sha256": sha, "step": step, "right": right, "total": 57,
            "loss": 2.0 - right / 100, "subjects": {"facts": {"right": right // 2, "total": 10, "loss": 1.0},
                                                    "maths": {"right": 1, "total": 8, "loss": 1.5}}}


def test_card_history_groups_by_model_and_keeps_todays_questions(tmp_path):
    path = tmp_path / "report-card.jsonl"
    rows = [_card("book", 3, "2026-12-28T10:00:00+00:00", 100, sha="old"),
            _card("book", 5, "2026-12-29T10:00:00+00:00", 200), _card("chat", 7, "2026-12-29T11:00:00+00:00", 50),
            _card("book", 9, "2026-12-30T10:00:00+00:00", 300), _card("book", 8, "2026-12-30T12:00:00+00:00", 400)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    history = pc_measure.card_history(path)
    book = history["models"]["book"]
    assert book["cards"] == 4 and book["same_questions"] == 3
    assert book["first"]["right"] == 5 and book["best"]["right"] == 9 and book["latest"]["right"] == 8
    assert history["models"]["chat"]["cards"] == 1
    markdown = pc_measure.summary_markdown({"measured": "2026-12-31T01:00:00+00:00", "history": history})
    assert "Report card history: book" in markdown and "| Facts | Maths |" in markdown and "8/57 (14%)" in markdown


def test_no_history_file_is_fine(tmp_path):
    history = pc_measure.card_history(tmp_path / "missing.jsonl")
    assert history["models"] == {}
    assert "No report cards found yet" in pc_measure.summary_markdown({"measured": "2026-12-31T01:00:00",
                                                                        "history": history})


def test_finds_saved_models_and_the_one_the_app_uses(tmp_path):
    assert pc_measure.app_model(tmp_path) is None
    for name in ("stratagem-bpe", "stratagem-bpe-trial"):
        (tmp_path / "checkpoints" / name).mkdir(parents=True)
        (tmp_path / "checkpoints" / name / "model.pt").write_bytes(b"x")
    assert [name for name, _, _ in pc_measure.saved_models(tmp_path)] == ["stratagem-bpe", "stratagem-bpe-trial"]
    assert pc_measure.app_model(tmp_path) == "stratagem-bpe"


def test_training_stand_in_steps_aside_only_when_asked(tmp_path):
    model = _tiny()
    for steps_aside in (False, True):
        result = pc_measure.time_with_training(model, ByteTokenizer(), steps_aside=steps_aside, answer_tokens=8)
        stand_in = result["stand_in"]
        assert stand_in["error"] is None and stand_in["steps"] >= 2
        assert (stand_in["times_stepped_aside"] > 0) is steps_aside
        assert set(result["chats"]) == {"short chat", "long chat, cut to fit"}
        assert result["through_server"]["first_word_seconds"] >= 0
    # the timed model is untouched: still in eval mode with no gradients
    assert not model.training and all(p.grad is None for p in model.parameters())


def test_measure_speed_times_every_saved_model_and_writes_a_page(tmp_path):
    _save(tmp_path / "checkpoints" / "stratagem-chat", _tiny())
    (tmp_path / "checkpoints" / "stratagem-bpe").mkdir(parents=True)
    (tmp_path / "checkpoints" / "stratagem-bpe" / "model.pt").write_bytes(b"broken")
    speed = pc_measure.measure_speed(tmp_path, answer_tokens=8, device="cpu", log=lambda _: None)
    assert speed["app_model"] == "stratagem-chat"
    chat = speed["models"]["stratagem-chat"]
    assert "idle" in chat and "training_steps_aside" in chat and "training_never_steps_aside" in chat
    assert "error" in speed["models"]["stratagem-bpe"]
    markdown = pc_measure.summary_markdown({"measured": "2026-12-31T01:00:00", "speed": speed,
                                            "history": pc_measure.card_history(tmp_path / "none.jsonl")})
    assert "training steps aside (chat goes first)" in markdown and "Couldn't time the book-and-code model" in markdown
