import gzip
import json

import torch

from stratagem_model import ModelConfig, StratagemLM, chat_session
from stratagem_model.tokenizer import ByteTokenizer


def _base(root):
    torch.manual_seed(0)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=128, d_model=16, n_heads=2, n_layers=1))
    base = root / "checkpoints" / chat_session.BASE_NAME
    base.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "config": model.config.__dict__}, base / "model.pt")
    model.config.save(base / "config.json")
    ByteTokenizer().save(base / "tokenizer.json")


def _trees(path, count=60):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for i in range(count):
            stream.write(json.dumps({"message_tree_id": f"t{i}", "prompt": {
                "role": "prompter", "text": f"Say {i}.", "lang": "en", "replies": [
                    {"role": "assistant", "text": f"I say {i}. Done.", "lang": "en", "rank": 0, "replies": []}]}}) + "\n")


def _session(root, trees):
    return chat_session.run_session(root, minutes=5, steps=4, context=128, batch_size=2, grad_accum=1,
                                    learning_rate=1e-3, warmup=1, eval_every=2, trees=trees,
                                    log_path=root / "logs" / "chat.log", min_base_steps=0)


def test_session_builds_data_trains_keeps_model_and_samples(tmp_path):
    _base(tmp_path)
    trees = tmp_path / "trees.jsonl.gz"
    _trees(trees)
    result = _session(tmp_path, trees)
    assert result["status"] == "success" and result["steps_completed"] == 4
    assert result["kept_new_model"] is True and result["data"]["built_now"] is True
    chat = tmp_path / "checkpoints" / chat_session.CHAT_NAME
    assert (chat / "model.pt").is_file() and (chat / "chat_session.json").is_file()
    assert len(result["samples"]) == len(chat_session.TOOL_QUESTIONS) + len(chat_session.SAMPLE_QUESTIONS) + 2
    assert all("expected" in s for s in result["samples"][-2:])
    assert result["heldout_start"] is not None and result["train_loss_end"] is not None

    again = _session(tmp_path, trees)
    assert again["data"]["built_now"] is False
    previous = tmp_path / "checkpoints" / chat_session.PREVIOUS_NAME
    assert again["kept_new_model"] == previous.exists()


def test_should_keep_compares_held_out_scores(tmp_path):
    current = tmp_path / "chat"
    assert chat_session.should_keep({"best_validation_loss": 1.0}, current, "v1")[0]
    current.mkdir()
    (current / "sft_report.json").write_text(json.dumps({"best_validation_loss": 1.0}))
    (current / "chat_session.json").write_text(json.dumps({"validation_sha256": "v1"}))
    assert chat_session.should_keep({"best_validation_loss": 0.9}, current, "v1")[0]
    assert not chat_session.should_keep({"best_validation_loss": 1.1}, current, "v1")[0]
    assert chat_session.should_keep({"best_validation_loss": 1.1}, current, "v2")[0]


def test_train_losses_reads_first_and_last():
    log = "step 1/4 | assistant-token loss 5.0 | lr 1e-3\nother\nstep 4/4 | assistant-token loss 2.5 | lr 1e-4\n"
    assert chat_session.train_losses(log) == (5.0, 2.5)
    assert chat_session.train_losses("") == (None, None)


def test_new_word_splitter_replaces_the_old_chat_model_and_picks_the_new_base(tmp_path):
    current = tmp_path / "chat"
    current.mkdir()
    (current / "sft_report.json").write_text(json.dumps({"best_validation_loss": 0.7}))
    (current / "chat_session.json").write_text(json.dumps({"validation_sha256": "v1", "tokenizer_sha256": "old"}))
    keep, reason = chat_session.should_keep({"best_validation_loss": 2.5}, current, "v1", "new")
    assert keep and "word splitter" in reason
    assert not chat_session.should_keep({"best_validation_loss": 2.5}, current, "v1", "old")[0]

    checkpoints = tmp_path / "checkpoints"
    (checkpoints / chat_session.LEGACY_BASE_NAME).mkdir(parents=True)
    (checkpoints / chat_session.LEGACY_BASE_NAME / "model.pt").write_text("x")
    assert chat_session.pick_base(checkpoints).name == chat_session.LEGACY_BASE_NAME
    (checkpoints / chat_session.BASE_NAME).mkdir()
    (checkpoints / chat_session.BASE_NAME / "model.pt").write_text("x")
    assert chat_session.pick_base(checkpoints).name == chat_session.BASE_NAME


def test_chat_waits_for_the_word_piece_model_and_keeps_the_old_chat_model(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    for name in (chat_session.LEGACY_BASE_NAME, chat_session.BASE_NAME):
        (checkpoints / name).mkdir(parents=True)
        (checkpoints / name / "model.pt").write_text("x")
    history = tmp_path / "logs" / "sessions.jsonl"
    history.parent.mkdir()
    history.write_text(json.dumps({"kind": "text", "status": "success", "model": chat_session.BASE_NAME,
                                   "end_step": 929}) + "\n")
    assert chat_session.pick_base(checkpoints, history).name == chat_session.LEGACY_BASE_NAME
    result = chat_session.run_session(tmp_path, minutes=5, steps=1, context=None, batch_size=2, grad_accum=1,
                                      learning_rate=1e-3, warmup=1, eval_every=1)
    assert result["status"] == "skipped" and "929" in result["note"]
    with history.open("a") as stream:
        stream.write(json.dumps({"kind": "text", "status": "success", "model": chat_session.BASE_NAME,
                                 "end_step": 25000}) + "\n")
    assert chat_session.pick_base(checkpoints, history).name == chat_session.BASE_NAME

    # The old splitter's last chat model is set aside for good, not into the
    # "previous" slot that later sessions replace.
    current = checkpoints / chat_session.CHAT_NAME
    current.mkdir()
    (current / "chat_session.json").write_text(json.dumps({"tokenizer_sha256": "letters"}))
    work = tmp_path / "work"
    work.mkdir()
    for name in chat_session.KEPT_FILES:
        (work / name).write_text("new")
    chat_session.promote(work, checkpoints, {"tokenizer_sha256": "pieces"})
    kept = list(checkpoints.glob(chat_session.CHAT_NAME + "-before-*"))
    assert len(kept) == 1 and json.loads((kept[0] / "chat_session.json").read_text())["tokenizer_sha256"] == "letters"
    assert not (checkpoints / chat_session.PREVIOUS_NAME).exists()


def test_session_practises_on_likes_and_runs_the_preference_step(tmp_path, monkeypatch):
    from stratagem_model import preferences

    monkeypatch.setattr(preferences, "MIN_LIKES", 3)
    _base(tmp_path)
    trees = tmp_path / "trees.jsonl.gz"
    _trees(trees)
    ratings = []
    for i in range(4):
        question = [{"role": "user", "content": f"Name colour number {i}"}]
        ratings.append({"id": f"l{i}", "chat": "c", "liked": True, "messages": question, "answer": "Blue.", "when": 1})
        ratings.append({"id": f"d{i}", "chat": "c", "liked": False, "messages": question, "answer": "Rock.", "when": 1})
    path = tmp_path / "ratings.json"
    path.write_text(json.dumps({"format": 1, "use_for_training": True, "ratings": ratings}), encoding="utf-8")

    result = chat_session.run_session(tmp_path, minutes=5, steps=4, context=128, batch_size=2, grad_accum=1,
                                      learning_rate=1e-3, warmup=1, eval_every=2, trees=trees,
                                      log_path=tmp_path / "logs" / "chat.log", min_base_steps=0, ratings=path)
    assert result["status"] == "success"
    assert result["likes"]["status"] == "ready" and result["likes"]["pairs"] == 4
    assert "Practised on 4 liked answers" in result["likes_note"]
    train = (tmp_path / "chat-likes" / "train-with-likes.jsonl").read_text(encoding="utf-8")
    assert train.count('"Blue."') == 4 * preferences.LIKE_COPIES and '"Rock."' not in train
    step = result["preference_step"]
    assert step is not None and "error" not in step and step["pairs"] == 4
    assert "preference step" in (tmp_path / "logs" / "chat.log").read_text(encoding="utf-8")
    meta = json.loads((tmp_path / "checkpoints" / chat_session.CHAT_NAME / "chat_session.json").read_text())
    assert meta["liked_answers"] == 4


def test_session_without_ratings_file_trains_as_before(tmp_path):
    _base(tmp_path)
    trees = tmp_path / "trees.jsonl.gz"
    _trees(trees)
    result = _session(tmp_path, trees)
    assert result["likes"]["status"] == "missing" and result["preference_step"] is None
