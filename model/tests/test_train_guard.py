import json
import math

import pytest

from stratagem_model import train_guard
from stratagem_model.train import SpikeGuard


def write_history(path, losses, kind="text"):
    with path.open("w", encoding="utf-8") as stream:
        for loss in losses:
            stream.write(json.dumps({"kind": kind, "status": "success", "end_loss": loss}) + "\n")
        stream.write(json.dumps({"kind": "chat", "status": "success", "end_loss": 3.2}) + "\n")


def make_run(directory, config=None, tag="weights"):
    directory.mkdir(parents=True)
    (directory / "model.pt").write_text(tag)
    (directory / "training_state.pt").write_text("state")
    (directory / "config.json").write_text(json.dumps(config or {"d_model": 640}))
    (directory / "tokenizer.json").write_text("{}")


def test_dec25_divergence_is_detected_and_a_normal_session_is_not():
    healthy = [0.86, 0.83, 0.85, 0.80, 0.86, 0.84, 0.86, 0.85, 0.90, 0.85, 0.80, 1.14]
    broken = [3.18, 2.93, 3.06, 3.14, 3.14]
    usual = train_guard.usual_loss(healthy + broken)
    assert usual < 0.9
    assert train_guard.diverged(3.24, usual)
    assert not train_guard.diverged(0.95, usual)
    assert not train_guard.diverged(5.0, None)  # too little history to judge


def test_before_moves_broken_run_aside_and_restores_the_good_copy(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "stratagem-60m"
    make_run(checkpoint, tag="broken")
    make_run(tmp_path / "checkpoints" / "stratagem-60m-good", tag="good")
    history = tmp_path / "sessions.jsonl"
    write_history(history, [0.85] * 10 + [3.2])
    result = train_guard.before(checkpoint, history)
    assert result["action"] == "restore"
    assert result["init_from"].endswith("stratagem-60m-good")
    assert not checkpoint.exists()
    broken = tmp_path / "checkpoints" / result["moved_broken_run_to"].split("/")[-1].split("\\")[-1]
    assert (broken / "model.pt").read_text() == "broken"


def test_before_falls_back_to_the_picture_snapshot_of_the_same_size(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "stratagem-60m"
    make_run(checkpoint)
    snapshot = tmp_path / "checkpoints" / "vision-lm-snapshot"
    make_run(snapshot)
    history = tmp_path / "sessions.jsonl"
    write_history(history, [0.85] * 10 + [3.2])
    assert train_guard.before(checkpoint, history, snapshot)["init_from"] == str(snapshot)


def test_before_does_nothing_without_a_usable_copy_or_when_healthy(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "stratagem-60m"
    make_run(checkpoint)
    other_size = tmp_path / "checkpoints" / "vision-lm-snapshot"
    make_run(other_size, config={"d_model": 256})
    history = tmp_path / "sessions.jsonl"
    write_history(history, [0.85] * 10 + [3.2])
    result = train_guard.before(checkpoint, history, other_size)
    assert result["action"] == "continue" and "no good copy" in result["warning"]
    assert checkpoint.exists()
    write_history(history, [0.85] * 10 + [0.9])
    assert train_guard.before(checkpoint, history)["action"] == "continue"


def test_after_keeps_a_good_copy_only_when_the_loss_looks_normal(tmp_path):
    checkpoint = tmp_path / "stratagem-60m"
    make_run(checkpoint, tag="v1")
    history = tmp_path / "sessions.jsonl"
    write_history(history, [0.85] * 10)
    assert train_guard.after(checkpoint, history, 0.9)["healthy"]
    assert (tmp_path / "stratagem-60m-good" / "model.pt").read_text() == "v1"
    (checkpoint / "model.pt").write_text("v2-broken")
    assert not train_guard.after(checkpoint, history, 3.0)["healthy"]
    assert (tmp_path / "stratagem-60m-good" / "model.pt").read_text() == "v1"


def test_spike_guard_skips_only_far_larger_gradients_after_settling():
    guard = SpikeGuard(8.0, warmup=5)
    for _ in range(5):
        assert guard.limit() is None
        guard.record(0.5)
    assert guard.limit() == pytest.approx(max(1.0, 0.5 * 8.0))
    guard.record(2000.0)
    assert guard.skipped == 1
    assert guard.limit() < 5.0  # one spike barely moves the average
    guard.record(0.6)
    assert guard.skipped == 1
    assert SpikeGuard(0).limit() is None


def test_before_stops_going_back_once_three_broken_runs_are_kept(tmp_path):
    checkpoint = tmp_path / "checkpoints" / "stratagem-60m"
    make_run(checkpoint)
    make_run(tmp_path / "checkpoints" / "stratagem-60m-good")
    for index in range(3):
        make_run(tmp_path / "checkpoints" / f"stratagem-60m-broken-{index}")
    history = tmp_path / "sessions.jsonl"
    write_history(history, [0.85] * 10 + [3.2])
    result = train_guard.before(checkpoint, history)
    assert result["action"] == "continue"
    assert "already kept" in result["warning"]
    assert checkpoint.exists()


def test_long_broken_stretch_still_counts_as_broken():
    # Even after 150 bad sessions, the historical healthy baseline must not drift.
    usual = train_guard.usual_loss([0.85] * 12 + [3.1] * 150)
    assert usual < 1.0
    assert train_guard.diverged(3.2, usual)


def test_runs_are_judged_only_against_their_own_sessions(tmp_path):
    # The word-piece model's error score is per piece (about 3) while the old
    # letter model's was per letter (about 0.85); mixing them would call every
    # new session broken.
    history = tmp_path / "sessions.jsonl"
    rows = [{"kind": "text", "status": "success", "end_loss": 0.85} for _ in range(10)]
    rows += [{"kind": "text", "status": "success", "end_loss": 3.4 - i * 0.05, "model": "stratagem-bpe"} for i in range(8)]
    history.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert train_guard.text_losses(history, "stratagem-60m") == [0.85] * 10
    assert len(train_guard.text_losses(history, "stratagem-bpe")) == 8
    checkpoint = tmp_path / "checkpoints" / "stratagem-bpe"
    make_run(checkpoint)
    assert train_guard.before(checkpoint, history)["action"] == "continue"
    assert train_guard.after(checkpoint, history, 3.1)["healthy"] is True


def test_after_does_not_replace_good_checkpoint_after_long_divergence(tmp_path):
    checkpoint = tmp_path / "stratagem-60m"
    make_run(checkpoint, tag="new-broken")
    good = tmp_path / "stratagem-60m-good"
    make_run(good, tag="known-good")
    history = tmp_path / "sessions.jsonl"
    write_history(history, [0.85] * 12 + [3.2] * 150)

    result = train_guard.after(checkpoint, history, 3.2)

    assert not result["healthy"]
    assert (good / "model.pt").read_text() == "known-good"


def test_a_fresh_run_that_is_still_learning_is_not_called_broken():
    # A new run's error score falls fast at first; best-sessions baseline must
    # not flag the normal early sessions.
    losses = [6.1, 4.8, 4.1, 3.8, 3.6, 3.5, 3.4, 3.35]
    for index in range(5, len(losses)):
        assert not train_guard.diverged(losses[index], train_guard.usual_loss(losses[:index]))
