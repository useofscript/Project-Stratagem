import json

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


# --- Checkpoints cut short by a restart or power cut ---------------------

def write_zip_pt(path, payload=b"weights" * 1000):
    """A file shaped like a real torch.save checkpoint (a zip archive)."""
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", payload)


def make_zip_run(directory, tag="good", config=None):
    directory.mkdir(parents=True)
    write_zip_pt(directory / "model.pt", tag.encode() * 500)
    write_zip_pt(directory / "training_state.pt", b"state-" + tag.encode() * 500)
    (directory / "config.json").write_text(json.dumps(config or {"d_model": 640}))
    (directory / "tokenizer.json").write_text("{}")


def cut_short(path, keep=0.5):
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * keep)])


def test_damaged_files_spots_cut_short_and_blank_files_but_not_healthy_ones(tmp_path):
    run = tmp_path / "stratagem-bpe"
    make_zip_run(run)
    assert train_guard.damaged_files(run) == []
    cut_short(run / "training_state.pt")
    assert train_guard.damaged_files(run) == ["training_state.pt"]
    (run / "model.pt").write_bytes(b"\x00" * 4096)  # what a lost write looks like
    (run / "config.json").write_text('{"d_model": 6')
    assert set(train_guard.damaged_files(run)) == {"model.pt", "training_state.pt", "config.json"}
    (run / "tokenizer.json").write_bytes(b"")
    assert "tokenizer.json" in train_guard.damaged_files(run)


def test_files_that_are_not_zip_archives_are_left_alone(tmp_path):
    # Older test runs and other formats must never be moved aside by mistake.
    run = tmp_path / "stratagem-60m"
    make_run(run)  # plain text stand-ins for model.pt and training_state.pt
    assert train_guard.damaged_files(run) == []


def test_before_puts_the_good_copy_back_when_the_checkpoint_was_cut_short(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "stratagem-bpe"
    make_zip_run(checkpoint, tag="latest")
    make_zip_run(checkpoints / "stratagem-bpe-good", tag="good")
    cut_short(checkpoint / "training_state.pt")
    history = tmp_path / "sessions.jsonl"
    write_history(history, [3.0] * 10)

    result = train_guard.before(checkpoint, history)

    assert result["action"] == "repaired"
    assert result["damaged_files"] == ["training_state.pt"]
    assert "cut short" in result["note"]
    # The good copy, optimizer state included, is back in place, so the next
    # session resumes normally from it.
    assert train_guard.damaged_files(checkpoint) == []
    assert (checkpoint / "training_state.pt").read_bytes() == (checkpoints / "stratagem-bpe-good" / "training_state.pt").read_bytes()
    # Nothing was deleted: the damaged run is kept beside it.
    damaged = [p for p in checkpoints.iterdir() if p.name.startswith("stratagem-bpe-damaged-")]
    assert len(damaged) == 1 and (damaged[0] / "model.pt").is_file()


def test_before_uses_the_picture_snapshot_when_there_is_no_good_copy(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "stratagem-bpe"
    make_zip_run(checkpoint)
    snapshot = checkpoints / "vision-lm-snapshot"
    make_zip_run(snapshot, tag="snap")
    cut_short(checkpoint / "model.pt")
    result = train_guard.before(checkpoint, tmp_path / "sessions.jsonl", snapshot)
    assert result["action"] == "restore"
    assert result["init_from"] == str(snapshot)
    assert not checkpoint.exists()


def test_before_does_not_use_a_good_copy_of_another_size(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "stratagem-bpe"
    make_zip_run(checkpoint, config={"d_model": 768})
    make_zip_run(checkpoints / "stratagem-bpe-good", config={"d_model": 512})
    cut_short(checkpoint / "training_state.pt")
    result = train_guard.before(checkpoint, tmp_path / "sessions.jsonl")
    assert result["action"] == "continue"
    assert "no good copy" in result["warning"]
    assert not checkpoint.exists()  # moved aside, so a new run can start


def test_before_skips_a_damaged_good_copy(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "stratagem-bpe"
    make_zip_run(checkpoint)
    good = checkpoints / "stratagem-bpe-good"
    make_zip_run(good)
    cut_short(checkpoint / "training_state.pt")
    cut_short(good / "model.pt")
    assert train_guard.before(checkpoint, tmp_path / "sessions.jsonl")["action"] == "continue"


def test_before_stops_moving_damaged_runs_after_three(tmp_path):
    # Repeated damage points at a failing disk: stop and let someone look.
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "stratagem-bpe"
    make_zip_run(checkpoint)
    make_zip_run(checkpoints / "stratagem-bpe-good")
    for index in range(3):
        make_zip_run(checkpoints / f"stratagem-bpe-damaged-{index}")
    cut_short(checkpoint / "training_state.pt")
    result = train_guard.before(checkpoint, tmp_path / "sessions.jsonl")
    assert result["action"] == "continue"
    assert "already kept" in result["warning"]
    assert checkpoint.exists()


def test_before_command_line_reports_a_repair(tmp_path, capsys):
    checkpoints = tmp_path / "checkpoints"
    checkpoint = checkpoints / "stratagem-bpe"
    make_zip_run(checkpoint)
    make_zip_run(checkpoints / "stratagem-bpe-good")
    (checkpoint / "config.json").write_text("")
    train_guard.main(["before", "--checkpoint", str(checkpoint), "--history", str(tmp_path / "h.jsonl")])
    assert json.loads(capsys.readouterr().out)["action"] == "repaired"
