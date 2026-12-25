import json
import sys

import pytest
import torch
import torch.nn.functional as F

from stratagem_model import ModelConfig, StratagemLM
from stratagem_model.sft import IGNORE_INDEX, SFTDataset
from stratagem_model.sft_train import EarlyStopping, evaluate_sft, main
from stratagem_model.tokenizer import ByteTokenizer


def _write_jsonl(path, pairs):
    lines = [
        json.dumps({"messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]})
        for question, answer in pairs
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _tiny_model(seed=0):
    torch.manual_seed(seed)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=32, d_model=16, n_heads=2, n_layers=1))


def test_validation_loss_is_weighted_by_assistant_tokens(tmp_path):
    path = tmp_path / "validation.jsonl"
    _write_jsonl(path, [("Hi", "Hello there, friend."), ("2+2?", "4")])
    dataset = SFTDataset(path, context_length=32, tokenizer=ByteTokenizer())
    model = _tiny_model()
    model.train()

    loss, scored = evaluate_sft(model, dataset, batch_size=1, device=torch.device("cpu"))

    total, count = 0.0, 0
    with torch.no_grad():
        model.eval()
        for x, y in dataset:
            logits, _ = model(x.unsqueeze(0))
            total += F.cross_entropy(logits[0], y, ignore_index=IGNORE_INDEX, reduction="sum").item()
            count += int((y != IGNORE_INDEX).sum())
    assert scored == count
    assert loss == pytest.approx(total / count, rel=1e-5)
    model.train()
    evaluate_sft(model, dataset, batch_size=2, device=torch.device("cpu"))
    assert model.training


def _base_checkpoint(directory):
    model = _tiny_model()
    directory.mkdir()
    torch.save({"model": model.state_dict(), "config": model.config.__dict__}, directory / "model.pt")
    model.config.save(directory / "config.json")
    ByteTokenizer().save(directory / "tokenizer.json")


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["stratagem-sft", *map(str, args)])
    main()


def test_cli_fine_tunes_with_schedule_accumulation_and_validation(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    _write_jsonl(train, [("Name a colour.", "Blue."), ("Say hi.", "Hi!"), ("Count.", "1 2 3")])
    _write_jsonl(validation, [("Name a fruit.", "Apple.")])
    out = tmp_path / "sft"

    _run(
        monkeypatch, "--checkpoint", base, "--data", train, "--validation-data", validation,
        "--out", out, "--steps", 4, "--batch-size", 2, "--grad-accum", 2, "--context", 32,
        "--learning-rate", 1e-3, "--warmup-steps", 2, "--decay", "cosine", "--eval-every", 2,
        "--precision", "fp32",
    )
    printed = capsys.readouterr().out
    assert "effective batch: 4 sequences" in printed
    assert "lr 5.00e-04" in printed  # step 1 of a 2-step warmup to 1e-3
    assert "lr 1.00e-04" in printed  # cosine floor at the last step
    for step in (0, 2, 4):
        assert f"validation | step {step} |" in printed
    assert (out / "model.pt").is_file() and (out / "tokenizer.json").is_file()
    report = json.loads((out / "sft_report.json").read_text(encoding="utf-8"))
    assert [entry["step"] for entry in report["history"]] == [0, 2, 4]
    assert report["last_step"] == 4 and report["stopped_early"] is False
    tuned = torch.load(out / "last" / "model.pt", weights_only=True)["model"]
    original = torch.load(base / "model.pt", weights_only=True)["model"]
    assert any(not torch.equal(tuned[key], original[key]) for key in original)


def test_cli_rejects_same_file_for_training_and_validation(tmp_path, monkeypatch):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [("Say hi.", "Hi!")])
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--checkpoint", base, "--data", train, "--validation-data", train,
             "--out", tmp_path / "out", "--steps", 1, "--context", 32)


def test_cli_reports_empty_validation_split_clearly(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [("Say hi.", "Hi!")])
    empty = tmp_path / "validation.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--checkpoint", base, "--data", train, "--validation-data", empty,
             "--out", tmp_path / "out", "--steps", 1, "--context", 32)
    assert "validation data:" in capsys.readouterr().err


def test_early_stopping_counts_checks_without_improvement():
    stopper = EarlyStopping(patience=2, min_delta=0.1)
    assert stopper.update(0, 3.0) and stopper.best_step == 0
    assert not stopper.update(10, 2.95)  # smaller than min_delta
    assert not stopper.should_stop
    assert stopper.update(20, 2.5)
    assert not stopper.update(30, 2.6)
    assert not stopper.update(40, 2.7)
    assert stopper.should_stop and stopper.best_step == 20 and stopper.best_loss == 2.5
    assert not EarlyStopping().should_stop
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)


def test_cli_stops_early_and_keeps_best_weights(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    _write_jsonl(train, [("Name a colour.", "Blue."), ("Say hi.", "Hi!")])
    _write_jsonl(validation, [("Name a fruit.", "Apple.")])
    out = tmp_path / "sft"

    # A huge min-delta means nothing after the starting score counts as better.
    _run(
        monkeypatch, "--checkpoint", base, "--data", train, "--validation-data", validation,
        "--out", out, "--steps", 10, "--context", 32, "--learning-rate", 1e-2,
        "--eval-every", 1, "--early-stop-patience", 2, "--min-delta", 1e9, "--precision", "fp32",
    )
    printed = capsys.readouterr().out
    assert "Stopping early at step 2" in printed
    report = json.loads((out / "sft_report.json").read_text(encoding="utf-8"))
    assert report["best_step"] == 0 and report["last_step"] == 2 and report["stopped_early"] is True

    best = torch.load(out / "model.pt", weights_only=True)["model"]
    last = torch.load(out / "last" / "model.pt", weights_only=True)["model"]
    original = torch.load(base / "model.pt", weights_only=True)["model"]
    assert all(torch.equal(best[key], original[key]) for key in original)
    assert any(not torch.equal(last[key], original[key]) for key in original)


def test_cli_requires_validation_data_for_early_stopping(tmp_path, monkeypatch):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [("Say hi.", "Hi!")])
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--checkpoint", base, "--data", train, "--out", tmp_path / "out",
             "--steps", 1, "--context", 32, "--early-stop-patience", 2)


def _resume_args(base, train, out, steps, *extra):
    return [
        "--checkpoint", base, "--data", train, "--out", out, "--steps", steps,
        "--batch-size", 2, "--context", 32, "--learning-rate", 1e-3,
        "--checkpoint-every", 1, "--precision", "fp32", *extra,
    ]


def test_resumed_fine_tune_matches_an_uninterrupted_one(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [("Name a colour.", "Blue."), ("Say hi.", "Hi!")])

    straight = tmp_path / "straight"
    _run(monkeypatch, *_resume_args(base, train, straight, 4))

    interrupted = tmp_path / "interrupted"
    _run(monkeypatch, *_resume_args(base, train, interrupted, 2))
    _run(monkeypatch, *_resume_args(base, train, interrupted, 4, "--resume"))
    assert "Resumed fine-tuning from step 2" in capsys.readouterr().out

    expected = torch.load(straight / "model.pt", weights_only=True)["model"]
    resumed = torch.load(interrupted / "model.pt", weights_only=True)["model"]
    for key in expected:
        assert torch.allclose(expected[key], resumed[key], atol=1e-6), key


def test_resume_refuses_changed_data_and_accidental_overwrite(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [("Say hi.", "Hi!")])
    out = tmp_path / "out"
    _run(monkeypatch, *_resume_args(base, train, out, 1))

    with pytest.raises(SystemExit):
        _run(monkeypatch, *_resume_args(base, train, out, 2))
    assert "pass --resume" in capsys.readouterr().err

    _write_jsonl(train, [("Say bye.", "Bye!")])
    with pytest.raises(SystemExit):
        _run(monkeypatch, *_resume_args(base, train, out, 2, "--resume"))
    assert "data_sha256" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        _run(monkeypatch, *_resume_args(base, train, tmp_path / "empty", 2, "--resume"))
    assert "no fine-tuning state" in capsys.readouterr().err


def test_cli_stops_at_time_limit_and_still_validates_and_saves(tmp_path, monkeypatch, capsys):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    _write_jsonl(train, [("Name a colour.", "Blue."), ("Say hi.", "Hi!")])
    _write_jsonl(validation, [("Name a fruit.", "Apple.")])
    clock = iter([0.0] + [1000.0] * 100)
    monkeypatch.setattr("stratagem_model.sft_train.time.monotonic", lambda: next(clock))
    out = tmp_path / "sft"
    _run(
        monkeypatch, "--checkpoint", base, "--data", train, "--validation-data", validation,
        "--out", out, "--steps", 50, "--batch-size", 1, "--context", 32, "--eval-every", 25,
        "--precision", "fp32", "--max-minutes", 1,
    )
    printed = capsys.readouterr().out
    assert "Time limit of 1 minutes reached at step 1." in printed
    assert "validation | step 1 |" in printed
    report = json.loads((out / "sft_report.json").read_text(encoding="utf-8"))
    assert report["last_step"] == 1
    assert (out / "last" / "model.pt").is_file()


def test_cli_rejects_non_positive_time_limit(tmp_path, monkeypatch):
    base = tmp_path / "base"
    _base_checkpoint(base)
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [("Say hi.", "Hi!")])
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--checkpoint", base, "--data", train, "--out", tmp_path / "o", "--max-minutes", 0)
