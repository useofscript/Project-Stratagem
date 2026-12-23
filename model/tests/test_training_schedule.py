import math
import sys

import pytest
import torch

from stratagem_model import ModelConfig, StratagemLM
from stratagem_model.optim import LRSchedule, resolve_precision, train_step
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.train import load_checkpoint, main, save_checkpoint


def test_warmup_rises_linearly_to_peak():
    schedule = LRSchedule(peak=1e-3, warmup_steps=10)
    assert schedule.lr_at(1) == pytest.approx(1e-4)
    assert schedule.lr_at(5) == pytest.approx(5e-4)
    assert schedule.lr_at(10) == pytest.approx(1e-3)
    assert schedule.lr_at(500) == pytest.approx(1e-3)


def test_cosine_decay_reaches_floor_and_stays_there():
    schedule = LRSchedule(peak=1e-3, warmup_steps=10, total_steps=110, min_ratio=0.1)
    assert schedule.lr_at(10) == pytest.approx(1e-3)
    assert schedule.lr_at(60) == pytest.approx((1e-3 + 1e-4) / 2)
    assert schedule.lr_at(110) == pytest.approx(1e-4)
    assert schedule.lr_at(1000) == pytest.approx(1e-4)
    rates = [schedule.lr_at(step) for step in range(10, 111)]
    assert all(later <= earlier for earlier, later in zip(rates, rates[1:]))


def test_default_schedule_matches_constant_learning_rate():
    schedule = LRSchedule(peak=3e-4)
    assert {schedule.lr_at(step) for step in (1, 2, 1000)} == {3e-4}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"peak": 0.0}, "peak learning rate"),
        ({"peak": math.nan}, "peak learning rate"),
        ({"peak": 1e-3, "warmup_steps": -1}, "warmup"),
        ({"peak": 1e-3, "warmup_steps": 10, "total_steps": 10}, "total steps"),
        ({"peak": 1e-3, "min_ratio": 1.5}, "minimum"),
    ],
)
def test_schedule_rejects_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LRSchedule(**kwargs)


def test_schedule_rejects_step_zero():
    with pytest.raises(ValueError, match="start at 1"):
        LRSchedule(peak=1e-3).lr_at(0)


def test_precision_resolution_on_cpu():
    cpu = torch.device("cpu")
    assert resolve_precision("auto", cpu) is None
    assert resolve_precision("fp32", cpu) is None
    assert resolve_precision("bf16", cpu) is torch.bfloat16
    with pytest.raises(ValueError, match="unsupported precision"):
        resolve_precision("fp8", cpu)


def _tiny_model(seed: int = 0) -> StratagemLM:
    torch.manual_seed(seed)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1))


def test_gradient_accumulation_matches_one_larger_batch():
    torch.manual_seed(3)
    x = torch.randint(3, 259, (4, 8))
    y = torch.randint(3, 259, (4, 8))

    full = _tiny_model()
    full_opt = torch.optim.SGD(full.parameters(), lr=0.1)
    train_step(full, full_opt, iter([(x, y)]), lr=0.1, grad_accum=1, max_grad_norm=1e9)

    accumulated = _tiny_model()
    accumulated_opt = torch.optim.SGD(accumulated.parameters(), lr=0.1)
    micro = iter([(x[:2], y[:2]), (x[2:], y[2:])])
    train_step(accumulated, accumulated_opt, micro, lr=0.1, grad_accum=2, max_grad_norm=1e9)

    for a, b in zip(full.parameters(), accumulated.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_train_step_sets_learning_rate_and_reports_metrics():
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0)
    x = torch.randint(3, 259, (2, 8))
    loss, grad_norm = train_step(model, optimizer, iter([(x, x)]), lr=2.5e-4)
    assert optimizer.param_groups[0]["lr"] == 2.5e-4
    assert math.isfinite(loss) and math.isfinite(grad_norm)


class _NonFiniteLoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))

    def forward(self, x, y):
        return None, self.weight.sum() * float("inf")


def test_non_finite_loss_does_not_update_weights():
    model = _NonFiniteLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(RuntimeError, match="non-finite loss"):
        train_step(model, optimizer, iter([(None, None)]), lr=0.1)
    assert torch.equal(model.weight, torch.ones(2))


def test_bf16_autocast_step_runs_on_cpu():
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(3, 259, (2, 8))
    loss, _ = train_step(model, optimizer, iter([(x, x)]), lr=1e-3, precision=torch.bfloat16)
    assert math.isfinite(loss)
    assert all(p.dtype == torch.float32 for p in model.parameters())


def _options(total_steps):
    return {
        "lr_schedule": LRSchedule(peak=1e-3, warmup_steps=2, total_steps=total_steps).as_dict(),
        "batch_size": 2,
        "grad_accum": 2,
    }


def test_resume_refuses_changed_schedule_but_accepts_legacy_checkpoints(tmp_path):
    model = _tiny_model()
    config = model.config
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(tmp_path, model, optimizer, config, ByteTokenizer(), 7, "corpus", training_options=_options(100))

    assert load_checkpoint(
        tmp_path, model, optimizer, config, "corpus", torch.device("cpu"), training_options=_options(100)
    ) == 7
    with pytest.raises(ValueError, match="training schedule changed \\(lr_schedule\\)"):
        load_checkpoint(
            tmp_path, model, optimizer, config, "corpus", torch.device("cpu"), training_options=_options(200)
        )

    legacy = tmp_path / "legacy"
    save_checkpoint(legacy, model, optimizer, config, ByteTokenizer(), 3, "corpus")
    assert load_checkpoint(
        legacy, model, optimizer, config, "corpus", torch.device("cpu"), training_options=_options(100)
    ) == 3


def _run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["stratagem-train", *map(str, args)])
    main()


def test_cli_trains_resumes_and_guards_schedule(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Stratagem trains its own weights from scratch. " * 20, encoding="utf-8")
    out = tmp_path / "run"
    common = [
        "--data", corpus, "--out", out, "--steps", 3, "--checkpoint-every", 3,
        "--context", 8, "--width", 16, "--heads", 2, "--layers", 1, "--batch-size", 2,
        "--grad-accum", 2, "--warmup-steps", 2, "--total-steps", 10, "--precision", "fp32",
    ]
    _run_cli(monkeypatch, *common)
    first = capsys.readouterr().out
    assert "effective batch: 4 sequences" in first
    assert "lr 1.50e-04" in first  # step 1 of a 2-step warmup to the default 3e-4 peak

    _run_cli(monkeypatch, *common, "--resume")
    resumed = capsys.readouterr().out
    assert "Resumed from global step 3" in resumed
    assert "Global step: 6" in resumed

    changed = [value if value != 10 else 20 for value in common]
    with pytest.raises(ValueError, match="training schedule changed"):
        _run_cli(monkeypatch, *changed, "--resume")


def test_byte_tokens_match_the_tokenizer_and_batches_shift_them(tmp_path):
    from stratagem_model.tokenizer import BYTE_OFFSET
    from stratagem_model.train import load_byte_tokens, make_batches

    corpus = tmp_path / "corpus.txt"
    text = "Héllo, Stratagem! local x = 1\n" * 4
    corpus.write_text(text, encoding="utf-8", newline="\n")
    raw = load_byte_tokens(corpus)
    assert raw.dtype == torch.uint8
    assert (raw.long() + BYTE_OFFSET).tolist() == ByteTokenizer().encode(text)

    x, y = next(make_batches(raw, 3, 8, torch.device("cpu"), offset=BYTE_OFFSET))
    assert x.dtype == torch.long and x.shape == (3, 8)
    assert int(x.min()) >= BYTE_OFFSET
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_cli_stops_at_the_time_limit_and_saves(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Stratagem trains its own weights from scratch. " * 20, encoding="utf-8")
    out = tmp_path / "run"
    _run_cli(
        monkeypatch, "--data", corpus, "--out", out, "--steps", 1000, "--checkpoint-every", 500,
        "--context", 8, "--width", 16, "--heads", 2, "--layers", 1, "--batch-size", 2,
        "--precision", "fp32", "--max-minutes", 1e-9,
    )
    printed = capsys.readouterr().out
    assert "Time limit of" in printed
    assert "Checkpoint saved at global step 1" in printed
    assert "Global step: 1." in printed
    assert (out / "training_state.pt").is_file()
