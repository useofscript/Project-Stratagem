import json
import math

import pytest
import torch

from stratagem_model import ModelConfig, StratagemLM
from stratagem_model.model_sizes import (
    SIZES, chosen_size, parameter_count, plan, training_memory_bytes,
)
from stratagem_model.optim import train_step
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.train import load_checkpoint, make_optimizer, save_checkpoint


@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_parameter_count_matches_the_model(qk_norm, bias):
    config = ModelConfig(vocab_size=300, context_length=32, d_model=48, n_heads=4, n_layers=3,
                         bias=bias, qk_norm=qk_norm)
    model = StratagemLM(config)
    # The output layer shares the embedding, so count each tensor once.
    actual = sum(p.numel() for p in model.parameters())
    assert parameter_count(config) == actual


def test_the_71m_size_is_the_running_model():
    # Must match scripts/train-session.ps1's settings before sizes existed,
    # or the saved run on the training PC can't be resumed.
    size = SIZES["71m"]
    assert size.train_args() == [
        "--context", "2048", "--width", "640", "--heads", "10", "--layers", "12", "--batch-size", "8",
        "--grad-accum", "2", "--warmup-steps", "1000", "--learning-rate", "0.0003", "--total-steps", "100000",
        "--min-lr-ratio", "0.1", "--weight-decay", "0.1", "--fit-memory",
    ]
    assert round(parameter_count(size.config(16384)) / 1e6, 1) == 70.9
    assert size.config(16384) == ModelConfig(vocab_size=16384, context_length=2048, d_model=640, n_heads=10,
                                             n_layers=12)


def test_bigger_size_fits_the_card_and_uses_the_steadier_recipe():
    size = SIZES["155m"]
    result = plan(size)
    assert 140e6 < result["parameters"] < 170e6
    assert result["fits_12gb_card"]
    assert result["tokens_per_step"] == SIZES["71m"].tokens_per_step
    args = size.train_args()
    for flag in ("--qk-norm", "--scaled-init"):
        assert flag in args
    assert args[args.index("--beta2") + 1] == "0.95"
    assert args[args.index("--z-loss") + 1] == "0.0001"
    assert size.width % size.heads == 0


def test_memory_estimate_grows_with_batch():
    config = SIZES["155m"].config(16384)
    assert training_memory_bytes(config, 8) > training_memory_bytes(config, 4)


def test_chosen_size_reads_the_choice_file(tmp_path):
    choice = tmp_path / "text_model.json"
    assert chosen_size(choice).name == "71m"
    choice.write_text(json.dumps({"size": "155m"}), encoding="utf-8")
    assert chosen_size(choice).name == "155m"
    choice.write_text(json.dumps({"size": "huge"}), encoding="utf-8")
    with pytest.raises(ValueError):
        chosen_size(choice)


def test_repository_choice_file_names_a_known_size():
    assert chosen_size().name in SIZES


def test_old_checkpoints_still_match_their_config(tmp_path):
    config = ModelConfig(vocab_size=259, context_length=16, d_model=32, n_heads=4, n_layers=1)
    saved = dict(config.__dict__)
    del saved["qk_norm"], saved["scaled_init"]  # saved before these settings existed
    assert config.matches(saved)
    assert not ModelConfig(**{**saved, "qk_norm": True}).matches(saved)
    assert not config.matches(None)
    assert not config.matches({"unknown": 1})

    # A checkpoint written before the new settings still resumes.
    model = StratagemLM(config)
    optimizer = make_optimizer(model, 1e-3, 0.1)
    save_checkpoint(tmp_path, model, optimizer, config, ByteTokenizer(), 7, "abc")
    state = torch.load(tmp_path / "training_state.pt", weights_only=True)
    state["config"] = saved
    torch.save(state, tmp_path / "training_state.pt")
    fresh = StratagemLM(config)
    assert load_checkpoint(tmp_path, fresh, make_optimizer(fresh, 1e-3, 0.1), config, "abc",
                           torch.device("cpu")) == 7


def test_qk_norm_and_scaled_init():
    plain = ModelConfig(vocab_size=259, context_length=16, d_model=64, n_heads=4, n_layers=8)
    steady = ModelConfig(**{**plain.__dict__, "qk_norm": True, "scaled_init": True})
    torch.manual_seed(0)
    model = StratagemLM(steady)
    assert model.blocks[0].attn.q_norm is not None
    assert StratagemLM(plain).blocks[0].attn.q_norm is None
    std = model.blocks[0].attn.proj.weight.std().item()
    assert std == pytest.approx(0.02 / math.sqrt(16), rel=0.2)
    logits, loss = model(torch.randint(0, 259, (2, 16)), torch.randint(0, 259, (2, 16)))
    assert logits.shape == (2, 16, 259) and torch.isfinite(loss)


def test_beta2_reaches_the_optimizer():
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1))
    for group in make_optimizer(model, 1e-3, 0.1, beta2=0.95).param_groups:
        assert group["betas"] == (0.9, 0.95)
    assert make_optimizer(model, 1e-3, None).param_groups[0]["betas"] == (0.9, 0.999)


def test_z_loss_changes_the_update_but_not_the_reported_loss():
    config = ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1)
    torch.manual_seed(1)
    x = torch.randint(0, 259, (2, 8))
    batches = iter([(x, x)] * 4)
    results = []
    for z in (0.0, 1.0):
        torch.manual_seed(2)
        model = StratagemLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loss, _ = train_step(model, optimizer, batches, lr=0.1, z_loss=z)
        results.append((loss, model.lm_head.weight.detach().clone()))
    assert results[0][0] == pytest.approx(results[1][0])
    assert not torch.allclose(results[0][1], results[1][1])


def test_steadier_recipe_learns_at_small_scale():
    """The 155m recipe, shrunk to run on a CPU: loss must fall on repeated text."""
    recipe = SIZES["155m"]
    config = ModelConfig(vocab_size=259, context_length=32, d_model=64, n_heads=4, n_layers=4,
                         qk_norm=recipe.qk_norm, scaled_init=recipe.scaled_init)
    torch.manual_seed(3)
    model = StratagemLM(config)
    optimizer = make_optimizer(model, 3e-3, recipe.weight_decay, beta2=recipe.beta2)
    text = torch.tensor(ByteTokenizer().encode("the quick brown fox jumps over the lazy dog. " * 20))

    def batches():
        while True:
            starts = torch.randint(0, text.numel() - 33, (8,))
            window = torch.stack([text[i: i + 33] for i in starts.tolist()])
            yield window[:, :-1], window[:, 1:]

    stream = batches()
    first, _ = train_step(model, optimizer, stream, lr=3e-3, z_loss=recipe.z_loss)
    for _ in range(80):
        last, grad_norm = train_step(model, optimizer, stream, lr=3e-3, z_loss=recipe.z_loss)
    assert last < first * 0.5
    assert math.isfinite(grad_norm)


def _fake_checkpoint(folder, size_name, step=None):
    from stratagem_model.model_sizes import SIZES as sizes

    folder.mkdir(parents=True)
    sizes[size_name].config(16384).save(folder / "config.json")
    (folder / "model.pt").write_bytes(b"weights")
    if step is not None:
        (folder / "progress.json").write_text(json.dumps({"step": step}), encoding="utf-8")


def _choose(tmp_path, **choice):
    path = tmp_path / "text_model.json"
    path.write_text(json.dumps(choice), encoding="utf-8")
    return path


def test_session_plan_keeps_the_running_model(tmp_path):
    from stratagem_model.model_sizes import session_plan

    checkpoints = tmp_path / "checkpoints"
    _fake_checkpoint(checkpoints / "stratagem-bpe", "71m", 75000)
    plan = session_plan(checkpoints, _choose(tmp_path, size="71m"))
    assert plan["label"] == "stratagem-bpe" and not plan["trial"] and plan["notes"] == []
    assert plan["args"] == SIZES["71m"].train_args()
    assert (checkpoints / "stratagem-bpe" / "model.pt").is_file()


def test_session_plan_runs_a_trial_then_goes_back(tmp_path):
    from stratagem_model.model_sizes import session_plan

    checkpoints = tmp_path / "checkpoints"
    _fake_checkpoint(checkpoints / "stratagem-bpe", "71m", 75000)
    choice = _choose(tmp_path, size="71m", trial="155m", trial_steps=3000)
    plan = session_plan(checkpoints, choice)
    assert plan["trial"] and plan["size"] == "155m" and plan["label"] == "stratagem-bpe-155m-trial"
    assert plan["checkpoint"].endswith("stratagem-bpe-trial")
    _fake_checkpoint(checkpoints / "stratagem-bpe-trial", "155m", 3000)
    plan = session_plan(checkpoints, choice)
    assert not plan["trial"] and plan["size"] == "71m"


def test_switching_size_keeps_the_old_model_and_carries_on_the_trial(tmp_path):
    from stratagem_model.model_sizes import session_plan

    checkpoints = tmp_path / "checkpoints"
    _fake_checkpoint(checkpoints / "stratagem-bpe", "71m", 75000)
    _fake_checkpoint(checkpoints / "stratagem-bpe-good", "71m")
    _fake_checkpoint(checkpoints / "stratagem-bpe-trial", "155m", 3000)
    plan = session_plan(checkpoints, _choose(tmp_path, size="155m"))
    assert plan["size"] == "155m" and plan["label"] == "stratagem-bpe-155m"
    assert (checkpoints / "stratagem-bpe-71m" / "model.pt").is_file()
    assert (checkpoints / "stratagem-bpe-71m-good" / "model.pt").is_file()
    assert not (checkpoints / "stratagem-bpe-good").exists()
    assert json.loads((checkpoints / "stratagem-bpe" / "progress.json").read_text())["step"] == 3000
    assert any("kept the 71m model aside" in note for note in plan["notes"])
    assert any("Carried on from the 155m trial" in note for note in plan["notes"])

    # Going back picks the kept model up again, and keeps the 155m one.
    plan = session_plan(checkpoints, _choose(tmp_path, size="71m"))
    assert plan["size"] == "71m"
    assert json.loads((checkpoints / "stratagem-bpe" / "progress.json").read_text())["step"] == 75000
    assert (checkpoints / "stratagem-bpe-155m" / "model.pt").is_file()
    assert (checkpoints / "stratagem-bpe-good" / "model.pt").is_file()


def test_chat_keeps_the_kept_model_until_the_new_one_is_ready(tmp_path):
    from stratagem_model.chat_session import pick_base

    checkpoints = tmp_path / "checkpoints"
    history = tmp_path / "sessions.jsonl"
    history.write_text(json.dumps({"kind": "text", "model": "stratagem-bpe", "end_step": 75000}) + "\n")
    _fake_checkpoint(checkpoints / "stratagem-bpe", "155m", 500)
    _fake_checkpoint(checkpoints / "stratagem-bpe-71m", "71m", 75000)
    _fake_checkpoint(checkpoints / "stratagem-bpe-trial", "155m", 30000)
    assert pick_base(checkpoints, history).name == "stratagem-bpe-71m"
    (checkpoints / "stratagem-bpe" / "progress.json").write_text(json.dumps({"step": 25000}))
    assert pick_base(checkpoints, history).name == "stratagem-bpe"


def test_chat_uses_history_for_a_run_saved_before_progress_files(tmp_path):
    from stratagem_model.chat_session import pick_base

    checkpoints = tmp_path / "checkpoints"
    history = tmp_path / "sessions.jsonl"
    history.write_text(json.dumps({"kind": "text", "model": "stratagem-bpe", "end_step": 75000}) + "\n")
    _fake_checkpoint(checkpoints / "stratagem-bpe", "71m")
    assert pick_base(checkpoints, history).name == "stratagem-bpe"


def test_guard_compares_a_bigger_model_only_with_its_own_sessions(tmp_path):
    from stratagem_model.train_guard import after

    checkpoints = tmp_path / "checkpoints"
    _fake_checkpoint(checkpoints / "stratagem-bpe", "155m", 500)
    history = tmp_path / "sessions.jsonl"
    rows = [{"kind": "text", "status": "success", "model": "stratagem-bpe", "end_loss": 4.5}] * 10
    history.write_text("".join(json.dumps(row) + "\n" for row in rows))
    # A new model's first error score (8.0) is far above the 71m's 4.5, but
    # it is only compared with its own sessions, so it counts as healthy.
    assert after(checkpoints / "stratagem-bpe", history, 8.0, label="stratagem-bpe-155m")["healthy"]
    assert not after(checkpoints / "stratagem-bpe", history, 8.0)["healthy"]


def test_checkpoints_write_a_progress_file(tmp_path):
    config = ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1)
    model = StratagemLM(config)
    save_checkpoint(tmp_path, model, make_optimizer(model, 1e-3, None), config, ByteTokenizer(), 42, "abc")
    assert json.loads((tmp_path / "progress.json").read_text())["step"] == 42


def test_report_card_names_keep_sizes_apart():
    from stratagem_model.session_report import book_card_name

    assert book_card_name("stratagem-bpe") == "book"
    assert book_card_name(None) == "book"
    assert book_card_name("stratagem-bpe-155m") == "book-155m"
    assert book_card_name("stratagem-bpe-155m-trial") == "book-155m-trial"


def test_a_cut_short_config_is_not_taken_for_a_size_change(tmp_path):
    # A power cut can leave config.json half written. That must not move the
    # running model aside as if its size had changed: train_guard repairs it.
    from stratagem_model.model_sizes import session_plan

    checkpoints = tmp_path / "checkpoints"
    _fake_checkpoint(checkpoints / "stratagem-bpe", "71m", 75000)
    (checkpoints / "stratagem-bpe" / "config.json").write_text('{"vocab_size": 16', encoding="utf-8")
    plan = session_plan(checkpoints, _choose(tmp_path, size="71m"))
    assert plan["notes"] == []
    assert (checkpoints / "stratagem-bpe" / "model.pt").is_file()
    assert [p.name for p in checkpoints.iterdir()] == ["stratagem-bpe"]
