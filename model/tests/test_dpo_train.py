import json
import math

import pytest
import torch

from stratagem_model import ModelConfig, StratagemLM, dpo_train
from stratagem_model.chat_format import TEXT_TAIL
from stratagem_model.tokenizer import ByteTokenizer


def _checkpoint(directory, context=96):
    torch.manual_seed(0)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=context, d_model=32, n_heads=2, n_layers=1))
    directory.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "config": model.config.__dict__}, directory / "model.pt")
    model.config.save(directory / "config.json")
    ByteTokenizer().save(directory / "tokenizer.json")
    return model


def _pairs(path):
    pairs = [{"messages": [{"role": "user", "content": f"Colour {i}?"}], "chosen": "Blue.", "rejected": "Rock."}
             for i in range(4)]
    path.write_text("".join(json.dumps(p) + "\n" for p in pairs), encoding="utf-8")


def _validation(path):
    rows = [{"messages": [{"role": "user", "content": f"Say {i}"}, {"role": "assistant", "content": f"{i}"}]}
            for i in range(3)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_loss_falls_as_the_liked_answer_pulls_ahead():
    zero = torch.zeros(1)
    even, _ = dpo_train.dpo_loss(zero, zero, zero, zero)
    assert even.item() == pytest.approx(math.log(2))
    ahead, share = dpo_train.dpo_loss(torch.tensor([2.0]), torch.tensor([-2.0]), zero, zero, beta=1.0)
    assert ahead.item() < even.item() and share.item() == 1.0
    # Only the change from the reference counts, not how likely each answer is overall.
    same, _ = dpo_train.dpo_loss(torch.tensor([5.0]), torch.tensor([1.0]), torch.tensor([5.0]), torch.tensor([1.0]))
    assert same.item() == pytest.approx(math.log(2))


def test_answer_tokens_are_found_after_the_chat():
    tokenizer = ByteTokenizer()
    messages = [{"role": "user", "content": "Hi"}]
    ids, start = dpo_train.encode_answer(messages, "Hello", tokenizer, context=200)
    assert ids[start:] == tokenizer.encode(TEXT_TAIL + "Hello") + [tokenizer.eos_id]
    # A chat too long for the window loses its oldest part but keeps the whole answer.
    long = [{"role": "user", "content": "x" * 300}]
    ids, start = dpo_train.encode_answer(long, "Hello", tokenizer, context=64)
    assert len(ids) == 65 and ids[start:] == tokenizer.encode(TEXT_TAIL + "Hello") + [tokenizer.eos_id]
    # A too-long answer is cut to fit.
    ids, start = dpo_train.encode_answer(messages, "y" * 300, tokenizer, context=64)
    assert len(ids) <= 65 and start >= 1


def test_logprobs_match_a_plain_forward_pass(tmp_path):
    model = _checkpoint(tmp_path / "base")
    tokenizer = ByteTokenizer()
    one = dpo_train.encode_answer([{"role": "user", "content": "Hi"}], "Yo", tokenizer, 96)
    two = dpo_train.encode_answer([{"role": "user", "content": "Hello there"}], "Good day", tokenizer, 96)
    with torch.no_grad():
        batched = dpo_train.answer_logprobs(model, [one, two], tokenizer.pad_id, torch.device("cpu"))
        alone = dpo_train.answer_logprobs(model, [two], tokenizer.pad_id, torch.device("cpu"))
        ids, start = one
        logits, _ = model(torch.tensor([ids[:-1]]))
        logp = torch.log_softmax(logits[0], -1)
        expected = sum(logp[p, ids[p + 1]].item() for p in range(start - 1, len(ids) - 1))
    assert batched[0].item() == pytest.approx(expected, rel=1e-4)
    assert batched[1].item() == pytest.approx(alone[0].item(), rel=1e-4)


def test_step_makes_liked_answers_win_and_reports(tmp_path):
    _checkpoint(tmp_path / "base")
    _pairs(tmp_path / "pairs.jsonl")
    _validation(tmp_path / "validation.jsonl")
    report = dpo_train.run(tmp_path / "base", tmp_path / "pairs.jsonl", tmp_path / "out",
                           validation=tmp_path / "validation.jsonl", steps=20, batch_size=2,
                           learning_rate=1e-3, beta=0.5, context=96, max_loss_rise=10.0)
    assert report["kept"] is True and report["liked_ahead_after"] == 1.0
    assert report["history"][-1]["loss"] < math.log(2)
    assert (tmp_path / "out" / "model.pt").is_file()
    assert json.loads((tmp_path / "out" / "dpo_report.json").read_text())["pairs"] == 4


def test_step_is_thrown_away_when_held_out_questions_get_worse(tmp_path):
    _checkpoint(tmp_path / "base")
    _pairs(tmp_path / "pairs.jsonl")
    _validation(tmp_path / "validation.jsonl")
    report = dpo_train.run(tmp_path / "base", tmp_path / "pairs.jsonl", tmp_path / "out",
                           validation=tmp_path / "validation.jsonl", steps=20, batch_size=2,
                           learning_rate=1e-2, beta=0.5, context=96, max_loss_rise=-0.5)
    assert report["kept"] is False
    # The starting weights are what's left in the output folder.
    assert (tmp_path / "out" / "model.pt").read_bytes() == (tmp_path / "base" / "model.pt").read_bytes()


def test_no_pairs_is_an_error(tmp_path):
    _checkpoint(tmp_path / "base")
    (tmp_path / "pairs.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        dpo_train.run(tmp_path / "base", tmp_path / "pairs.jsonl", tmp_path / "out", steps=1)
