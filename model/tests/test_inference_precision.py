import pytest
import torch

from stratagem_model import serve
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.stratagem_bpe import StratagemBPE
from stratagem_model.tokenizer import ByteTokenizer

TEXT = "Stratagem reads words in pieces. " * 40 + "Hello there, how are you today? " * 20


def _save(folder, tokenizer, context=64):
    torch.manual_seed(5)
    tokenizer.save(folder / "tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=context, d_model=32, n_heads=4, n_layers=2)
    config.save(folder / "config.json")
    model = StratagemLM(config)
    # The same layout train.py and sft_train.py write.
    torch.save({"model": model.state_dict(), "config": config.__dict__}, folder / "model.pt")
    return model


def test_auto_precision_is_half_on_a_gpu_and_full_on_the_cpu():
    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    assert serve.pick_precision("auto", cpu) == torch.float32
    assert serve.pick_precision("auto", cuda, bf16_supported=True) == torch.bfloat16
    assert serve.pick_precision("auto", cuda, bf16_supported=False) == torch.float16
    assert serve.pick_precision("float32", cuda) == torch.float32
    with pytest.raises(ValueError):
        serve.pick_precision("int4", cpu)


def test_load_model_keeps_full_precision_by_default_for_evaluation(tmp_path):
    _save(tmp_path, ByteTokenizer())
    model, _, device = serve.load_model(tmp_path, "cpu")
    assert device.type == "cpu" and next(model.parameters()).dtype == torch.float32


@pytest.mark.parametrize("kind", ["letters", "word pieces"])
def test_both_kinds_of_checkpoint_load_and_answer(tmp_path, kind):
    tokenizer = ByteTokenizer() if kind == "letters" else StratagemBPE.train(TEXT, 300)
    original = _save(tmp_path, tokenizer)
    model, loaded_tokenizer, _ = serve.load_model(tmp_path, "cpu", "auto")
    assert type(loaded_tokenizer) is type(tokenizer)
    for name, value in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)
    deltas = []
    text, prompt_tokens, _ = serve.generate_completion(
        model, loaded_tokenizer, [{"role": "user", "content": "Hello there?"}],
        max_tokens=12, temperature=0, on_token=deltas.append)
    assert prompt_tokens > 0 and "".join(deltas) == text


def test_half_precision_answers_like_full_precision(tmp_path):
    _save(tmp_path, ByteTokenizer())
    full, tokenizer, _ = serve.load_model(tmp_path, "cpu", "float32")
    half, _, _ = serve.load_model(tmp_path, "cpu", "bfloat16")
    assert next(half.parameters()).dtype == torch.bfloat16
    assert half.lm_head.weight is half.token_embedding.weight  # tied weights survive the change
    messages = [{"role": "user", "content": "hi"}]
    text, _, count = serve.generate_completion(half, tokenizer, messages, max_tokens=8, temperature=0)
    assert isinstance(text, str) and count <= 8
    ids = torch.tensor([serve.encode_chat_prompt(messages, tokenizer)])
    full_logits, _ = full(ids)
    half_logits, _ = half(ids)
    assert torch.allclose(full_logits, half_logits.float(), atol=0.05)


def test_gpu_trouble_falls_back_to_the_cpu(tmp_path, monkeypatch, capsys):
    _save(tmp_path, ByteTokenizer())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    real_to = torch.nn.Module.to

    def fussy_to(self, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if target is not None and torch.device(target).type == "cuda":
            raise RuntimeError("CUDA out of memory")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", fussy_to)
    model, _, device = serve.load_model(tmp_path, "auto", "auto")
    assert device.type == "cpu" and next(model.parameters()).dtype == torch.float32
    assert "using the CPU" in capsys.readouterr().out


def test_warm_up_runs_and_leaves_the_model_ready(tmp_path):
    _save(tmp_path, ByteTokenizer())
    model, _, _ = serve.load_model(tmp_path, "cpu", "auto")
    assert serve.warm_up(model) >= 0
    assert serve.describe_device(model) == "cpu (float32)"
