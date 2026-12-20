import torch

from stratagem_model import ByteTokenizer, ModelConfig, StratagemLM


def test_byte_tokenizer_round_trip_unicode():
    tokenizer = ByteTokenizer()
    text = "Stratagem — café 🤖"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_model_forward_and_loss():
    config = ModelConfig(vocab_size=259, context_length=16, d_model=32, n_heads=4, n_layers=2)
    model = StratagemLM(config)
    inputs = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(inputs, inputs)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_model_rejects_context_overflow():
    config = ModelConfig(vocab_size=259, context_length=8, d_model=32, n_heads=4, n_layers=1)
    model = StratagemLM(config)
    try:
        model(torch.zeros((1, 9), dtype=torch.long))
    except ValueError as error:
        assert "context_length" in str(error)
    else:
        raise AssertionError("expected context overflow to fail")
