import pytest
import torch

from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.train import _check_corpus_length, evaluate_model


def test_validation_metrics_are_finite_and_restore_training_mode():
    config = ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1)
    model = StratagemLM(config)
    model.train()
    tokens = torch.randint(3, config.vocab_size, (80,))
    loss, perplexity = evaluate_model(
        model, tokens, context=8, batch_size=2, device=torch.device("cpu"), max_batches=3
    )
    assert torch.isfinite(torch.tensor(loss))
    assert perplexity >= 1.0
    assert model.training


def test_validation_rejects_too_short_corpus():
    config = ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1)
    model = StratagemLM(config)
    tokens = torch.randint(3, config.vocab_size, (8,))
    with pytest.raises(ValueError, match="validation corpus is too small"):
        evaluate_model(model, tokens, 8, 2, torch.device("cpu"))



@pytest.mark.parametrize("label", ["training", "validation"])
@pytest.mark.parametrize("length", [0, 9])
def test_corpus_length_guard_rejects_short_training_and_validation_data(length, label):
    tokens = torch.zeros(length, dtype=torch.uint8)
    with pytest.raises(ValueError, match=f"{label} corpus is too small"):
        _check_corpus_length(tokens, context=8, label=label)


def test_corpus_length_guard_accepts_minimum_context_plus_target():
    tokens = torch.zeros(10, dtype=torch.uint8)
    _check_corpus_length(tokens, context=8, label="training")
