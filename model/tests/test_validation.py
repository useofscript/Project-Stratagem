import pytest
import torch

from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.train import evaluate_model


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
