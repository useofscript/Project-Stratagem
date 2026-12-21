import pytest
import torch

from stratagem_model.config import ModelConfig
from stratagem_model.inference import forward_with_cache
from stratagem_model.model import StratagemLM


def test_cached_prefill_and_incremental_logits_match_full_forward():
    torch.manual_seed(123)
    model = StratagemLM(
        ModelConfig(vocab_size=259, context_length=32, d_model=24, n_heads=4, n_layers=2)
    ).eval()
    tokens = torch.randint(0, 259, (1, 9))

    full_logits, _ = model(tokens)
    prefill_logits, cache = forward_with_cache(model, tokens[:, :6])
    torch.testing.assert_close(prefill_logits, full_logits[:, :6], rtol=1e-5, atol=1e-6)

    for position in range(6, tokens.size(1)):
        step_logits, cache = forward_with_cache(model, tokens[:, position:position + 1], cache)
        torch.testing.assert_close(
            step_logits[:, -1], full_logits[:, position], rtol=1e-5, atol=1e-6
        )


def test_cached_decode_rejects_multi_token_increment_and_context_overflow():
    model = StratagemLM(
        ModelConfig(vocab_size=259, context_length=4, d_model=16, n_heads=2, n_layers=1)
    ).eval()
    _, cache = forward_with_cache(model, torch.tensor([[1, 2, 3, 4]]))
    with pytest.raises(ValueError, match="exactly one"):
        forward_with_cache(model, torch.tensor([[4, 5]]), cache)
    with pytest.raises(ValueError, match="context_length"):
        forward_with_cache(model, torch.tensor([[4]]), cache)
