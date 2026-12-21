import pytest
import torch

from stratagem_model.config import ModelConfig
from stratagem_model.inference import forward_with_cache
from stratagem_model.model import StratagemLM


@pytest.fixture
def model():
    torch.manual_seed(19)
    return StratagemLM(
        ModelConfig(vocab_size=259, context_length=16, d_model=16, n_heads=2, n_layers=2)
    ).eval()


def test_cached_prefill_and_decode_match_full_forward(model):
    tokens = torch.randint(0, 259, (2, 7))
    expected, _ = model(tokens)
    actual, cache = forward_with_cache(model, tokens[:, :4])
    torch.testing.assert_close(actual, expected[:, :4], rtol=1e-5, atol=1e-6)
    for index in range(4, tokens.size(1)):
        actual, cache = forward_with_cache(model, tokens[:, index:index + 1], cache)
        torch.testing.assert_close(actual[:, -1], expected[:, index], rtol=1e-5, atol=1e-6)


def test_rejects_invalid_cache_container_and_layer_count(model):
    tokens = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="sequence"):
        forward_with_cache(model, tokens[:, :1], object())
    with pytest.raises(ValueError, match="layer count"):
        forward_with_cache(model, tokens[:, :1], ())


@pytest.mark.parametrize("bad_layer", [
    (torch.zeros(1, 2, 2), torch.zeros(1, 2, 2)),
    (torch.zeros(1, 2, 2, 8),),
    ("key", torch.zeros(1, 2, 2, 8)),
    (torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8, dtype=torch.float64)),
    (torch.zeros(1, 3, 2, 8), torch.zeros(1, 3, 2, 8)),
])
def test_rejects_malformed_cache_layer(model, bad_layer):
    valid = (torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8))
    cache = (bad_layer, valid)
    with pytest.raises(ValueError):
        forward_with_cache(model, torch.tensor([[1]]), cache)


def test_rejects_cache_batch_mismatch(model):
    cache = tuple(
        (torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8))
        for _ in model.blocks
    )
    with pytest.raises(ValueError, match="batch size"):
        forward_with_cache(model, torch.tensor([[1], [2]]), cache)


def test_rejects_inconsistent_layer_sequence_lengths(model):
    cache = (
        (torch.zeros(1, 2, 2, 8), torch.zeros(1, 2, 2, 8)),
        (torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8)),
    )
    with pytest.raises(ValueError, match="sequence lengths"):
        forward_with_cache(model, torch.tensor([[1]]), cache)


def test_rejects_context_overflow(model):
    _, cache = forward_with_cache(model, torch.randint(0, 259, (1, 16)))
    with pytest.raises(ValueError, match="context_length"):
        forward_with_cache(model, torch.tensor([[1]]), cache)
