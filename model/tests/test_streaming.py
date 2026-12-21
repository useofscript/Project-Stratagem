import torch

from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.serve import generate_completion
from stratagem_model.tokenizer import ByteTokenizer


def test_generation_emits_incremental_utf8_safe_deltas():
    torch.manual_seed(31)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))
    deltas = []
    text, prompt_tokens, completion_tokens = generate_completion(
        model, ByteTokenizer(), [{"role": "user", "content": "stream test"}],
        max_tokens=16, temperature=0, on_token=deltas.append,
    )
    assert prompt_tokens > 0
    assert completion_tokens == sum(len(ByteTokenizer().encode(part)) for part in deltas)
    assert "".join(deltas) == text
    assert all(isinstance(part, str) for part in deltas)


def test_generation_without_callback_preserves_existing_api():
    torch.manual_seed(32)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))
    text, prompt_tokens, completion_tokens = generate_completion(
        model, ByteTokenizer(), [{"role": "user", "content": "compatibility"}],
        max_tokens=4, temperature=0,
    )
    assert isinstance(text, str)
    assert prompt_tokens > 0
    assert 0 <= completion_tokens <= 4
