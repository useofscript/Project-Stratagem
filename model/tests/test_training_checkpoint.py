import torch
import pytest

from stratagem_model import ModelConfig, StratagemLM
from stratagem_model.train import cpu_rng_states, load_checkpoint, save_checkpoint
from stratagem_model.tokenizer import ByteTokenizer


def test_training_checkpoint_restores_model_optimizer_and_step(tmp_path):
    config = ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1)
    model = StratagemLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, config.vocab_size, (1, 8))
    _, loss = model(tokens, tokens)
    assert loss is not None
    loss.backward()
    optimizer.step()

    expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
    save_checkpoint(tmp_path, model, optimizer, config, ByteTokenizer(), 42, "corpus-hash")

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)

    step = load_checkpoint(tmp_path, model, optimizer, config, "corpus-hash", torch.device("cpu"))
    assert step == 42
    for key, value in model.state_dict().items():
        assert torch.equal(value, expected[key])


def test_training_checkpoint_rejects_changed_corpus(tmp_path):
    config = ModelConfig(vocab_size=259, context_length=8, d_model=16, n_heads=2, n_layers=1)
    model = StratagemLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(tmp_path, model, optimizer, config, ByteTokenizer(), 5, "original")
    with pytest.raises(ValueError, match="corpus changed"):
        load_checkpoint(tmp_path, model, optimizer, config, "different", torch.device("cpu"))


def test_cpu_rng_states_returns_cpu_byte_tensors():
    # torch.load(map_location="cuda") puts saved CUDA RNG states on the GPU, and
    # torch.cuda.set_rng_state_all then rejects them. The helper must always
    # hand back CPU uint8 tensors with the same bytes.
    saved = [torch.get_rng_state(), torch.arange(16, dtype=torch.uint8)]
    restored = cpu_rng_states([state.clone() for state in saved])
    for before, after in zip(saved, restored):
        assert after.device.type == "cpu"
        assert after.dtype == torch.uint8
        assert torch.equal(before, after)
