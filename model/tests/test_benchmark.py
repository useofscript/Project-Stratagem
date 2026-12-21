import pytest
import torch

from stratagem_model.benchmark import benchmark_model
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM


def tiny_model():
    return StratagemLM(
        ModelConfig(vocab_size=259, context_length=32, d_model=16, n_heads=2, n_layers=1)
    )


def test_benchmark_reports_prefill_cached_and_uncached_decode():
    torch.manual_seed(4)
    model = tiny_model()
    model.train()
    report = benchmark_model(
        model,
        prompt_tokens=4,
        generated_tokens=3,
        batch_size=2,
        warmup=0,
        iterations=1,
        seed=99,
    )

    assert report["schema_version"] == 1
    assert report["device"] == "cpu"
    assert report["workload"]["batch_size"] == 2
    assert report["performance"]["prefill_tokens_per_second"] > 0
    assert report["performance"]["cached_decode_tokens_per_second"] > 0
    assert report["performance"]["uncached_decode_tokens_per_second"] > 0
    assert report["performance"]["cached_decode_speedup"] > 0
    assert report["peak_cuda_memory_bytes"] is None
    assert model.training is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prompt_tokens": 0},
        {"generated_tokens": 0},
        {"batch_size": 0},
        {"warmup": -1},
        {"iterations": 0},
        {"prompt_tokens": 30, "generated_tokens": 3},
    ],
)
def test_benchmark_rejects_invalid_workloads(kwargs):
    parameters = {"warmup": 0, "iterations": 1}
    parameters.update(kwargs)
    with pytest.raises(ValueError):
        benchmark_model(tiny_model(), **parameters)
