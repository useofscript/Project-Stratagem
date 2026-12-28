"""Reproducible prefill and decode benchmarks for native Stratagem checkpoints."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any

import torch

from .inference import forward_with_cache
from .serve import load_model


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark_model(
    model: torch.nn.Module,
    *,
    prompt_tokens: int = 128,
    generated_tokens: int = 64,
    batch_size: int = 1,
    warmup: int = 1,
    iterations: int = 3,
    seed: int = 1337,
) -> dict[str, Any]:
    """Measure prefill and cached/uncached decode without sampling variability."""
    config = model.config
    for name, value, minimum in (
        ("prompt_tokens", prompt_tokens, 1),
        ("generated_tokens", generated_tokens, 1),
        ("batch_size", batch_size, 1),
        ("warmup", warmup, 0),
        ("iterations", iterations, 1),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if prompt_tokens + generated_tokens > config.context_length:
        raise ValueError("prompt_tokens + generated_tokens must not exceed context_length")

    device = next(model.parameters()).device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    cpu_tokens = torch.randint(
        3, config.vocab_size, (batch_size, prompt_tokens), generator=generator
    )
    input_ids = cpu_tokens.to(device)
    was_training = model.training
    model.eval()

    def run_once() -> tuple[float, float, float]:
        _synchronize(device)
        start = time.perf_counter()
        logits, cache = forward_with_cache(model, input_ids)
        _synchronize(device)
        prefill_seconds = time.perf_counter() - start

        current_logits = logits[:, -1, :]
        cached_start = time.perf_counter()
        next_id = current_logits.argmax(dim=-1, keepdim=True)
        for index in range(generated_tokens):
            if index + 1 < generated_tokens:
                current_logits, cache = forward_with_cache(model, next_id, cache)
                next_id = current_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _synchronize(device)
        cached_seconds = time.perf_counter() - cached_start

        sequence = input_ids
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        uncached_start = time.perf_counter()
        for index in range(generated_tokens):
            sequence = torch.cat((sequence, next_id), dim=1)
            if index + 1 < generated_tokens:
                full_logits, _ = model(sequence)
                next_id = full_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _synchronize(device)
        uncached_seconds = time.perf_counter() - uncached_start
        return prefill_seconds, cached_seconds, uncached_seconds

    try:
        for _ in range(warmup):
            run_once()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        measurements = [run_once() for _ in range(iterations)]
        averages = [sum(values[index] for values in measurements) / iterations for index in range(3)]
        prefill_seconds, cached_seconds, uncached_seconds = averages
        peak_memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        total_prompt = prompt_tokens * batch_size
        total_generated = generated_tokens * batch_size
        return {
            "schema_version": 1,
            "device": str(device),
            "dtype": str(next(model.parameters()).dtype),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "model_config": {
                "vocab_size": config.vocab_size,
                "context_length": config.context_length,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
            },
            "workload": {
                "batch_size": batch_size,
                "prompt_tokens_per_sequence": prompt_tokens,
                "generated_tokens_per_sequence": generated_tokens,
                "warmup_iterations": warmup,
                "measured_iterations": iterations,
                "seed": seed,
            },
            "performance": {
                "prefill_seconds": prefill_seconds,
                "prefill_tokens_per_second": total_prompt / prefill_seconds,
                "cached_decode_seconds": cached_seconds,
                "cached_decode_tokens_per_second": total_generated / cached_seconds,
                "uncached_decode_seconds": uncached_seconds,
                "uncached_decode_tokens_per_second": total_generated / uncached_seconds,
                "cached_decode_speedup": uncached_seconds / cached_seconds,
            },
            "peak_cuda_memory_bytes": peak_memory,
            "environment": {
                "python": platform.python_version(),
                "pytorch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            },
        }
    finally:
        model.train(was_training)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--precision", default="auto", help="auto, float32, bfloat16 or float16")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--generated-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    model, _tokenizer, _device = load_model(args.checkpoint, args.device, args.precision)
    report = benchmark_model(
        model,
        prompt_tokens=args.prompt_tokens,
        generated_tokens=args.generated_tokens,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iterations=args.iterations,
        seed=args.seed,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
