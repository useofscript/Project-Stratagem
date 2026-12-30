"""Speed test for answering in the app: time to first word and words per second.

Without ``--checkpoint`` it builds a small practice model with random weights
but the real 2048-token window, so CI can check speed without a trained
checkpoint. With ``--checkpoint`` it loads a real one the way the chat server
does (GPU and half precision when available).

Three chats are timed through the same code the server uses:

- a short chat,
- a long chat cut down to fit (three quarters of the window),
- a chat that fills the window and keeps going.

The last one is also timed the old way (re-reading the whole window for
every token) so the gain shows. The test fails only if the new way is not
clearly faster than the old way, never on raw speed, because CI machines vary.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from . import serve
from .config import ModelConfig
from .model import StratagemLM

PRACTICE = ModelConfig(vocab_size=16384, context_length=2048, d_model=128, n_heads=4, n_layers=4)


class _Pieces:
    """Stands in for a tokenizer: never stops early and turns each piece into one letter."""

    eos_id = -1

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.token_bytes = [b"a"] * vocab_size

    def decode(self, ids) -> str:
        return "a" * len(list(ids))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_answer(model: StratagemLM, prompt_tokens: int, answer_tokens: int) -> dict[str, float]:
    device = next(model.parameters()).device
    prompt = [3 + index % (model.config.vocab_size - 3) for index in range(prompt_tokens)]
    first: list[float] = []
    _sync(device)
    started = time.perf_counter()
    serve._sample(model, _Pieces(model.config.vocab_size), prompt, max_tokens=answer_tokens, temperature=0,
                  on_token=lambda _: first or first.append(time.perf_counter()))
    _sync(device)
    total = time.perf_counter() - started
    return {"first_word_seconds": first[0] - started, "tokens_per_second": answer_tokens / total,
            "prompt_tokens": prompt_tokens, "answer_tokens": answer_tokens}


@torch.inference_mode()
def time_old_way(model: StratagemLM, prompt_tokens: int, answer_tokens: int) -> float:
    """Words per second when the whole window is read again for every new word."""
    device = next(model.parameters()).device
    context = model.config.context_length
    tokens = torch.full((1, prompt_tokens), 3, dtype=torch.long, device=device)
    _sync(device)
    started = time.perf_counter()
    for _ in range(answer_tokens):
        logits, _ = model(tokens[:, -context:])
        tokens = torch.cat((tokens, logits[:, -1:].float().argmax(-1)), dim=1)
    _sync(device)
    return answer_tokens / (time.perf_counter() - started)


def run(model: StratagemLM, *, answer_tokens: int = 128, old_way_tokens: int = 16) -> dict[str, Any]:
    context = model.config.context_length
    serve.warm_up(model)
    room = serve.answer_room(context, 512)
    chats = {
        "short chat": time_answer(model, min(100, context // 4), answer_tokens),
        "long chat, cut to fit": time_answer(model, context - room, answer_tokens),
        "full window, answer keeps going": time_answer(model, context - 8, answer_tokens),
    }
    int8 = None
    if next(model.parameters()).device.type == "cpu" and next(model.parameters()).dtype == torch.float32:
        from .quantize import int8_copy

        try:
            small = int8_copy(model)
        except Exception as exc:  # 8-bit isn't in every PyTorch build
            print(f"8-bit copy not timed: {type(exc).__name__}")
        else:
            serve.warm_up(small)
            int8 = time_answer(small, min(100, context // 4), answer_tokens)
    old = time_old_way(model, context - 8, old_way_tokens)
    new = chats["full window, answer keeps going"]["tokens_per_second"]
    parameter = next(model.parameters())
    return {
        "device": str(parameter.device),
        "precision": str(parameter.dtype).removeprefix("torch."),
        "parameters": sum(p.numel() for p in model.parameters()),
        "context_length": context,
        "answer_memory_mb": round(serve.KVCache(model).nbytes / 2**20, 1),
        "chats": chats,
        "full_window_old_way_tokens_per_second": old,
        "full_window_speedup": new / old,
        "int8_short_chat": int8,
    }


def summary_markdown(report: dict[str, Any]) -> str:
    lines = [
        "### Stratagem answer speed",
        "",
        f"{report['parameters'] / 1e6:.1f}M parameters, {report['context_length']}-token window, "
        f"{report['device']} ({report['precision']}), answer memory {report['answer_memory_mb']} MB",
        "",
        "| Chat | Time to first word | Words per second |",
        "|---|---|---|",
    ]
    for name, chat in report["chats"].items():
        lines.append(f"| {name} ({chat['prompt_tokens']} in) | {chat['first_word_seconds']:.2f} s | "
                     f"{chat['tokens_per_second']:.1f} |")
    lines += ["", f"Full window the old way: {report['full_window_old_way_tokens_per_second']:.1f} words per "
              f"second, so the new way is **{report['full_window_speedup']:.1f}x** faster.", ""]
    if report.get("int8_short_chat"):
        small, normal = report["int8_short_chat"], report["chats"]["short chat"]
        lines += [f"8-bit copy on the CPU, short chat, this model: {small['tokens_per_second']:.1f} words per second "
                  f"(normal copy {normal['tokens_per_second']:.1f}, so "
                  f"**{small['tokens_per_second'] / normal['tokens_per_second']:.1f}x**). The server only uses "
                  "it when it's faster.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="Folder with model.pt, config.json and tokenizer.json")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--precision", default="auto", help="auto, float32, bfloat16 or float16")
    parser.add_argument("--answer-tokens", type=int, default=128)
    parser.add_argument("--min-speedup", type=float, default=2.0,
                        help="Fail if a full window isn't at least this many times faster than the old way")
    parser.add_argument("--output", type=Path, help="Write the numbers here as JSON")
    parser.add_argument("--summary", type=Path, help="Add a Markdown table to this file (for GitHub's job summary)")
    args = parser.parse_args()
    if args.answer_tokens < 1:
        parser.error("--answer-tokens must be at least 1")
    if args.checkpoint:
        model, _, _ = serve.load_model(args.checkpoint, args.device, args.precision)
    else:
        torch.manual_seed(0)
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                              else ("cpu" if args.device == "auto" else args.device))
        model = StratagemLM(PRACTICE).eval().to(device=device, dtype=serve.pick_precision(args.precision, device))
    report = run(model, answer_tokens=args.answer_tokens)
    markdown = summary_markdown(report)
    print(markdown)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")
    if report["full_window_speedup"] < args.min_speedup:
        raise SystemExit(f"a full window is only {report['full_window_speedup']:.1f}x faster than the old way; "
                         f"expected at least {args.min_speedup}x")


if __name__ == "__main__":
    main()
