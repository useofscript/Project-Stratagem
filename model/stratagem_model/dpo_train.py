"""A short preference step: make liked answers more likely than disliked ones.

This is Direct Preference Optimization (DPO, Rafailov et al. 2023), done
with Stratagem's own model only. For each question that has an answer you
liked and one you disliked (``preferences.preference_pairs``), it nudges the
model so the liked answer becomes more likely *compared with how likely the
starting model found it*, and the disliked one less likely. The starting
model is kept frozen as the "reference", which stops the step from drifting
far from what the model already knows.

Then it checks the held-out chat questions. If the step made them clearly
worse (more than ``--max-loss-rise``, 3% by default), it throws the change
away and keeps the starting weights. ``dpo_report.json`` says what happened.

Called by ``chat_session`` after the chat fine-tune, only when there are
enough pairs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .chat_format import TEXT_TAIL
from .config import ModelConfig
from .model import StratagemLM
from .optim import PRECISIONS, autocast_context, resolve_precision
from .sft import SFTDataset, encode_messages
from .tokenizer_loader import load_tokenizer

BETA = 0.1          # how hard to push; DPO's usual value
MIN_ANSWER_TOKENS = 1


def read_pairs(path: Path) -> list[dict[str, Any]]:
    pairs = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                pair = json.loads(line)
                if isinstance(pair, dict) and pair.get("messages") and pair.get("chosen") and pair.get("rejected"):
                    pairs.append(pair)
    return pairs


def encode_answer(messages: list[dict[str, Any]], answer: str, tokenizer: Any,
                  context: int) -> tuple[list[int], int]:
    """Token ids of the chat plus the answer, and where the answer starts.

    The answer is what the model writes after ``\\n<assistant`` (``>\\n``,
    the text and the end token), exactly as in chat training. A chat too long
    for ``context`` loses its oldest tokens; a too-long answer is cut.
    """
    ids, _ = encode_messages(messages + [{"role": "assistant", "content": answer}], tokenizer, context)
    answer_length = len(tokenizer.encode(TEXT_TAIL + answer)) + 1
    limit = context + 1  # inputs are ids[:-1], so a window holds context + 1 ids
    if answer_length > limit - 2:
        keep = limit - 2
        ids = ids[: len(ids) - answer_length + keep]
        answer_length = keep
    if len(ids) > limit:
        ids = ids[len(ids) - limit:]
    return ids, len(ids) - answer_length


def answer_logprobs(model: StratagemLM, batch: list[tuple[list[int], int]], pad_id: int,
                    device: torch.device) -> torch.Tensor:
    """The sum of the log-probabilities of each answer's tokens."""
    width = max(len(ids) for ids, _ in batch) - 1
    inputs = torch.full((len(batch), width), pad_id, dtype=torch.long)
    targets = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.bool)
    for row, (ids, start) in enumerate(batch):
        inputs[row, : len(ids) - 1] = torch.tensor(ids[:-1])
        targets[row, : len(ids) - 1] = torch.tensor(ids[1:])
        # Position p predicts ids[p + 1], so the answer's tokens are predicted from start - 1 on.
        mask[row, max(start - 1, 0): len(ids) - 1] = True
    inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
    logits, _ = model(inputs)
    logprobs = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (logprobs * mask).sum(dim=-1)


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, reference_chosen: torch.Tensor,
             reference_rejected: torch.Tensor, beta: float = BETA) -> tuple[torch.Tensor, torch.Tensor]:
    """DPO's loss and, for the log, how often the liked answer is now ahead."""
    margin = (policy_chosen - reference_chosen) - (policy_rejected - reference_rejected)
    return -F.logsigmoid(beta * margin).mean(), (margin > 0).float().mean()


def _load(checkpoint: Path, device: torch.device) -> tuple[StratagemLM, ModelConfig, Any]:
    config = ModelConfig.load(checkpoint / "config.json")
    tokenizer = load_tokenizer(checkpoint / "tokenizer.json")
    model = StratagemLM(config)
    state = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.to(device), config, tokenizer


def run(checkpoint: Path, pairs_path: Path, out: Path, *, validation: Path | None = None, steps: int = 200,
        batch_size: int = 4, learning_rate: float = 1e-6, beta: float = BETA, context: int = 1024,
        max_minutes: float | None = None, max_loss_rise: float = 0.03, precision_name: str = "auto",
        seed: int = 1337) -> dict[str, Any]:
    from .sft_train import evaluate_sft, save_sft_checkpoint

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = resolve_precision(precision_name, device)
    model, config, tokenizer = _load(checkpoint, device)
    context = min(context, config.context_length)
    pairs = read_pairs(pairs_path)
    if not pairs:
        raise ValueError("no preference pairs to learn from")
    encoded = []
    for pair in pairs:
        chosen = encode_answer(pair["messages"], pair["chosen"], tokenizer, context)
        rejected = encode_answer(pair["messages"], pair["rejected"], tokenizer, context)
        encoded.append((chosen, rejected))

    held_out = SFTDataset(validation, context_length=context, tokenizer=tokenizer) if validation else None
    before = evaluate_sft(model, held_out, batch_size, device)[0] if held_out is not None else None

    # The reference model is the starting model; its scores never change, so work them out once.
    model.eval()
    with torch.no_grad(), autocast_context(device, precision):
        reference = [
            (answer_logprobs(model, [chosen], tokenizer.pad_id, device).item(),
             answer_logprobs(model, [rejected], tokenizer.pad_id, device).item())
            for chosen, rejected in encoded
        ]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    order: list[int] = []
    history = []
    step = 0
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(encoded)))
            random.shuffle(order)
        picked, order = order[:batch_size], order[batch_size:]
        with autocast_context(device, precision):
            policy_chosen = answer_logprobs(model, [encoded[i][0] for i in picked], tokenizer.pad_id, device)
            policy_rejected = answer_logprobs(model, [encoded[i][1] for i in picked], tokenizer.pad_id, device)
        ref = torch.tensor([reference[i] for i in picked], device=device)
        loss, ahead = dpo_loss(policy_chosen, policy_rejected, ref[:, 0], ref[:, 1], beta)
        if not torch.isfinite(loss):
            raise RuntimeError("the preference step produced a non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            history.append({"step": step, "loss": round(loss.item(), 5), "liked_ahead": round(ahead.item(), 3)})
            print(f"preference step {step}/{steps} | loss {loss.item():.4f} | liked answer ahead {ahead.item():.0%}")
        if deadline is not None and time.monotonic() >= deadline:
            print(f"Time limit reached at step {step}.")
            break

    model.eval()
    with torch.no_grad(), autocast_context(device, precision):
        ahead_after = sum(
            (answer_logprobs(model, [c], tokenizer.pad_id, device).item() - ref_c)
            > (answer_logprobs(model, [r], tokenizer.pad_id, device).item() - ref_r)
            for (c, r), (ref_c, ref_r) in zip(encoded, reference)
        ) / len(encoded)
    after = evaluate_sft(model, held_out, batch_size, device)[0] if held_out is not None else None
    rose = before is not None and after is not None and after > before * (1 + max_loss_rise)
    kept = not rose
    out.mkdir(parents=True, exist_ok=True)
    if kept:
        save_sft_checkpoint(out, model, config, tokenizer)
    else:
        for name in ("model.pt", "config.json", "tokenizer.json"):
            shutil.copy2(checkpoint / name, out / name)
    report = {
        "pairs": len(pairs), "steps": step, "beta": beta, "learning_rate": learning_rate,
        "heldout_before": before, "heldout_after": after,
        "liked_ahead_after": round(ahead_after, 3), "kept": kept,
        "reason": ("the held-out chat questions got clearly worse, so the change was thrown away" if rose
                   else "liked answers are now favoured and the held-out questions stayed about the same"),
        "history": history,
    }
    (out / "dpo_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    loss_line = "" if after is None else f"; held-out loss {before:.4f} -> {after:.4f}"
    print(f"Preference step {'kept' if kept else 'thrown away'}: liked answer ahead in "
          f"{ahead_after:.0%} of pairs{loss_line}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="the fine-tuned chat checkpoint to start from")
    parser.add_argument("--pairs", required=True, help="pairs.jsonl from preferences.prepare")
    parser.add_argument("--out", required=True, help="where to write the result")
    parser.add_argument("--validation-data", help="held-out chat questions; a clear rise in loss undoes the step")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--max-loss-rise", type=float, default=0.03,
                        help="largest rise in held-out loss (as a fraction) that is still kept")
    parser.add_argument("--precision", choices=PRECISIONS, default="auto")
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size, args.context) < 1 or args.learning_rate <= 0 or args.beta <= 0:
        parser.error("steps, batch-size, context, learning-rate and beta must be positive")
    if args.max_minutes is not None and args.max_minutes <= 0:
        parser.error("--max-minutes must be positive")
    report = run(Path(args.checkpoint), Path(args.pairs), Path(args.out),
                 validation=Path(args.validation_data) if args.validation_data else None,
                 steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate, beta=args.beta,
                 context=args.context, max_minutes=args.max_minutes, max_loss_rise=args.max_loss_rise,
                 precision_name=args.precision)
    if not math.isfinite(report["liked_ahead_after"]):
        raise SystemExit("the preference step went wrong")


if __name__ == "__main__":
    main()
