"""The sizes of Stratagem's text model, and what each needs.

Each size is a named recipe: the model's shape plus the training settings that
go with it. ``scripts/train-session.ps1`` asks this module for the settings
of the size named in ``model/text_model.json``, so changing that one file
(in a pull request) is how the training PC moves to another size.

``plan`` estimates, for a size, how many parameters it has, how much graphics
card memory training takes, and how much text it wants. Run
``python -m stratagem_model.model_sizes`` to print the table.

Sizes are trained from scratch: weights of one size can't be loaded into
another, so moving to a new size starts that model's training at step 0.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ModelConfig

# Chinchilla (Hoffmann et al. 2022): a model learns most for its training
# cost from about 20 tokens of text per parameter.
TOKENS_PER_PARAMETER = 20
# Reading the same text more than about 4 times stops helping
# (Muennighoff et al. 2023, "Scaling Data-Constrained Language Models").
MAX_USEFUL_REPEATS = 4

CHOICE_FILE = Path(__file__).resolve().parent.parent / "text_model.json"


@dataclass(frozen=True)
class TextModelSize:
    name: str
    description: str
    width: int
    layers: int
    heads: int
    context: int = 2048
    batch_size: int = 8
    grad_accum: int = 2
    learning_rate: float = 3e-4
    warmup_steps: int = 1000
    total_steps: int = 100_000
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta2: float = 0.999
    z_loss: float = 0.0
    qk_norm: bool = False
    scaled_init: bool = False

    def config(self, vocab_size: int) -> ModelConfig:
        return ModelConfig(vocab_size=vocab_size, context_length=self.context, d_model=self.width,
                           n_heads=self.heads, n_layers=self.layers, qk_norm=self.qk_norm,
                           scaled_init=self.scaled_init)

    def train_args(self) -> list[str]:
        """Command-line options for ``stratagem_model.train``."""
        args = [
            "--context", str(self.context), "--width", str(self.width), "--heads", str(self.heads),
            "--layers", str(self.layers), "--batch-size", str(self.batch_size),
            "--grad-accum", str(self.grad_accum), "--warmup-steps", str(self.warmup_steps),
            "--learning-rate", f"{self.learning_rate:g}", "--total-steps", str(self.total_steps),
            "--min-lr-ratio", f"{self.min_lr_ratio:g}", "--weight-decay", f"{self.weight_decay:g}",
            "--fit-memory",
        ]
        if self.beta2 != 0.999:
            args += ["--beta2", f"{self.beta2:g}"]
        if self.z_loss:
            args += ["--z-loss", f"{self.z_loss:g}"]
        if self.qk_norm:
            args.append("--qk-norm")
        if self.scaled_init:
            args.append("--scaled-init")
        return args

    @property
    def tokens_per_step(self) -> int:
        return self.context * self.batch_size * self.grad_accum


SIZES: dict[str, TextModelSize] = {
    # The word-piece model trained since 28 Dec 2026. Its settings must stay
    # exactly as they are, or its saved run can't be resumed.
    "71m": TextModelSize(
        name="71m",
        description="the word-piece model trained since 28 Dec 2026",
        width=640, layers=12, heads=10,
    ),
    # About 2.2 times bigger, deeper rather than wider (deeper helps small
    # models most), with the steadier recipe: AdamW beta2 0.95, a small
    # z-loss, normalized queries and keys and smaller residual starts.
    "155m": TextModelSize(
        name="155m",
        description="2.2x bigger, with the steadier training recipe",
        width=768, layers=20, heads=12,
        # Micro-batch 4 ran out of memory on the RTX 5070 in the trial (30 Dec
        # 2026); 2 x 8 fits and keeps the same 32,768 word pieces per step.
        batch_size=2, grad_accum=8,
        warmup_steps=2000, total_steps=120_000,
        beta2=0.95, z_loss=1e-4, qk_norm=True, scaled_init=True,
    ),
}

DEFAULT_SIZE = "71m"


def parameter_count(config: ModelConfig) -> int:
    """Parameters of ``StratagemLM`` for ``config`` (output layer shares the embedding)."""
    d, layers, vocab = config.d_model, config.n_layers, config.vocab_size
    bias = 1 if config.bias else 0
    attention = d * 3 * d + bias * 3 * d + d * d + bias * d
    mlp = d * 4 * d + bias * 4 * d + 4 * d * d + bias * d
    norms = 2 * 2 * d
    if config.qk_norm:
        norms += 2 * (d // config.n_heads)
    per_layer = attention + mlp + norms
    return vocab * d + config.context_length * d + layers * per_layer + 2 * d


def training_memory_bytes(config: ModelConfig, micro_batch: int) -> int:
    """A rough upper estimate of graphics card memory for one training step.

    Weights, gradients and AdamW's two averages are 4 bytes each per
    parameter. Activations kept for the backward pass are about 34 x width
    bytes per token per layer in bf16 with fused attention (Korthikanti et al.
    2022, without the attention-score term that fused attention avoids), plus
    the output scores, which PyTorch's loss keeps in fp32 twice.
    """
    params = parameter_count(config)
    tokens = micro_batch * config.context_length
    state = 16 * params
    activations = 34 * config.d_model * tokens * config.n_layers
    logits = 3 * 4 * tokens * config.vocab_size
    return state + activations + logits


def plan(size: TextModelSize, vocab_size: int = 16384, gpu_bytes: float = 11.9e9) -> dict:
    config = size.config(vocab_size)
    params = parameter_count(config)
    memory = training_memory_bytes(config, size.batch_size)
    wanted = TOKENS_PER_PARAMETER * params
    return {
        "name": size.name,
        "parameters": params,
        "training_memory_gb": round(memory / 1e9, 1),
        "fits_12gb_card": memory <= 0.9 * gpu_bytes,
        "tokens_wanted": wanted,
        "fewest_unique_tokens": wanted // MAX_USEFUL_REPEATS,
        "tokens_per_step": size.tokens_per_step,
        "steps_for_tokens_wanted": -(-wanted // size.tokens_per_step),
        # Training cost per token is about 6 x parameters (forward and backward).
        "relative_cost_per_token": round(params / parameter_count(SIZES["71m"].config(vocab_size)), 2),
    }


def chosen_size(path: Path = CHOICE_FILE) -> TextModelSize:
    """The size named in ``model/text_model.json`` (the 71m model if the file is missing)."""
    if not path.is_file():
        return SIZES[DEFAULT_SIZE]
    data = json.loads(path.read_text(encoding="utf-8"))
    name = data.get("size", DEFAULT_SIZE)
    if name not in SIZES:
        raise ValueError(f"{path}: unknown text model size {name!r}; choose one of {', '.join(SIZES)}")
    return SIZES[name]


MAIN_FOLDER = "stratagem-bpe"
TRIAL_FOLDER = "stratagem-bpe-trial"
DEFAULT_TRIAL_STEPS = 3000
SHAPE_KEYS = ("context_length", "d_model", "n_heads", "n_layers", "qk_norm", "scaled_init")


def run_label(size: str, trial: bool = False) -> str:
    """The name a size's sessions get in logs/sessions.jsonl. The 71m model
    keeps its old name, so its history carries on."""
    label = MAIN_FOLDER if size == "71m" else f"{MAIN_FOLDER}-{size}"
    return label + "-trial" if trial else label


def _shape(folder: Path) -> dict | None:
    try:
        saved = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config = ModelConfig(**saved)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return {key: getattr(config, key) for key in SHAPE_KEYS}


def size_shape(size: TextModelSize) -> dict:
    config = size.config(16384)
    return {key: getattr(config, key) for key in SHAPE_KEYS}


def size_of(folder: Path) -> str | None:
    """The size name of a saved checkpoint, or None if it matches no size."""
    shape = _shape(folder)
    for name, size in SIZES.items():
        if shape == size_shape(size):
            return name
    return None


def saved_step(folder: Path) -> int:
    """Steps a checkpoint folder has trained (from progress.json, written at each save)."""
    try:
        return int(json.loads((folder / "progress.json").read_text(encoding="utf-8"))["step"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return 0


def _move(source: Path, target: Path, notes: list[str], why: str) -> Path:
    if target.exists():
        target = target.with_name(f"{target.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    source.rename(target)
    good = source.with_name(source.name + "-good")
    if good.is_dir():
        good_target = target.with_name(target.name + "-good")
        if not good_target.exists():
            good.rename(good_target)
    notes.append(f"{why}: {source.name} -> {target.name}")
    return target


def session_plan(checkpoints: Path, choice_path: Path = CHOICE_FILE) -> dict:
    """Decide which text model this session trains, moving folders if the size changed.

    * The model in ``model/text_model.json`` ("size") always trains in
      ``checkpoints/stratagem-bpe``, which the chat and the app read.
    * When the size changes, the model there is moved aside to
      ``stratagem-bpe-<its size>`` (with its ``-good`` copy), never deleted.
      Moving back to a size that was kept aside picks it up again where it
      stopped. A finished trial of the new size carries on in its place.
    * With "trial" set to another size, text sessions train that size in
      ``stratagem-bpe-trial`` until it has done "trial_steps" steps, then go
      back to the main model. The chat and the app never read the trial.
    """
    choice = json.loads(choice_path.read_text(encoding="utf-8")) if choice_path.is_file() else {}
    size = chosen_size(choice_path)
    trial_name = choice.get("trial")
    if trial_name is not None and trial_name not in SIZES:
        raise ValueError(f"{choice_path}: unknown trial size {trial_name!r}")
    trial_steps = int(choice.get("trial_steps", DEFAULT_TRIAL_STEPS))
    checkpoints.mkdir(parents=True, exist_ok=True)
    main_dir, trial_dir = checkpoints / MAIN_FOLDER, checkpoints / TRIAL_FOLDER
    notes: list[str] = []

    # A config.json that can't be read (cut short by a power cut) is not a size
    # change: leave the folder where it is so train_guard can repair it.
    main_shape = _shape(main_dir)
    if main_shape is not None and main_shape != size_shape(size):
        old = size_of(main_dir) or "old"
        _move(main_dir, checkpoints / f"{MAIN_FOLDER}-{old}", notes,
              f"The text model changed to {size.name}; kept the {old} model aside")
    if not main_dir.exists():
        kept = checkpoints / f"{MAIN_FOLDER}-{size.name}"
        if (kept / "config.json").is_file() and _shape(kept) == size_shape(size):
            kept.rename(main_dir)
            good = kept.with_name(kept.name + "-good")
            if good.is_dir() and not (checkpoints / f"{MAIN_FOLDER}-good").exists():
                good.rename(checkpoints / f"{MAIN_FOLDER}-good")
            notes.append(f"Went back to the {size.name} model kept in {kept.name}")
        elif (trial_dir / "config.json").is_file() and _shape(trial_dir) == size_shape(size):
            trial_dir.rename(main_dir)
            notes.append(f"Carried on from the {size.name} trial ({saved_step(main_dir):,} steps)")

    plan = {"size": size.name, "folder": MAIN_FOLDER, "checkpoint": str(main_dir),
            "label": run_label(size.name), "trial": False, "args": size.train_args(),
            "tokens_per_step": size.tokens_per_step}
    if trial_name and trial_name != size.name:
        trial = SIZES[trial_name]
        trial_shape = _shape(trial_dir)
        if trial_shape is not None and trial_shape != size_shape(trial):
            _move(trial_dir, checkpoints / f"{TRIAL_FOLDER}-{size_of(trial_dir) or 'old'}", notes,
                  "Kept an older trial aside")
        step = saved_step(trial_dir)
        if step < trial_steps:
            plan = {"size": trial.name, "folder": TRIAL_FOLDER, "checkpoint": str(trial_dir),
                    "label": run_label(trial.name, trial=True), "trial": True, "args": trial.train_args(),
                    "tokens_per_step": trial.tokens_per_step, "trial_step": step, "trial_steps": trial_steps}
            notes.append(f"Trying the {trial.name} model: step {step:,} of a {trial_steps:,}-step trial")
    plan["notes"] = notes
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Show or use Stratagem's text model sizes.")
    parser.add_argument("--size", help="a size name (default: the one in model/text_model.json)")
    parser.add_argument("--train-args", action="store_true",
                        help="print the training options for the size as JSON (used by train-session.ps1)")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--session-plan", metavar="CHECKPOINTS",
                        help="decide which text model this session trains (moves folders when the size "
                             "changed) and print it as JSON")
    args = parser.parse_args()
    if args.session_plan:
        print(json.dumps(session_plan(Path(args.session_plan))))
        return
    if args.size and args.size not in SIZES:
        parser.error(f"unknown size {args.size!r}; choose one of {', '.join(SIZES)}")
    size = SIZES[args.size] if args.size else chosen_size()
    if args.train_args:
        print(json.dumps({"name": size.name, "args": size.train_args(),
                          "tokens_per_step": size.tokens_per_step, "settings": asdict(size)}))
        return
    print(f"Chosen size: {chosen_size().name}")
    for item in SIZES.values():
        p = plan(item, args.vocab_size)
        print(f"{item.name:>6}: {p['parameters'] / 1e6:6.1f}M parameters | about {p['training_memory_gb']} GB "
              f"to train | wants {p['tokens_wanted'] / 1e9:.1f}B tokens (at least "
              f"{p['fewest_unique_tokens'] / 1e9:.2f}B different) | {p['relative_cost_per_token']}x the cost "
              f"per token of 71m | {item.description}")


if __name__ == "__main__":
    main()
