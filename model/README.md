# Stratagem Foundation Model

This directory is the first independently implemented neural language-model
training path for Stratagem. It is **not** a wrapper around Ollama and does not
load another vendor's model weights. `StratagemLM` is initialized from
random weights and trained directly with next-token prediction.

## Milestone 0.2: restartable training

- Full training checkpoints preserve model weights, AdamW optimizer state,
  global step, corpus SHA-256, and CPU/CUDA PyTorch RNG state.
- Checkpoints are written atomically so an interrupted write does not replace
  the previous complete checkpoint.
- `--resume` restores the training state and refuses to resume if the model
  configuration or corpus content has changed.
- `--steps` means additional steps in the current session. This makes
  scheduled, bounded sessions accumulate into one continuous training run.
- `model.pt` remains a separate inference weights file for generation.

The initial tokenizer is still a reversible byte tokenizer, not a trained BPE
vocabulary. This milestone makes training restartable; it does not make the
model an assistant yet.

## Local training

Install Python 3.10+ and a PyTorch build appropriate for your machine. For
NVIDIA GPU training on Windows, install a CUDA-enabled PyTorch build matching
your supported driver/runtime from the official PyTorch installation selector
before installing this package. Verify with:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Then:

```powershell
cd model
python -m pip install -e ".[dev]"
stratagem-train --data .\corpus.txt --steps 500 --checkpoint-every 100 --context 128 --width 128 --heads 4 --layers 2 --batch-size 8 --out .\checkpoints\stratagem-tiny
# Later session: resumes model, optimizer and RNG state.
stratagem-train --data .\corpus.txt --steps 500 --resume --checkpoint-every 100 --context 128 --width 128 --heads 4 --layers 2 --batch-size 8 --out .\checkpoints\stratagem-tiny
```

A resumed run must use the same model dimensions and exact corpus bytes. If
the corpus changes, start a new checkpoint directory or deliberately build a
future data-versioning workflow; the trainer will not silently mix datasets.

## Windows self-hosted runner sessions

The repository includes `scripts/train-session.ps1` and
`.github/workflows/stratagem-local-training.yml`. Once that workflow is
merged into the default branch, it can run a bounded session every 30 minutes
on a Windows x64 self-hosted GitHub runner. Manual runs are also available via
Actions > Stratagem local training sessions > Run workflow.

By default, the script expects:
- Corpus: `%USERPROFILE%\StratagemTraining\corpus.txt`
- Checkpoints: `%USERPROFILE%\StratagemTraining\checkpoints\stratagem-base`
- Session length: 500 optimizer steps

Override these with runner-account environment variables:
- `STRATAGEM_CORPUS_PATH`: absolute path to the UTF-8 corpus.
- `STRATAGEM_TRAINING_DIR`: persistent directory for checkpoints.
- `STRATAGEM_SESSION_STEPS`: number of optimizer steps per session.
- `STRATAGEM_PYTHON`: optional path to the Python executable.
- `STRATAGEM_ALLOW_CPU=1`: explicit opt-in to CPU training when CUDA is unavailable. GPU training is required by default for unattended sessions.

Set environment variables for the Windows account that actually runs the
GitHub runner, then restart that runner so it receives them. If the runner is
installed as a Windows service under a different account, its `USERPROFILE`
may not be your normal interactive profile. Configure explicit absolute paths
to avoid writing data into the wrong profile.

Install CUDA-enabled PyTorch in that runner account's Python environment before
the first training run. The script reports whether CUDA is visible; it does
not install or replace PyTorch with a CPU build. Check the report before
allowing unattended training.

The workflow is deliberately bounded and serialized: it does not hold a
GitHub Actions job open indefinitely, and it will not run two training sessions
concurrently. Scheduled workflows are activated from the repository's default
branch, so this workflow must be merged before the 30-minute schedule becomes
active. GitHub scheduled events can be delayed, and the PC must remain awake,
connected, and the runner online. The workflow cannot override Windows sleep
settings.

**Security:** self-hosted runners execute repository code on your PC. Keep this
workflow restricted to trusted repository code, do not run it for fork pull
requests, and do not place personal credentials or private data in the corpus.
Keep datasets and checkpoints outside Git; the workflow only checks out code.

## Prepare a corpus

Provide a UTF-8 text file that you have the rights to use. Do not train on
private conversations, credentials, personal data, or copyrighted corpora
without appropriate permission. Deduplicate and quality-filter data before
large runs. A small text file is suitable only for smoke tests, not useful
general language pretraining.

## Current limitations

This remains an engineering baseline, not a useful assistant model yet. A
small randomly initialized model trained on a small corpus will produce poor
text. There is no trained BPE tokenizer, validation/evaluation suite,
distributed training, instruction tuning, safety alignment, or inference KV
cache yet. A 12 GB consumer GPU is suitable for small experiments, not
frontier-scale foundation-model pretraining.

## Planned milestones

1. Train a Stratagem BPE tokenizer and add data-quality/deduplication tooling.
2. Add validation splits, learning-rate scheduling, mixed precision, and
   benchmark reporting.
3. Build curated pretraining data pipelines and scalable distributed training.
4. Add supervised instruction tuning, preference optimization, and safety tests.
5. Integrate native Stratagem checkpoints with the desktop/bridge without
   making external model runtimes mandatory.
