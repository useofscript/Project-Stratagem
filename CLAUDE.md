# Project Stratagem: rules for working in this repo

Stratagem is an independently trained AI: its own tokenizer, model, training,
evaluation, inference, desktop app and permission-gated tools. **Not a
wrapper.** Never add another vendor's model, weights, embeddings or a cloud AI
API to the model or the app. Ollama and the bridge are optional connectors
from the old control panel, not part of Stratagem's brain.

## Who this is for

The owner (Script) is a beginner coder. Explain changes in plain, short words:
what changed and what it means for them. Keep everything local-first: no
telemetry, no cloud services, no API keys.

## Hardware target

- Training PC: Windows 11, one RTX 5070 (12 GB), self-hosted GitHub Actions
  runner in `C:\actions-runner-stratagem` (started with `./run.cmd`, by hand or by the
  sign-in task from `scripts/runner-autostart.ps1`; see `docs/RUNNER_AUTOSTART.md`).
- Training data and checkpoints live in `%USERPROFILE%\StratagemTraining`
  (`checkpoints\`, `logs\sessions.jsonl`, `logs\report-card.jsonl`).
- Design for 12 GB: bf16, small batches, resumable sessions that fit the
  30-minute schedule. Don't assume more GPUs.

## Stack

| Part | Where | Language |
|---|---|---|
| Model, tokenizer, training, eval, server | `model/stratagem_model/` | Python 3.11, PyTorch |
| Desktop chat app (`Project-Stratagem.exe`) | `src/` | Rust 2024, eframe/egui |
| Training sessions on the PC | `scripts/*.ps1`, `.github/workflows/stratagem-*.yml` | PowerShell 7 |
| Optional prompt bridge, Cloudflare worker | `bridge/`, `worker/` | Node.js |

The app talks to `stratagem-serve` (OpenAI-style `/v1/chat/completions`) on
`127.0.0.1:11436`. Tool calls are proposed by the model and run by the app,
which checks permissions (Ask / Always allow / Never allow) first.

## Test and run

```
cd model && python -m pytest -q        # model tests (CPU torch is enough)
cd model && ruff check .                # Python mistake check (pip install -e ".[lint]")
cargo test                             # app tests
cargo build --release                  # Windows app
node --test bridge/bridge.test.mjs     # bridge tests
node --test worker/index.test.mjs      # worker tests
```

CI: `model.yml` runs the Python check (`ruff check`, rules in
`model/pyproject.toml`) and the Python tests; `build-windows.yml` runs the bridge and
worker tests, `cargo fmt --all` (it formats, it doesn't fail on style),
`cargo check`, `cargo test` and the release build. Don't reformat files you
didn't change: run `rustfmt` on your own files only.

Screenshots of the app on Linux: `xvfb-run` with `STRATAGEM_DEMO_SETTINGS=<tab>`
or `STRATAGEM_DEMO_SEND=<message>` (debug builds only).

## How to work

- On "Continue": look over the repo, pick the next improvement yourself,
  build it, test it, open a small PR, merge when all checks pass, move on.
  Don't keep asking which thing to work on.
- Ask Script first before: spending money, public posts, deleting branches or
  history, repository settings or permissions, real user data, installing
  anything on the training PC, starting a new kind of training run there, or
  changing how the GPU is shared.
- Data: openly licensed only (public domain, MIT, Apache-2.0, CC-BY and the
  like). Record the source and licence of everything you import; leave out
  anything without a clear licence. Every source must be listed in
  `model/stratagem_model/data_sources.py` and `docs/DATA_SOURCES.md` (a test
  checks this).
- Keep the training data format and the app in step: `builtin_tools.json` and
  `chat_format.py` define what the model was trained on, and the app reads
  the same files.
- Don't claim the model can do something until a run or the report card
  shows it.
