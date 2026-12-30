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

## Reading files

Stratagem can read text files, code and PDFs you give it. They are turned
into text locally (no outside services) and placed in the prompt inside a
`<file name="..." type="...">` block:

```powershell
stratagem-read-file .\notes.pdf            # show what Stratagem would read
stratagem-generate --checkpoint .\checkpoints\stratagem-60m --file .\Sword.luau --prompt "What does this do?"
```

`stratagem-serve` accepts the same files as OpenAI-style `file` content
parts. Pictures are answered when the server is started with
`--vision-checkpoint` (a folder from `stratagem-vision-train`); otherwise
they are refused with a clear message.
The current model only reads 512 bytes at a time, so long files are cut.
See `docs/MULTIMODAL.md` for the plan, including images.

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

## Learning-rate schedule, mixed precision and larger batches

`stratagem-train` can now shape the learning rate, use bf16 on the GPU, and
build a bigger effective batch than fits in memory at once:

- `--warmup-steps N` raises the rate linearly from 0 to `--learning-rate`
  over the first N optimizer steps.
- `--total-steps N` is the planned length of the whole run, across every
  session. After warmup the rate follows a cosine curve down to
  `--min-lr-ratio` times the peak (0.1 by default) and stays there.
  Without it the rate stays constant after warmup, as before.
- `--grad-accum N` adds up gradients from N batches before each update, so
  the effective batch is `--batch-size` x N sequences. This is the main way
  to train with larger batches on a 12 GB GPU.
- `--precision auto` (the default) uses bf16 autocast on GPUs that support
  it and plain fp32 elsewhere. Weights and optimizer state stay in fp32.
  Use `--precision fp32` to turn it off.

The rate is worked out from the global step, so a resumed session picks up
the curve exactly where it stopped. The checkpoint records the schedule,
batch size and accumulation, and `--resume` refuses to continue if they
changed, the same way it refuses a changed corpus. Older checkpoints
without these settings still resume. A NaN or infinite loss or gradient now
stops training before the weights are updated, so the last checkpoint stays
usable.

```powershell
stratagem-train --data .\corpus.txt --steps 500 --total-steps 20000 --warmup-steps 500 --grad-accum 4 --batch-size 8 --out .\checkpoints\stratagem-base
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
- Checkpoints: `%USERPROFILE%\StratagemTraining\checkpoints\stratagem-60m` (the earlier
  3.3M-parameter run stays in `stratagem-base`)
- Model: about 60 million parameters (12 layers, width 640, 10 heads,
  512-byte context), bf16, batch 16 with 2-step gradient accumulation,
  1000 warmup steps
- Session length: up to 18 minutes of training (`STRATAGEM_SESSION_MINUTES`),
  then a checkpoint

Override these with runner-account environment variables:
- `STRATAGEM_CORPUS_PATH`: path to the UTF-8 training corpus.
- `STRATAGEM_VALIDATION_CORPUS_PATH`: optional path to a separate UTF-8 held-out corpus. When configured, every saved session checkpoint is evaluated against it and the summary records validation loss/perplexity and its SHA-256. Keep the file unchanged when resuming; changing it starts a new checkpoint lineage from the previous model weights.
- `STRATAGEM_TRAINING_DIR`: persistent directory for checkpoints.
- `STRATAGEM_SESSION_STEPS`: most optimizer steps per session.
- `STRATAGEM_SESSION_MINUTES`: most minutes of training per session.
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

For a beginner-friendly, step-by-step setup guide and a read-only runner
check you can run from the Actions tab, see `docs/WINDOWS_RUNNER.md`.

The 30-minute schedule is off by default, so nothing trains on its own
before you have a reviewed corpus and a working runner. Manual runs work at
any time. To turn the schedule on, add a repository variable named
`STRATAGEM_SCHEDULED_TRAINING` with the value `true` (Settings > Secrets and
variables > Actions > Variables). Delete the variable or change its value to
turn the schedule off again. While it is off, scheduled runs show as skipped
instead of waiting for a runner.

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

## Chat goes first

Training and the chat server share one graphics card. While the server is
answering, it touches `chat-active` in the StratagemTraining folder about once
a second, and text, chat and picture training wait between steps until chat
has been quiet for 5 seconds. Nothing in the weights or checkpoints changes;
training just starts its next step later, and the wait counts toward the
session's time limit. If the server stops, the file goes stale and training
carries on by itself.

Turn it off with `--no-chat-priority` (training or server) or
`STRATAGEM_CHAT_PRIORITY=0`. `STRATAGEM_CHAT_SIGNAL` moves the file.

## Prepare a corpus

Provide a UTF-8 text file that you have the rights to use. Do not train on
private conversations, credentials, personal data, or copyrighted corpora
without appropriate permission. Deduplicate and quality-filter data before
large runs. A small text file is suitable only for smoke tests, not useful
general language pretraining.

## Current limitations

This remains an engineering baseline, not a useful assistant model yet. A
small randomly initialized model trained on a small corpus will produce poor
text. The repository now includes experimental BPE tokenization, held-out
pretraining validation, assistant-only SFT, structured tool-call training,
permission-gated MCP execution, native inference, and a request-local KV cache.
These are infrastructure milestones, not evidence of model competence.
Distributed training, large-scale curated data, preference optimization, and
comprehensive safety alignment remain future work. A 12 GB consumer GPU is
suitable for small experiments, not frontier-scale foundation-model pretraining.

## Planned milestones

1. Train a Stratagem BPE tokenizer and add data-quality/deduplication tooling.
2. Add validation splits, learning-rate scheduling, mixed precision, and
   benchmark reporting.
3. Build curated pretraining data pipelines and scalable distributed training.
4. Add supervised instruction tuning, preference optimization, and safety tests.
5. Integrate native Stratagem checkpoints with the desktop/bridge without
   making external model runtimes mandatory.


## Sysfix/Fyxa seed corpus

The importer accepts the Sysfix/Fyxa JSONL schema (`user`, `fyxa`, optional
`reward`) and converts it into a separated UTF-8 text corpus. It is a new,
standalone Stratagem utility; it does not import Sysfix runtime code or require
Sysfix to be installed.

```powershell
stratagem-prepare-corpus `
  --input C:\path\to\Sysfix\data\corpus_network2.jsonl `
  --input C:\path\to\Sysfix\data\corpus_systemd2.jsonl `
  --output C:\Users\YOUR_USER\StratagemTraining\corpus.txt
```

The default filter keeps records with reward >= 0.8, removes duplicate
question/answer pairs, rejects malformed records, and excludes a conservative
set of destructive/high-disruption command patterns. It writes a
`corpus.txt.report.json` audit report. Review that report and inspect the
examples before unattended training. `--allow-risky` disables the command
filter and should only be used after manual review.

The current Sysfix repository contains two curated files with 31
question/answer examples (16 network and 15 systemd). This is useful as a
domain-specific smoke-test/seed corpus, not enough data to pretrain a capable
general-purpose model. The importer does not copy those private source files
into this repository; point it at a local, authorized checkout.

Sysfix's separate runtime feedback file (`training_signals.jsonl`) is stored
locally under the user's Sysfix configuration directory and is not committed
to Git. It may contain user-entered feedback, so do not export or train on it
automatically. Any later use should be explicit, reviewed, and scrubbed of
personal data.

Do not train on private conversations, credentials, personal data, or
copyrighted corpora without appropriate permission. Keep datasets and
checkpoints outside Git.

## General-purpose supervised fine-tuning

Stratagem's SFT input is JSONL with one conversation per line:

```json
{"messages":[{"role":"system","content":"Be accurate."},{"role":"user","content":"Write a Rust function."},{"role":"assistant","content":"fn example() {}"}],"metadata":{"domain":"code","source":"owned-or-licensed-source","license":"documented-license"}}
```

The initial SFT utility supports `system`, `user`, `assistant`, and `tool`
message roles. It masks system, user, and tool tokens from the loss; only
assistant content and assistant end markers are training targets. This avoids
teaching the model to imitate user prompts as assistant responses.

Run a bounded fine-tuning session from an existing Stratagem checkpoint:

```powershell
stratagem-sft --checkpoint .\checkpoints\stratagem-base --data .\sft-train.jsonl --out .\checkpoints\stratagem-sft --steps 500 --batch-size 2 --context 256
```

`stratagem-sft` takes the same `--warmup-steps`, `--min-lr-ratio`,
`--grad-accum` and `--precision` options as pretraining. `--decay cosine`
lowers the rate to `--min-lr-ratio` of the peak by the last step. With
`--validation-data` it scores the held-out conversations before training,
every `--eval-every` steps, and at the end. The score is the loss on
assistant tokens only, averaged over every assistant token in the file, so
it can be compared between runs on the same validation file:

```powershell
stratagem-sft --checkpoint .\checkpoints\stratagem-base --data .\datasets\v1\train.jsonl --validation-data .\datasets\v1\validation.jsonl --out .\checkpoints\stratagem-sft --steps 500 --warmup-steps 25 --decay cosine --grad-accum 4
```

With `--validation-data`, `--out` keeps the weights with the best
validation score, not the last ones. The score before any training counts
too, so if fine-tuning only makes things worse, `--out` keeps the starting
model. The final weights go to `--out\last`, and `--out\sft_report.json`
lists every validation score and the best step. Add
`--early-stop-patience N` to stop after N validation checks in a row
without improvement, and `--min-delta` to set how big a drop counts as an
improvement. Without `--validation-data`, `--out` holds the final weights
as before.

Fine-tuning can now be stopped and continued. Every `--checkpoint-every`
steps (100 by default) it saves `sft_state.pt` in `--out` with the weights,
optimizer state, validation history and random state. Run the same command
again with `--resume` to carry on from there. It refuses if the base model,
the data files or the training settings changed, and a new run without
`--resume` refuses to overwrite a folder that already holds one. After a
resume the training examples are shuffled again from the saved random
state, so the exact batch order can differ from an uninterrupted run.

The SFT trainer does not yet support distributed training. Keep domain and license provenance in dataset
metadata and evaluate each capability separately before combining datasets.
See [the general-purpose model roadmap](../docs/GENERAL_PURPOSE_MODEL_ROADMAP.md).

## Prepare a reproducible SFT dataset

Before fine-tuning, validate and split conversational JSONL records:

```powershell
stratagem-prepare-sft --input .\raw-sft.jsonl --output-dir .\datasets\v1 --validation-fraction 0.1 --seed 1337
stratagem-sft --checkpoint .\checkpoints\stratagem-base --data .\datasets\v1\train.jsonl --out .\checkpoints\stratagem-sft --steps 500
```

Each record must include a `messages` array and a `metadata` object with
non-empty `source` and `license` fields. The preparation command validates
message roles and content, requires an assistant response, removes exact
duplicate conversations, and writes deterministic train/validation splits plus
a SHA-256 manifest. It never fetches data or assumes that a source is legally
usable: the declared license still needs human review. A one-record dataset
remains in the training split and has no validation record.

Exact duplicates are always removed. Add `--near-duplicate-threshold 0.7`
to also remove conversations that are almost the same as an earlier one,
such as a copy with a few words changed. Similarity is measured on
overlapping 5-word sequences, so changing one word in a 40-word answer
already lowers it to about 0.75; 0.7 catches small edits, and higher values
only catch closer copies. The first copy is kept, and `manifest.json` lists
each removed record with the one it matched. It is off by default so that
re-running an existing dataset version gives the same files.

## Check that evaluation data is not in the training data

A validation or benchmark score is only meaningful if the model never saw
the same text while training. `stratagem-check-contamination` compares
evaluation files against training files and lists every evaluation document
that overlaps:

```powershell
stratagem-check-contamination --train .\corpus.txt --train .\datasets\v1\train.jsonl --eval .\datasets\v1\validation.jsonl --report .\datasets\v1\contamination.json
```

It lowercases the text, splits it into words, and checks 13-word sequences
(`--ngram`). A document is flagged when at least half of its sequences
(`--threshold 0.5`) also appear in training data, or when a document too
short for that is an exact copy of a training document. Plain-text files are
split into documents at blank lines; JSONL files are read as conversations,
including tool-call arguments. Add `--fail-on-contamination` to make the
command exit with an error when anything is flagged, for example before a
benchmark run. It reads local files only and keeps hashes of the training
text in memory, so very large corpora need a machine with enough RAM.

## Experimental Stratagem byte-level BPE tokenizer

A trainable tokenizer prototype is available:

```powershell
stratagem-tokenizer-train --input .\datasets\v1\train.jsonl --out .\tokenizer-bpe.json --merges 2000 --min-frequency 2
```

The implementation starts with all 256 byte values and learns deterministic
byte-pair merges. It is lossless for UTF-8 text and saves its vocabulary and
merge order in a versioned JSON file. Multiple `--input` arguments can be
provided to combine corpus files. Use `--format sft-jsonl` for the prepared
conversation format; this trains on message contents and role markers rather
than JSON serialization or provenance metadata.

**Compatibility warning:** this is a tokenizer-training milestone, not yet a
drop-in replacement for `ByteTokenizer`. Existing model checkpoints have a
259-token embedding/output vocabulary. A learned BPE vocabulary changes token
IDs and vocabulary size, so the model configuration and embedding weights must
be created or migrated consistently before using it for pretraining or SFT.
Do not substitute a BPE tokenizer into an existing byte-token checkpoint.
The initial trainer also reads input files into memory and uses a simple
whole-stream BPE algorithm; large-corpus streaming and boundary-aware training
are future improvements.

### Using a BPE tokenizer end to end

The native pretraining, generation, and SFT commands now load the tokenizer
stored with the checkpoint. To pretrain with a learned BPE tokenizer:

```powershell
stratagem-tokenizer-train --input .\corpus.txt --out .\tokenizer-bpe.json --merges 2000
stratagem-train --data .\corpus.txt --tokenizer .\tokenizer-bpe.json --out .\checkpoints\stratagem-bpe --steps 1000
stratagem-generate --checkpoint .\checkpoints\stratagem-bpe --prompt "Hello" --tokens 80
stratagem-sft --checkpoint .\checkpoints\stratagem-bpe --data .\datasets\v1\train.jsonl --out .\checkpoints\stratagem-bpe-sft
```

The checkpoint stores its tokenizer beside the model. Training resume verifies
the tokenizer fingerprint as well as the corpus hash and model configuration.
A tokenizer mismatch is rejected rather than silently resuming with changed
token IDs. Existing byte-token checkpoints continue to load using their
stored tokenizer.

## Held-out pretraining validation

Keep a separate validation text file that is not included in the training
corpus. Stratagem can report validation loss and perplexity at each checkpoint:

```powershell
stratagem-train --data .\train.txt --validation-data .\validation.txt --tokenizer .\tokenizer-bpe.json --out .\checkpoints\stratagem-bpe --steps 1000 --checkpoint-every 100 --eval-batches 20
```

Validation windows are selected deterministically and evaluation runs without
gradient updates. The training checkpoint records the validation file hash;
resuming with a different validation file is rejected. Keep evaluation data
held out and remove exact or near-duplicate overlap during dataset preparation.
Perplexity is a diagnostic for next-token prediction, not a measure of coding,
reasoning, writing, or agent-task competence.

## Structured tool-call SFT records

Assistant tool calls are represented explicitly rather than as ordinary
assistant prose. A message can contain a `tool_calls` array:

```json
{
  "role": "assistant",
  "tool_calls": [
    {
      "id": "call_001",
      "name": "mcp__weather__get_forecast",
      "arguments": {"location": "Tokyo"}
    }
  ]
}
```

The SFT encoder serializes this into a dedicated assistant tool-call marker
and trains the model on the structured JSON payload. Tool-result messages are
context only and are masked from the loss; the assistant's subsequent response
is trained normally. Tool names and arguments are data, not permission grants.
A separate runtime must validate schemas, enforce user permissions, and execute
MCP calls. This PR does not implement MCP connectivity or execution.


## Native local inference API

Stratagem can load its own checkpoint and expose a local OpenAI-compatible
chat API. This is separate from the Ollama bridge and does not use third-party
model weights. See [NATIVE_INFERENCE.md](NATIVE_INFERENCE.md) for startup,
request examples, authentication, and current limitations.

```powershell
stratagem-serve --checkpoint .\checkpoints\stratagem-sft --host 127.0.0.1 --port 11436
```

The first native server milestone supports non-streaming chat completions.
It is an experimental API, not evidence that an untrained checkpoint is
assistant-capable.


## Native local inference API

The native inference server loads Stratagem's own checkpoint and exposes an
OpenAI-compatible local chat API, without requiring Ollama for target
generation. It also implements a small set of Ollama discovery routes so the
existing bridge can forward target requests to it. See
[NATIVE_INFERENCE.md](NATIVE_INFERENCE.md) for setup and limitations.

    stratagem-serve --checkpoint .\checkpoints\stratagem-sft --host 127.0.0.1 --port 11436

For bridge use, set OLLAMA_URL to the native server and
STRATAGEM_FAST_MODE=true. The optimizer remains an Ollama-only component.


## 8-bit copy on the CPU

When `stratagem-serve` answers on the processor (no GPU, or the GPU couldn't
load the model), it makes an 8-bit copy of the model's linear layers at start
(about a quarter of the size). It uses that copy only if it scores within a
hair of the normal copy on a few practice texts and is clearly faster on this
processor; otherwise it keeps the normal copy. The start-up line says which.
On the GPU nothing changes: the model already runs in half precision there.

`--quantize auto` (default), `int8` (use it whenever it passes the quality
check) or `off`; or `STRATAGEM_QUANTIZE`. `/health` shows `"weights": "int8"`
when it's in use.

## Benchmark native inference

Measure prefill throughput separately from autoregressive decode, and compare
the KV-cached decode path against a full-context recomputation baseline:

```powershell
stratagem-benchmark --checkpoint .\\checkpoints\\stratagem-base --device auto --prompt-tokens 128 --generated-tokens 64 --warmup 2 --iterations 5 --output .\\benchmark.json
```

The JSON report records model configuration, device, dtype, PyTorch/CUDA
versions, workload dimensions, prefill tokens/second, cached and uncached
decode tokens/second, relative decode speedup, and peak allocated CUDA memory
when run on an NVIDIA GPU. Results are hardware- and workload-dependent; use
the same checkpoint, prompt length, batch size, warmup, and iteration count
when comparing runs. Hosted CI validates report structure on CPU; it does not
produce representative RTX 5070 performance numbers.

## Deterministic capability evaluation

Use a versioned JSONL task set to measure mechanically checkable behavior across
coding, reasoning, writing, instruction following, or structured-output tasks.
Each record requires a unique `id`, a `category`, a `prompt`, and at least one
scoring criterion: `expected_contains` (all listed phrases must appear),
`expected_exact` (the trimmed response must match exactly), or `expected_json`
(the entire response must parse as JSON and equal the expected JSON value).
`expected_json` supports nested objects and arrays, making it useful for testing
structured-output and tool-call formatting. It does not grant tool permissions,
validate a live tool schema, or execute a tool. Optional `messages` supplies a
multi-message chat context; optional `ignore_case` defaults to true.

Example task:

```json
{"id":"tool-001","category":"tool_format","prompt":"Return a JSON tool call for looking up the weather in Tokyo.","expected_json":{"name":"weather_lookup","arguments":{"location":"Tokyo"}}}
```

Run the evaluator against a saved checkpoint:

```powershell
stratagem-evaluate --checkpoint .\\checkpoints\\stratagem-sft --dataset .\\evaluations\\v1.jsonl --device auto --max-tokens 128 --output .\\evaluation-report.json
```

The report includes separate SHA-256 fingerprints for model weights, model
configuration, tokenizer, and dataset, plus deterministic
greedy-decoding settings, per-task outputs, aggregate and per-category pass
rates, token counts, and runtime environment. Compare reports only when the
dataset hash and decoding settings match. Use held-out, reviewed task sets and
the contamination checker before treating results as evaluation evidence.

This is a transparent baseline harness, not a semantic judge: phrase matching
can be gamed and does not establish correctness for open-ended answers. Build
task-specific exact checks or independently reviewed reference answers for
stronger coding and reasoning evaluation. Never treat a pass rate from a tiny
smoke set as proof of general assistant capability.

## Report card after every training session

`model/stratagem_model/eval/report_card.jsonl` is a fixed, held-out set of test questions
(facts, maths, code, tool picks, instructions, file reading, Guts & Bolts).
Each training session on the PC scores the model it trained on them and adds
the result to the session's page in the Actions tab, with the change since
last time. Questions found in training text are left out of the score. See
[docs/REPORT_CARD.md](../docs/REPORT_CARD.md).

```powershell
stratagem-report-card --checkpoint .\checkpoints\stratagem-chat --scan .\corpus.txt
```
