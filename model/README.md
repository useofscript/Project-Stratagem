# Stratagem Foundation Model

This directory is the first independently implemented neural language-model
training path for Stratagem. It is **not** a wrapper around Ollama and does not
load another vendor's model weights. `StratagemLM` is initialized from
random weights and trained directly with next-token prediction.

## Milestone 0.1

- A deterministic, reversible UTF-8 byte tokenizer (259 IDs: three special
  tokens plus 256 byte values).
- A small decoder-only Transformer with causal self-attention, learned position
  embeddings, pre-layer normalization, GELU feed-forward blocks, and tied
  input/output embeddings.
- A local plain-text corpus trainer with gradient clipping and checkpoint export.
- A checkpoint text-generation command and basic model/tokenizer tests.

The byte tokenizer is a deliberately simple first milestone. It is not yet a
competitive BPE tokenizer: byte-level sequences are longer, and the vocabulary
will need a separately trained BPE implementation before serious pretraining.

## Requirements

Python 3.10+ and PyTorch 2.2+. Install a PyTorch build appropriate for the
machine's CPU or CUDA environment, then:

```powershell
cd model
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
```

## Prepare a corpus

Provide a UTF-8 text file that you have the rights to use. Do not train on
private conversations, credentials, personal data, or copyrighted corpora
without appropriate permission. Deduplicate and quality-filter data before
large runs. A small text file is suitable only for smoke tests, not useful
general language pretraining.

## Train a tiny experiment

```powershell
stratagem-train --data .\\corpus.txt --steps 100 --context 128 --width 128 --heads 4 --layers 2 --batch-size 8 --out .\\checkpoints\\stratagem-tiny
stratagem-generate --checkpoint .\\checkpoints\\stratagem-tiny --prompt "Stratagem" --tokens 80
```

The default trainer settings are intentionally modest but may still exceed
available VRAM depending on batch size and context length. Reduce those values
for a smoke test. The trainer automatically selects CUDA when PyTorch reports
it available, otherwise CPU.

## Current limitations

This is an engineering baseline, not a useful assistant model yet. A small
randomly initialized model trained on a small corpus will produce poor text.
There is no claim of frontier-level capability, no tokenizer pretraining, no
distributed training, no evaluation suite, no instruction tuning, no safety
alignment, and no inference KV cache yet. Those are subsequent milestones.

## Planned milestones

1. Establish reproducible training, checkpoint, and evaluation infrastructure.
2. Train a Stratagem BPE tokenizer and add data-quality/deduplication tooling.
3. Add validation splits, learning-rate scheduling, mixed precision, and
   benchmark reporting.
4. Build curated pretraining data pipelines and scalable distributed training.
5. Add supervised instruction tuning, preference optimization, and safety tests.
6. Integrate native Stratagem checkpoints with the existing desktop/bridge
   without making external model runtimes mandatory.
