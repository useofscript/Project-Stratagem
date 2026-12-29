# Stratagem's word splitter and longer reading window

Since December 2026 the text model reads **word pieces** instead of single
letters, and holds **2048 pieces** at once (about 8,000 letters, 16 times the
old 512 letters).

## The word splitter

`model/stratagem_model/stratagem_bpe.py` is Stratagem's own byte-level BPE
vocabulary, learned from Stratagem's own training text. No vocabulary from
another model is used.

- Ids 0-2 are pad, start and end. Ids 3-258 are the 256 byte values, so any
  text still encodes. Learned pieces follow (16,384 ids in all).
- Text is first cut into word-like pieces (a word with its leading space, one
  digit, a run of punctuation, whitespace). Merges never cross those cuts.
  Digits stay one per token so numbers are spelled out digit by digit.
- The chat markers (`\n<assistant`, `>\n`, `_tool_call>\n`) encode the same
  whether they are joined or split, so chat training and the server agree.

Learn one by hand:

```
stratagem-tokenizer-train --input corpus.txt --out tokenizer.json --vocab-size 16384 --sample-mb 400
```

`--sample-mb` spreads 1 MB windows evenly across the corpus, so books and code
are both covered without reading gigabytes into memory.

## On the training PC

`scripts/train-session.ps1`:

1. If `StratagemTraining\tokenizer\stratagem-words-16k.json` is missing, it
   learns the word splitter from 400 MB of `corpus.txt` (a few minutes, once).
   It is then kept: a new splitter would mean training from step 0 again.
2. `train.py` encodes the corpus once into `StratagemTraining\token-cache\`
   (16-bit ids, on every CPU core) and reuses that file until the corpus or
   the splitter changes. The newest 3 token files are kept.
3. The model trains in `checkpoints\stratagem-bpe`: 12 layers, width 640,
   10 heads, about 71M parameters, a 2048-piece window. The learning rate
   warms up over 1,000 steps, then falls to a tenth over 100,000 steps and
   stays there, with weight decay 0.1 on the weight matrices. `--fit-memory`
   halves the micro-batch (and doubles accumulation) if the graphics card runs
   short, so the effective batch stays 16 windows (32,768 pieces).

The older letter-by-letter run in `checkpoints\stratagem-60m` is left as it
was. The training guard judges each run only against its own sessions,
because an error score per word piece (about 3) can't be compared with one per
letter (about 0.85).

Chat sessions fine-tune `stratagem-bpe` once it exists (before that,
`stratagem-60m`), with a window of up to 2048 pieces and chats up to twice
that many letters. The first chat model made with the new splitter replaces
the old one, since their scores can't be compared. Picture sessions move to a
frozen copy of the word-piece model after the same 20,000 steps (see
`docs/MULTIMODAL.md`, "Moving to the word-piece text model").
