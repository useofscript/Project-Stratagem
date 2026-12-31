# Text model sizes

The text model's size is chosen in one file, `model/text_model.json`.
Training sessions on the PC read it, so a pull request that changes it is how
the PC moves to another size. The sizes and their settings live in
`model/stratagem_model/model_sizes.py`. To see them:

```
cd model && python -m stratagem_model.model_sizes
```

| Size | Parameters | Training memory (estimate) | Wants about | Recipe |
|---|---|---|---|---|
| `71m` | 70.9M | 8.6 GB | 1.4B word pieces | the word-piece model trained since 28 Dec 2026 |
| `155m` | 155.9M | fits at micro-batch 2 x 8 (4 ran out of memory on the 5070) | 3.1B word pieces | 20 layers, steadier recipe (below) |

"Wants about" is the usual guide of 20 word pieces of text per parameter
(Chinchilla). Reading the same text more than about 4 times stops helping, so
a size needs at least a quarter of that as different text.

## The steadier recipe

From step 62,000 the 71m run's gradient sizes grew from hundreds to millions
and its error score stopped falling (around 4.2 to 5.0). The 155m size uses
the usual fixes for that, all off for the 71m model so its run resumes as it
was:

- **AdamW beta2 0.95** (was 0.999): reacts faster to a sudden big gradient.
- **z-loss 1e-4**: a small penalty that stops output scores drifting upward.
- **Normalized queries and keys** (`qk_norm`): attention scores can't blow up.
- **Smaller residual starts** (`scaled_init`): GPT-2's start for deep models.

## `model/text_model.json`

```json
{"size": "71m"}
```

- `size`: the model that trains in `checkpoints\stratagem-bpe`, which the chat
  and the app read.
- `trial` (optional): another size to try. Text sessions train it in
  `checkpoints\stratagem-bpe-trial` until it has done `trial_steps` steps
  (default 3,000), then go back to `size`. The chat and the app never use it.

When `size` changes, the model in `stratagem-bpe` is moved to
`stratagem-bpe-<size>` (with its `-good` copy). Nothing is deleted. A
finished trial of the new size carries on where it stopped; otherwise the new
size starts at step 0, because one size's weights can't be loaded into
another. Changing back picks the kept model up again where it stopped.

Until the new model has trained 20,000 steps, chat training keeps
fine-tuning the kept model, so the chat doesn't get worse during the switch.
Each size has its own name in the session history (`stratagem-bpe` for 71m,
`stratagem-bpe-155m` for 155m, with `-trial` added for a trial), so error
scores of different sizes are never compared.

## Now

31 Dec 2026: `155m` is the main text model. Its 3,000-step trial on the
training PC (30 Dec) learned steadily on the new text (books, code and
FineWeb-Edu web pages, 2.2 billion word pieces):

| Trial step | Error score | Gradient size |
|---|---|---|
| 1 | 9.82 | 23 |
| 566 | 5.94 | 2.0 |
| 1,170 | 5.25 | 0.85 |
| 1,652 | 4.95 | 0.86 |
| 2,487 | 4.00 | 0.73 |

At the same time the 71m model scored about 5.3 on the same text, with
gradient sizes in the hundreds to thousands and about 55 skipped updates per
session. The 155m trial skipped 1 update in all. It trains about 500 to 830
steps (16 to 27 million word pieces) per 20-minute session.

The switch carries the trial on (no restart from step 0). The 71m model is
kept as `checkpoints\stratagem-bpe-71m`, and chat keeps fine-tuning it until
the 155m model has 20,000 steps. Its report cards are named `book-155m`.
