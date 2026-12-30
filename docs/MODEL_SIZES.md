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
| `155m` | 155.9M | 8.4 GB (micro-batch 4 x 4) | 3.1B word pieces | 20 layers, steadier recipe (below) |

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

30 Dec 2026: `155m` is on trial for 3,000 steps beside the 71m model (about
98 million word pieces). The switch comes in a later pull request, once the
trial's error score falls steadily with normal gradient sizes. Report card
scores of the trial are kept as `book-155m-trial`, apart from the 71m's
`book`.
