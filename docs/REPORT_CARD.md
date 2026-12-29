# Stratagem's report card

A fixed set of test questions Stratagem is scored on after every training
session, so we can see whether it is really getting smarter and not only
lowering its training error score.

## What is on it

`model/stratagem_model/eval/report_card.jsonl`, one question per line, in seven subjects:

| Subject | What it checks |
|---|---|
| Facts | General knowledge (planets, capitals, science) |
| Maths | Sums and word problems it must work out itself (no calculator offered) |
| Code (Luau and Python) | Short code questions and tiny functions |
| Picking the right tool | With tools offered, it calls the right one with the right argument (or none, when no tool is needed) |
| Following instructions | Short chat instructions (translate, rhyme, sort, answer yes or no) |
| Reading files | Answers from a text or code file attached to the question, sent the way the desktop app sends files |
| Guts & Bolts | A small set about Guts & Bolts, for Fyxa |

Pictures have their own card (`picture_card.py`, see `docs/MULTIMODAL.md`):
32 photos the picture reader never trained on, saved in the same history file.

Each question has a mechanical check (a word, a number standing on its own,
words in order, the right tool and argument) and a reference answer.

## The two scores

- **Right answers**: how many answers pass their check.
- **Error score on the right answers**: how surprised the model is by the
  reference answers, in nats per byte of answer (lower is better). It moves
  long before answers come out right, and it means the same thing whatever
  tokenizer a checkpoint uses, so it still compares across a tokenizer change.

Answers use greedy decoding, so a checkpoint always gets the same card.

## When it runs and where to see it

At the end of each training session on the PC (`session_report.py` calls
`report_card.session_card`):

- text sessions score the book-and-code model they just trained;
- chat sessions score the chat model the app uses (`checkpoints\stratagem-chat`);
- picture sessions take the picture card instead.

The card shows on the run's page in the Actions tab (**Actions > Stratagem
local training sessions > a run**), under the session's own report: the score
per subject, last time's score for the same model, a trend of the last ten
cards and a few of its answers. Each card is also saved:

- on the PC: `StratagemTraining\logs\report-card.jsonl` (one line per card)
  and `logs\report-card-latest.json` (every answer);
- with the run: `report-card.json` in the run's artifacts.

Set the repository variable `STRATAGEM_REPORT_CARD` to `false` to skip it.
Scoring takes well under a minute on the GPU.

Score a checkpoint by hand:

```
python -m stratagem_model.report_card --checkpoint PATH\TO\checkpoint [--scan corpus.txt]
```

## Keeping the questions out of training

A question the model trained on would score well for the wrong reason, so:

1. **The chat data builder drops them.** `chat_data.prepare_chat_data` calls
   `report_card.drop_leaks`, which removes any conversation sharing 8 words
   in a row with a question and its answer. New data builders (maths, Guts &
   Bolts) should call it too, or check with
   `LeakFinder(load_card()[0]).find(text)`.
2. **A test checks the generated tool practice** (`tests/test_report_card.py`).
3. **The PC checks the real training files.** Before scoring, a scan reads
   the corpus, the chat data and any other training text in the training
   folder (not `logs`, `checkpoints` or validation files; add more with
   `STRATAGEM_REPORT_CARD_SCAN`, paths separated by `;`). It reads up to 90
   seconds a session and carries on where it stopped next time, so a big
   corpus is covered over a few sessions; the card says how much is checked.
   A question found in training text is left out of the score and named on
   the card.

## Changing the questions

Edit `model/stratagem_model/eval/report_card.jsonl` (`python -m pytest tests/test_report_card.py`
checks it). Scores are only compared between cards from the same question
file, so changing it starts a new trend.
