# Real numbers from the training PC

The speed test in CI (`model.yml`) uses a tiny practice model with random
weights on a cloud CPU, so its numbers say whether the code got faster, not
how fast Stratagem really is. This page is about the real numbers.

**Actions > Stratagem speed and scores on the PC > Run workflow** runs
`model/stratagem_model/pc_measure.py` on the training PC. It waits for the
current training session to end, takes the next free turn (a few minutes),
and doesn't train, install or change anything.

It writes one page to the run's Summary (and `pc-numbers.json` in the run's
artifacts):

- **Speed** of each saved text model (`stratagem-chat`, `stratagem-bpe`, and
  the 155M trial `stratagem-bpe-trial` if it exists): time to the first word
  and words per second for a short chat, a long chat and a full window, plus
  the first word through the chat server, the way the app gets it.
- **Speed while training runs**, for the model the app uses. A real session
  can't run beside this job (the runner runs one job at a time), so a
  stand-in keeps the card busy: a copy of the model doing forward and
  backward passes on random words, with nothing saved. It is timed once where
  it never steps aside (how it was before "chat goes first", #148) and once
  where it steps aside the way real training does.
- **Report card history**: every card in `logs\report-card.jsonl`, per model
  and per subject, including picture cards.

Run it by hand on the PC:

```
cd model
python -m stratagem_model.pc_measure [--no-training-load] [--no-speed]
```
