# Maths and step by step data

Stratagem learns maths the same way it learns everything else: from examples.
This page lists the maths examples it trains on, where they come from and how
they are kept apart from the questions it is tested on.

## What the examples teach

- **Show the steps.** Every answer is written out step by step: columns and
  carrying for adding, borrowing for taking away, splitting by place value for
  multiplying (23 × 14 = 23 × 10 + 23 × 4), "how many 7s make 84" for dividing,
  brackets and multiplying before adding, then a last line with the answer.
- **Turn words into the right sum.** When the calculator tool is offered, the
  assistant calls it with the exact sum: "12 times 7" becomes `12*7`, "take 8
  away from 30" becomes `30-8`, "the product of 6 and 9" becomes `6*9`. Then it
  answers from the result ("12 × 7 = 84."). Before this data, the chat model
  reached for the calculator for "What is 12 times 7?" but typed `12-7`.
- **Word problems and simple reasoning.** Shopping and change, sharing equally,
  speed and distance, ages, pay, weekdays, counting legs, "who is tallest",
  and "all / some" questions where the right answer can be "we can't tell".
- **Algebra, percentages, fractions.** Solving `3x + 5 = 20` with a check,
  "20% of 150", discounts, "3/4 of 20", simplifying and adding fractions,
  rounding and squares.

## Sources

| Source | Licence | Written by | Size |
| --- | --- | --- | --- |
| Generated examples (`model/stratagem_model/math_data.py`) | Project-Stratagem's own | Templates, word lists and random numbers; Python works out every answer, so every step is right | Chat: 15% as many as the human-written chats. Book corpus: about 20 MB (about 1% of the corpus) |
| [GSM8K](https://github.com/openai/grade-school-math) **training split only** | MIT | People: 7,473 grade-school word problems with worked answers | All problems that fit, in the book corpus; up to 10% as many as the human-written chats in chat training |

GSM8K's licence is checked on every download, and the training file must match
the copy checked on 25 Dec 2026 (sha256 `17f347dc…3465`). If it doesn't, it is
left out and only the generated examples are used. Its `<<48/2=24>>`
calculator notes are removed and its `#### 72` ending becomes "The answer is 72.".
GSM8K's test split is never used for training.

## Kept out of training

The report card's maths questions (`model/stratagem_model/eval/report_card.jsonl`) and the
maths samples that each chat session prints are never trained on, and neither
is the same sum in other words. `math_data.HELD_OUT` lists those questions and
`HELD_OUT_SUMS` lists their sums (for example 12 × 7, 38 + 47, 100 − 37, half
of 90): any generated example or GSM8K problem that works out one of them, in
signs or in words, is skipped. Questions from the report card file are also
skipped whenever that file is there. So a right answer on the report card
means Stratagem learned to do the sum, not that it remembered the question.

## How it gets into training

- **Chat sessions** rebuild their data by themselves (chat data format 3) and
  download GSM8K's training file on the PC.
- **Book and code sessions** use `maths.txt` in the training folder. Run the
  manual workflow **Stratagem add maths data** once: it writes `maths.txt`
  (`python model/stratagem_model/math_data.py book --output maths.txt --mb 20
  --gsm8k-cache maths-cache`), rebuilds `corpus.txt` from the books, the code
  (four times, as before) and the maths, and starts the next training session.
  `scripts/add-more-books.ps1` keeps the maths in whenever it rebuilds the corpus.

To see a few examples: `python model/stratagem_model/math_data.py sample --count 5`.
