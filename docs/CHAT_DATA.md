# Chat training data

Book and code training teaches Stratagem to continue text. Chat training
(supervised fine-tuning, "SFT") teaches it to answer a question and then stop.
This page lists the conversations it learns from and the rules for choosing
them.

The data is built on the training PC by `stratagem-chat-data`
(`model/stratagem_model/chat_data.py`) the first time a chat session runs. It
lives in `%USERPROFILE%\StratagemTraining\chat\`:

- `train.jsonl`: the conversations it trains on;
- `validation.jsonl`: 5% of the conversations, never trained on, used to
  check how well it answers questions it has not seen;
- `SOURCES.json`: where the data came from, its licence, the exact file and
  its SHA-256, and how many conversations were kept or left out;
- `manifest.json` and `COMPLETE.json`: counts and file hashes.

## Rules

- Only data whose licence allows training and reuse, checked at download
  time. Share-alike (SA), non-commercial (NC) and no-derivatives (ND)
  licences are left out, and so is anything with an unclear licence.
- No text written by another company's AI model whose terms forbid training
  other models. This rules out Alpaca, ShareGPT, most "instruction" sets made
  with GPT-style models, and model-written function-calling sets.
- Every conversation keeps its source and licence in its `metadata`.

## Sources

| Source | Licence | Written by | Used |
| --- | --- | --- | --- |
| [OpenAssistant OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Apache-2.0 | Human volunteers, reviewed and ranked by other volunteers | English "ready" trees; best-ranked path in each tree, plus the second-best first answer |

Left out on purpose:

| Source | Why |
| --- | --- |
| databricks-dolly-15k | CC BY-SA 3.0 (share-alike) |
| HuggingFaceH4 no_robots | CC BY-NC 4.0 (non-commercial) |
| Alpaca, ShareGPT, UltraChat, SlimOrca and similar | Written by other companies' AI models |
| Anthropic hh-rlhf | Answers written by another company's model |
| glaive, xLAM, Hermes function-calling sets | Written by AI models; terms unclear |

## How conversations are chosen

- English only, not deleted, passed review, and not marked synthetic
  (written by a model).
- Answers that name another assistant ("Open Assistant", "ChatGPT", "as an
  AI language model", LAION, OpenAI) are left out, so Stratagem doesn't learn
  the wrong name.
- About 1 in 4 conversations starts with a short setup line, such as
  "You are Stratagem, a helpful assistant.", so the model also answers well
  when the desktop app sends a system prompt.

## Fitting the model's context

The current model reads 512 bytes at a time (a byte is about one letter of
English). Each conversation keeps as many whole question-and-answer turns as
fit. If the last answer is too long, it is cut at the end of a sentence,
never inside a code block, and kept only if at least 120 bytes remain.
Conversations whose first answer can't be cut cleanly are left out.
`SOURCES.json` records how many were kept whole, kept cut, or left out.

## Chat format

Training and the chat server (`stratagem-serve`) use the same format. Each
message is a role tag on its own line, the text, then an end token:

```
<start>
<system>
You are Stratagem, a helpful assistant.<end>
<user>
At what temperature does water boil?<end>
<assistant>
At sea level, 100 degrees Celsius.<end>
```

Only the assistant's text (and its end token) is trained on. When the model
writes the end token, the server stops, so answers end on their own.

## Chat training sessions

Chat sessions run on the training PC in the same chain as book-and-code
sessions (**Actions > Stratagem local training sessions**):

- Every 4th session (by run number) is a chat session; the other three
  continue book-and-code training. Picture sessions still run after every
  3 sessions of that workflow, chat ones included. Over a full cycle that is
  roughly 56% book-and-code, 19% chat and 25% pictures.
- A chat session takes a fresh copy of the newest book-and-code model
  (`checkpoints\stratagem-60m`, which it never changes) and fine-tunes it on
  `train.jsonl` for up to about 15 minutes: 2,000 steps of 32 conversations,
  learning rate 1e-4 with warm-up and cosine decay. It checks the held-out
  questions every 250 steps and stops early if they stop improving.
- The result goes to `checkpoints\stratagem-chat` only if it answers the
  held-out questions better than the chat model already there. The one
  before it is kept in `checkpoints\stratagem-chat-previous`.
- The session report on the run's page shows the held-out score and sample
  answers: four fixed questions and two held-out ones next to the answer a
  person wrote.
- To run one now: **Run workflow** with kind `chat`. To skip chat sessions,
  set the repository variable `STRATAGEM_CHAT_TRAINING` to `false`.

Because each chat session starts from the newest book-and-code model, the
chat model also picks up what the book sessions taught since the last one.
The desktop app should point at `checkpoints\stratagem-chat` to chat.
