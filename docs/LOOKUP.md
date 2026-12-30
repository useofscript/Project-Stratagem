# Looking things up before answering

Stratagem is small, so it can't remember much. Instead of guessing, the app
looks things up for it before every answer and puts the best few pieces at
the end of the system message, each with where it came from:

```
Found in your files and chats:
- your file Game/plan.txt (Dec 28): Level 3 needs a lava floor and two checkpoints.
- your note in "Game ideas" (Dec 25): My game is called Ball Bearing Bash
```

Under the answer the chat shows "looked in ..." so you can see where it looked.

## What it searches

Only what you allow, all on this PC:

- **Folders you add** in **Settings > Model & chat > Look things up before
  answering > Add folder...** Text files in them and their subfolders are read
  (notes, Markdown, code, JSON, CSV and the like, up to 1 MB each and 3,000
  files). Hidden folders and build folders (`node_modules`, `target`, ...) are
  skipped. A folder that isn't in the list is never read. The app reads them
  again every 10 minutes, or when you press **Read them again**.
- **Notes in your other chats** (what Stratagem saved with `remember`, or you
  typed in Notes).
- **What you wrote in your old chats and the files attached to them**, when
  **Let Stratagem search old chats and their files** is ticked. Stratagem's
  own old answers are left out: a small model can be wrong, and reading its
  mistakes back would teach it to repeat them. So are questions you asked
  before, because a question doesn't hold its answer.

Untick **Look things up before answering** to stop it.

## How

The same plain word search as `search_memory` (BM25, `src/recall.rs`), with
no other AI model and nothing sent anywhere (`src/lookup.rs`). Common words
like "what" and "my" are ignored, and a piece has to share at least two of
your question's words (or its only one), so a question about something else
finds nothing. A model with a short window gets one short piece; the
word-piece model with its 2,048-token window gets up to three.

## Training

The chat data has generated practice chats in exactly this shape
(`model/stratagem_model/lookup_practice.py`, about 5% as many as the
human-written chats). They teach it to:

1. answer from the piece that answers the question, and say where it came from;
2. say it didn't find anything when the question is about your own things
   and nothing found answers it, instead of making something up;
3. answer as usual when the question isn't about your things at all.

The projects, names and facts in them are made up. Adding them changed the
chat data format to 8, so the training PC rebuilds its chat data once.
