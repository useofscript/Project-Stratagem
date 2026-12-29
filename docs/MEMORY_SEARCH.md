# Looking back at old chats (`search_memory`)

Stratagem's context is short, so it forgets older chats and the start of a
long one. `search_memory` lets it look back. It finds the tool with
`find_tools` ("remember earlier chat"), calls it with a few words, and gets
back up to 3 short pieces (220 characters each), each with where it came
from:

```
- you in "Game ideas" (Dec 25): My new game is called Ball Bearing Bash. It's a marble racing game.
```

## What it searches

- every saved chat other than the one you're in;
- the part of the chat you're in that auto compact has already cut from what
  Stratagem sees;
- text files attached to those chats (code, notes, Markdown and the like);
- PDFs attached to those chats. The app reads each PDF's text once, in the
  background, with Stratagem's own PDF reader (`stratagem_model/file_input.py`,
  the one the chat server uses), and keeps it in
  `%LOCALAPPDATA%\ProjectStratagem\file-text`. A PDF just added is
  searchable a few seconds later. Pictures are left out.

## How

All on this PC, with no other AI model and no online service. The chats are
split into passages of about 600 characters and scored with BM25, a standard
word-matching formula (a passage scores higher when it has more of the
words you asked about, and rarer words count more). Ties go to the newer
chat. The code is in `src/recall.rs`.

Turn it off in **Settings > Model & chat > Let Stratagem search old chats
and their files**. It doesn't ask before each search, because it only reads
your own chats on this PC and the result stays in the chat.

A word search finds the words you used, not their meaning. A search that
understands meaning would need Stratagem's own embedding model, trained
here, which is a later step.
