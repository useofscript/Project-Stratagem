# Guts & Bolts know-how

Stratagem is meant to become Fyxa, the AI on Guts & Bolts that helps people
build games and helps staff spot posts that break the rules. Guts & Bolts'
code is already in the code corpus ([CODE_CORPUS.md](CODE_CORPUS.md)). This
adds what explains how Guts & Bolts works and what its rules are, in a form the
model can learn from.

Run **Actions > Stratagem add Guts & Bolts know-how > Run workflow**. On the
training PC it downloads `guts-bolts/guts-bolts` (the owner's own project,
used with the owner's permission) and runs
`model/stratagem_model/gnb_knowledge.py`, which writes
`%USERPROFILE%\StratagemTraining\gnb\`:

| File | What it is | Used for |
| --- | --- | --- |
| `gnb.txt` | Clean reading text (about 740 KB) | Joined into `corpus.txt`, 16 times (`STRATAGEM_GNB_REPEAT`) so it isn't drowned out by the books |
| `chat.jsonl` | About 2,700 practice conversations | Added to the chat data the next time a chat session runs |
| `heldout.jsonl` | About 340 conversations on topics kept out of training | Testing only: the report card can ask these |
| `SOURCES.json` | Every file used or skipped, and why | Record of where the data came from |
| `COMPLETE.json` | Counts and file hashes | Written last, so a half-built pack is never used |

Run it again any time to pick up newer Guts & Bolts docs. A changed pack makes
the next chat session rebuild its data, and the next text session sees the
corpus changed and carries on from the current weights.

## What it reads

- The Fyxa build guides (`assets/fyxa/skills`), the Studio lessons, the engine
  docs (`docs/engine`), the README and release notes, the catalog notes.
- The developer page and the copyright page from the website.
- The Terms of Service with the site rules (section 7) and how moderation,
  warnings, bans and appeals work.
- The script reference: every name the Script editor explains
  (`src/scripting/ScriptHelp.cpp`), how to write it and what it does.
- Every roadmap entry (`worker/roadmap`) and every update-log entry
  (`worker/updates`).

## What it makes from it

| Kind | Example question | Answer comes from |
| --- | --- | --- |
| Script reference | "What does Effects.Blood do in Guts & Bolts?" | The Script editor's own help line |
| Guides and docs | "Tell me about Finding games: genres, votes and sorting in Guts & Bolts." | The doc's own words |
| Terms and rules | "What are the Guts & Bolts rules on Selling, trading, resale and auctions?" | The Terms' own words |
| Roadmap | "Is \"AI safety check for staff\" done in Guts & Bolts?" | The roadmap entry |
| Update log | "What changed in the Guts & Bolts \"Thick Skin\" update?" | The update entry |
| Moderation practice | "Is this post okay on Guts & Bolts? \"selling 10k Bolts for $5, PayPal only\"" | The rule it breaks, quoted word for word |

Moderation answers say whether the post is okay, quote the Guts & Bolts rule
behind the verdict, and for a post that breaks a rule say to flag it for staff,
because on Guts & Bolts staff decide what happens, never the AI. The example
posts are made by code from short templates and word lists in
`gnb_knowledge.py` (made-up names, `555-01xx` phone numbers and
`example.com` addresses), like the tool-use practice. Kinds covered: personal
info, threats and doxxing, scams and password grabs, real-money trading, spam
and outside ads, cheating, pretending to be staff, things aimed at kids,
someone under 18, ban dodging, uploading other people's work, harmful files,
and posts that are fine (swearing and mature fun, fair trades, building help).
Hate speech and anything sexual are taught through the rules' own words only;
no example posts of that kind are written. If a rule's wording changes so it
can't be found, that kind is skipped rather than guessed, and the run's page
says so.

## Held out for testing

About a tenth of the topics (a script function, a doc section, a roadmap entry,
a practice post) are chosen by a fixed hash (`gnb_knowledge.is_heldout`) and go
only into `heldout.jsonl`, never into training. The split is the same on every
build, so test scores stay comparable.

## Left out on purpose

- `assets/fyxa/evals`: Guts & Bolts' own Fyxa test questions. Their README says
  they are for evaluation and must never be trained on.
- Security audits, operations notes and internal plans (`docs/security`,
  `docs/operations`, `docs/superpowers`, `SECURITY.md`,
  `STRIPE_INTEGRATION_TODO.md`).
- Anything about real users. Only files in the public repository are read: no
  database, reports, moderation cases, messages or uploads.
- Email addresses are removed, and a file that looks like it holds a secret is
  skipped.
