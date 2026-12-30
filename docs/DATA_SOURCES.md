# Where Stratagem's training data comes from

Stratagem is trained only on data whose licence allows it. This page lists
every source and how its licence is checked. The same list is in code, in
`model/stratagem_model/data_sources.py`, and a test
(`model/tests/test_data_sources.py`) fails if a module downloads from a site,
or declares a licence, that is not on the list.

No training text, code or pictures are stored in this repository. They are
downloaded or made on the training PC.

| Source | Used for | Licence | How the licence is checked |
| --- | --- | --- | --- |
| Project Gutenberg books | Book-and-code training: public-domain books, fiction and non-fiction | Public domain in the USA | Each book's title and language are checked; Project Gutenberg's header, footer and licence text are removed; each book's address, size and SHA-256 go into `corpus.txt.sources.json` |
| Openly licensed code on GitHub (Luau, Roblox, 3D modelling and animation, small games) | Book-and-code training | MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, Unlicense, 0BSD or CC0-1.0 | Each repository's licence is read from GitHub before download, and any other licence is skipped. Vendored folders and files that look like secrets are left out |
| Guts & Bolts code and docs | Book-and-code training and Guts & Bolts practice chats | The owner's own project, used with the owner's permission | Only the owner's own repository; files that look like secrets are left out |
| OpenAssistant oasst2 conversations | Chat training | Apache-2.0 | The dataset card's licence is read before download and must be Apache-2.0 |
| GSM8K grade-school maths problems (training split) | Chat training: worked maths answers | MIT | The file's SHA-256 must match the copy checked on 25 Dec 2026 |
| Stratagem's own generated practice (maths, tool use, tool skills, server tools, game planning, lookup, Guts & Bolts Studio tools) | Book-and-code and chat training | Stratagem's own generated data | Made by code in this repository; nothing is downloaded |
| FineWeb-Edu web pages (10-billion-token sample) | Book-and-code training: educational web pages in modern English | ODC-By 1.0 (Open Data Commons Attribution License), also subject to Common Crawl's terms of use | The dataset card's licence is read before every download and must be `odc-by`; each file's SHA-256 must match the one the site lists; pages holding a report card question are left out. Attribution: FineWeb-Edu by Hugging Face, built from Common Crawl |
| COCO 2017 photos and captions | Picture training | Captions CC BY 4.0 (COCO Consortium); photos only under CC BY 2.0, Flickr Commons or United States Government Work | Each photo's licence is read from COCO's list; photos under any other licence are skipped |

More detail on each: `docs/STARTER_CORPUS.md` (books), `docs/CODE_CORPUS.md`
(code), `docs/GNB_KNOWLEDGE.md` (Guts & Bolts), `docs/CHAT_DATA.md` (chat),
`docs/MATHS_DATA.md` (maths), `docs/WEB_TEXT.md` (web pages) and `docs/MULTIMODAL.md` (pictures).

## Not training data

The report card questions (`model/stratagem_model/eval/report_card.jsonl`) are
written for this project and are kept out of training on purpose, so scores
stay honest. See `docs/REPORT_CARD.md`.

## Adding a new source

1. Check its licence allows training a model. If unsure, ask first.
2. Make the downloader check the licence each time it fetches, and skip
   anything that doesn't pass.
3. Add an entry to `SOURCES` in `model/stratagem_model/data_sources.py` and a
   row to the table above, with the same name.
4. Run `python -m pytest model/tests/test_data_sources.py`.
