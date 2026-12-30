# Web text (FineWeb-Edu)

Stratagem's books and code come to about 400 million word pieces, and the
71M model has read them about six times over. A model wants about 20 word
pieces per parameter (1.4 billion for 71M, 3.1 billion for the 155M size in
`docs/MODEL_SIZES.md`), and reading the same text more than about four times
stops helping. So the corpus gets a large amount of modern, openly licensed
text: FineWeb-Edu.

## What it is

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) is
educational web pages that Hugging Face picked out of Common Crawl with a
quality classifier. Licence: **ODC-By 1.0** (Open Data Commons Attribution
License); use is also subject to Common Crawl's terms of use. Attribution:
FineWeb-Edu by Hugging Face, built from Common Crawl.

Stratagem uses its random 10-billion-token sample (`sample/10BT`): 14 Parquet
files of about 2.15 GB each. Each file holds roughly 3 GB of text.

## How it is added

Run the **Stratagem add web text** workflow (manual only; it runs on the
training PC). `scripts/add-web-text.ps1` calls
`python -m stratagem_model.web_text`, which:

1. Reads the dataset card's licence and stops unless it is `odc-by`.
2. Downloads the next file (carrying on a broken download), checks its
   SHA-256 against the site's, and reads its pages with `pyarrow`.
3. Keeps a page only if its educational score is at least 3 of 5, it has at
   least 50 words, it is not an exact copy of a page already kept (same words
   in the same order, ignoring case and punctuation), and it holds no report
   card question (the same 8-word rule as `report_card.LeakFinder`).
4. Adds kept pages to `StratagemTraining\web.txt` (one blank line apart),
   their fingerprints to `web.txt.keys`, and a record of each file
   to `web.txt.sources.json`. Then it deletes the downloaded file.

It stops at `target_mb` (default 5,000 MB), after 240 minutes, or when free
disk space would fall under 30 GB. Running it again carries on with the next
file. Then `scripts/combine-corpus.ps1` rebuilds `corpus.txt`, with
`web.txt` included once.

`pyarrow` is the one extra package; the script installs it the first time
(Script said yes to that on 30 Dec 2026).

## Disk space

For the default 5,000 MB: one 2.15 GB download at a time, `web.txt` about
5 GB, `corpus.txt` (a combined copy) about 6.7 GB, and the word-piece cache
about 3.2 GB (training keeps up to 3 caches, so up to about 10 GB). Plan for
about 25 GB in all.
