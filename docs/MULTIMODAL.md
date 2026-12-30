# Stratagem multimodal input: files and images

Goal: Script can send Stratagem files and pictures and it understands what
it is looking at. Everything stays Stratagem's own: no pretrained vision
model, no outside API, no telemetry. Libraries are used only to *decode*
file formats (the same way zlib decodes a compressed PDF), never to
understand them.

This document is the plan and the honest limits. It is split into two parts
because they are very different amounts of work.

## Part 1: files (text, code, PDF)

Files do not need new model weights. A file is turned into text and placed
in the conversation inside a tagged block:

```text
<file name="sword.luau" type="code:luau">
local Damage = 10
...
</file>
What does this script do?
```

What is built (`model/stratagem_model/file_input.py`):

| File | How it is read |
| --- | --- |
| Text, Markdown, CSV, logs | UTF-8, UTF-8 with BOM, UTF-16 with BOM, or Windows-1252 if it is clearly text |
| Code (`.py`, `.lua`, `.luau`, `.rs`, `.js`, `.cs`, `.cpp`, ...) | Same as text, tagged with the language |
| PDF | Built-in reader: page tree, Flate/ASCII85/ASCIIHex streams, object streams, and ToUnicode maps for embedded fonts. Pages come out in order. |
| Images (PNG, JPEG, GIF, BMP, WebP) | Recognised by their first bytes and handed to the vision path (Part 2). Until a vision checkpoint exists, they are refused with a clear message. |
| Anything else (programs, archives) | Refused, so binary noise never reaches the model |

Where it is wired in:

- `stratagem-serve` accepts OpenAI-style content parts:
  `{"type":"text"}` and `{"type":"file","file":{"filename":...,"file_data":"data:...;base64,..."}}`.
  Up to 16 files and 24 MiB per request.
- `stratagem-generate --file PATH` (repeatable) puts files before the prompt.
- `stratagem-read-file PATH` shows exactly the text Stratagem would read.

What the PDF reader does not do: scanned pages (pictures of text, needs OCR,
which is a vision job), password-protected PDFs, fonts with no ToUnicode map
in composite fonts, and text drawn inside form objects. Each of these is
reported in a note at the top of the file block instead of failing silently.

### The real limit: context length

The current model reads **512 bytes** at a time, about 500 characters, and
the newest text wins. A one-page file does not fit next to a question. So
today a file mostly helps with short snippets. The fixes, in order of how
much they help:

1. **Pick the relevant part of the file.** When the file plus the question
   is longer than the context, Stratagem keeps the pieces of each file that
   share the most words with the question, in their original order, and
   says so at the top of the file block. Cheap, no retraining. Done (serve
   and `stratagem-generate --file`).
2. **Longer context.** Training at 2,048 bytes puts 4x more positions in
   every sample (attention cost grows faster than that) and means continuing the 60M run with a
   longer position table (or restarting). That is a training-run decision
   for the runner thread and Script, not something to change from here.
3. **A real subword tokenizer** (the BPE work already in the repo) packs
   about 3-4x more text into the same number of positions.

## Part 2: images, with Stratagem's own vision encoder

### Shape of the model

```text
picture ──► resize to 128x128 ──► StratagemVision (own ViT, from random weights)
                                         │ 64 patch vectors (8x8 grid of 16px patches)
                                         ▼
                                  projector (2 small layers) ──► 64 vectors the width of the LM
                                         │
text:  "<user>\n<image>\n" [64 image vectors] "\n</image>\nWhat is this?\n<assistant>\n" ──► StratagemLM
```

- **Vision encoder:** a small Vision Transformer. Default: 128x128 RGB,
  16-pixel patches (64 patches), 6 layers, width 384, 6 heads. About 11M
  parameters. Weights start random.
- **Projector:** Linear, GELU, Linear, from 384 to the language model's
  width (640 for the 60M run).
- **Joining:** the 64 image vectors take 64 positions in the language model's
  input, between the plain-text markers `<image>` and `</image>`. Using text
  markers means the byte vocabulary and the text checkpoint stay exactly the
  same shape. The text model is loaded as-is; nothing about text-only use
  changes.
- **Context cost:** 64 of the 512 positions, leaving 448 bytes for text.

### Training stages

| Stage | What trains | Data | Where |
| --- | --- | --- | --- |
| V0 smoke | encoder + projector + tiny LM | Synthetic shapes made in code (coloured circles, squares, triangles at named positions) | CI on CPU, seconds |
| V1 captioning | encoder + projector; **language model frozen** | Licensed image + caption pairs (below) | Script's PC, only after Script says yes |
| V2 joint | everything, low learning rate, mixed with text-only batches so writing doesn't get worse | Same + text corpus | Later |
| V3 questions | everything | Question/answer pairs about images | Later, needs data |

Freezing the language model in V1 means image training can never damage the
text training that is running now: it only reads the text checkpoint.

Loss is only on caption bytes (the answer), never on the image positions or
the prompt.

### What fits on one RTX 5070 (12 GB)

- 60M language model in bf16 for the forward pass, plus an 11M encoder with
  AdamW state: well under 2 GB of weights and optimizer state.
- Batch of 64 images at 128x128 with 64 image positions and ~120 caption
  bytes: activations are a few GB. Batch 64-128 fits.
- The likely bottleneck is decoding JPEGs, not the GPU. The fetch step
  therefore decodes each image once into 128x128 uint8 shards (48 KiB per
  image, about 4.8 GB per 100,000 images) and training reads those.

### Honest expectations

CLIP-class vision models learned from hundreds of millions of pictures.
Stratagem will start from about a hundred thousand. With that, a model this
size can realistically learn:

- main colours, light/dark, indoor/outdoor, rough scene type
- the common things in COCO's pictures (people, animals, vehicles, food,
  furniture) and say "a dog on a couch"-style captions, often with mistakes
- simple layouts in synthetic images (what shape is where)

It will not, for a long time: read text in pictures, count reliably,
recognise specific people or game characters, or describe fine detail. Those
need much more data and a larger model.

### Image data: licence rules

Every image must have a recorded licence that allows training and
redistribution of a model trained on it. Anything unclear is skipped.

| Source | Captions licence | Images | Decision |
| --- | --- | --- | --- |
| Synthetic shapes (generated in code) | Ours | Ours | Use (V0, tests) |
| COCO 2017 captions | CC BY 4.0 (COCO Consortium) | Each Flickr image has its own licence, listed in the annotation file | Use **only** images marked CC BY 2.0, "No known copyright restrictions" (Flickr Commons) or "United States Government Work". Skip every NonCommercial, NoDerivs and ShareAlike image. |
| Open Images V7 + Localized Narratives | CC BY 4.0 (Google) | Per-image licence in Open Images metadata, mostly CC BY 2.0 | Good next source, same per-image filter. Larger download, later. |
| LAION, CC3M/CC12M, other web scrapes | Varies | Unknown rights per image | Skip |
| CIFAR, ImageNet | Unclear / research-only | | Skip |

COCO's site also says the images' use must follow the Flickr Terms of Use.
The fetch script keeps each image's own licence, owner page and Flickr URL in
a manifest next to the shards, so attribution can be produced for every image
used.

### Sharing the GPU with text training

Script chose (Dec 23 2026): **picture training takes 1 in every 4 sessions.**

`.github/workflows/stratagem-image-training.yml` runs a small waiting job on
a GitHub-hosted machine. When 3 text sessions have finished successfully, it
queues a picture session (`scripts/image-session.ps1`) on the training PC.
After a successful picture session it starts waiting again. The runner runs
one job at a time, so picture sessions take the next free turn and never
overlap text training. (A first version listened for "text session
finished" events, but GitHub does not send those for text sessions started by
the workflow token, so no picture session ever ran; this replaced it.) Each picture session is bounded like a text session
(15 minutes of training, then a checkpoint and a picture report card of up to 5 minutes) and does one of two things:

1. Until all licence-checked COCO pictures are downloaded, it downloads
   (resumable, stops between shards when its time is up). Pillow is
   installed through the `vision` extra in this step.
2. After that, it trains the vision encoder against a fixed copy of the text
   model (`checkpoints\vision-lm-snapshot`, made once from
   `checkpoints\stratagem-60m`). The live text checkpoint is never written.

### Moving to the word-piece text model

Since Dec 2026 the text model reads word pieces (`docs/WORD_SPLITTER.md`).
The picture reader follows it without changing the schedule or the GPU share
(`model/stratagem_model/vision_plan.py`):

1. Until `stratagem-bpe` has trained 20,000 steps (the same wait chat
   uses), picture sessions keep training `vision-v1` on the letter model.
2. The first picture session after that copies the word-piece model once
   into `checkpoints\vision-lm-words` (its last good copy, `stratagem-bpe-good`,
   when there is one) and starts a new picture run, `checkpoints\vision-words`.
   Its encoder starts from `vision-v1`'s weights, so what it already learned
   about pictures carries over; only the link into the new text model has to
   be learned again. Later picture sessions carry on with `vision-words`.
3. `vision-v1` and `vision-lm-snapshot` are kept as they are, never deleted.

After every picture session the trained reader takes the **picture report
card** (`picture_card.py`): 32 held-out pictures, the four picture questions
in turn, right when the answer uses at least half the words of a reference
caption, and an error score per letter of the reference captions, which means
the same for both readers. The first word-piece card also scores the letter
reader once on the same pictures. Cards are saved with the text cards in
`logs\report-card.jsonl` (`pictures` and `pictures-letters`) and show on the
run's page.

The app uses the word-piece reader only once its latest card is at least as
good as the letter reader's (as many right, error score no higher); until
then it keeps the letter reader (`stratagem-vision-plan app --checkpoints ...`
says which and why).

The desktop app starts `stratagem-serve` with `--vision-checkpoint auto`: the
server looks in the folder that holds the chat checkpoint (normally
`StratagemTraining\checkpoints`) and loads the reader chosen above, or runs
with pictures off when there is none yet or it can't be loaded. It prints
which one it picked, and `/health` says `"pictures": true` when pictures are
on. Restart the model from the app to pick up a newer picture reader.

If text training stops, the waiting job gives up after about 5 hours and an
hourly schedule restarts it. Setting the
repository variable `STRATAGEM_IMAGE_TRAINING` to `false` pauses picture
sessions; manual runs from the Actions tab always work.

### Libraries

- Training and the vision encoder: PyTorch only (already required).
- Decoding PNG/JPEG for training data and for `stratagem-serve`: Pillow, an
  optional extra (`pip install -e ".[vision]"`). It is a decoder, not a model.
  Installing it on the runner needs Script's yes.

## Order of work (small PRs)

1. This document + file reading in inference (text, code, PDF). Done (#83).
2. Vision encoder, projector, image-aware forward pass, synthetic shapes
   data and a captioning trainer, all tested on CPU in CI. Done.
3. COCO fetch script for the runner (filters licences, writes shards and a
   licence manifest). Not run in CI. Done, not yet run.
4. Image parts in `stratagem-serve` (`--vision-checkpoint`). Done.
5. Pick-the-relevant-chunk for long files. Done.
6. V1 training on Script's PC: 1 in every 4 sessions (Script's choice). Set up.

## Commands

```powershell
cd model
python -m pip install -e ".[vision]"   # Pillow, to decode pictures

# Warm-up on drawn shapes (no downloads). --tiny-lm trains a small throwaway
# language model too; this only proves the pipeline learns.
stratagem-vision-train --tiny-lm --data synthetic --image-size 64 --patch-size 8 --out .\checkpoints\vision-shapes

# Count, then fetch, licence-checked COCO pictures (on the training PC only).
stratagem-fetch-coco --out $env:USERPROFILE\StratagemTraining\images\coco128 --list-only
stratagem-fetch-coco --out $env:USERPROFILE\StratagemTraining\images\coco128

# Stage V1: frozen text model, train the vision encoder. Bounded session.
stratagem-vision-train --lm-checkpoint $env:USERPROFILE\StratagemTraining\checkpoints\stratagem-60m `
  --data $env:USERPROFILE\StratagemTraining\images\coco128 --max-minutes 18 --resume `
  --out $env:USERPROFILE\StratagemTraining\checkpoints\vision-v1

# Ask it about a picture.
stratagem-describe --checkpoint $env:USERPROFILE\StratagemTraining\checkpoints\vision-v1 .\photo.jpg

# Or let the chat server answer about pictures sent as image_url data URLs
# or picture files (up to 6 per request; remote addresses are never fetched).
stratagem-serve --checkpoint $env:USERPROFILE\StratagemTraining\checkpoints\stratagem-60m `
  --vision-checkpoint $env:USERPROFILE\StratagemTraining\checkpoints\vision-v1
```

Messages with pictures are answered by the text model the vision checkpoint
was trained with (the fixed copy); messages without pictures still use the
`--checkpoint` model.

The vision checkpoint records the SHA-256 of the text model it was trained
against. If the text model keeps training, its weights change, so stage V1
should use a frozen copy of the text checkpoint (copy the folder once) rather
than the live one that the text sessions keep updating.
