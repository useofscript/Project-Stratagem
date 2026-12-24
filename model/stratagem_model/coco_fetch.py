"""Fetch licence-checked COCO 2017 pictures and captions into training shards.

Run this on the training PC (the Windows runner), not in CI: it downloads
the 241 MB caption file from the COCO site and then one picture at a time.

Licence rule (see docs/MULTIMODAL.md): the captions are CC BY 4.0 (COCO
Consortium). Each picture keeps the licence its Flickr owner chose, listed
in the caption file. Only pictures under these are kept:

* Creative Commons Attribution 2.0 (CC BY 2.0)
* "No known copyright restrictions" (Flickr Commons)
* "United States Government Work"

Every NonCommercial, NoDerivs and ShareAlike picture is skipped, as is any
licence not on that list. Each kept picture's id, licence, Flickr page and
download address go into ``manifest.jsonl`` so attribution can always be
produced.

Pictures are centre-cropped, resized (128 px by default) and stored as uint8
in ``images-NNNNN.pt`` shards; the JPEGs are not kept. Re-running skips
finished shards, so an interrupted fetch picks up where it stopped.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from typing import Callable, Iterable
import urllib.request
import zipfile

import torch

from .vision_data import load_image, save_shard, shard_paths

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CAPTION_FILES = ("annotations/captions_train2017.json", "annotations/captions_val2017.json")
ALLOWED_LICENCES = {
    "creativecommons.org/licenses/by/2.0": "CC BY 2.0",
    "flickr.com/commons/usage": "No known copyright restrictions (Flickr Commons)",
    "usa.gov/copyright.shtml": "United States Government Work",
}
CAPTIONS_LICENCE = "CC BY 4.0, COCO Consortium (https://cocodataset.org/#termsofuse)"
USER_AGENT = "stratagem-dataset-fetch/1.0"
SHARD_SIZE = 2000
COMPLETE_FILE = "COMPLETE.json"


def normalise_licence_url(url: str) -> str:
    text = str(url or "").strip().lower()
    for prefix in ("https://", "http://"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text.startswith("www."):
        text = text[4:]
    return text.rstrip("/")


def allowed_licences(licences: Iterable[dict]) -> dict[int, dict]:
    """Map allowed licence ids to {name, url, label} from a COCO ``licenses`` list."""
    allowed = {}
    for licence in licences:
        label = ALLOWED_LICENCES.get(normalise_licence_url(licence.get("url", "")))
        if label is not None:
            allowed[int(licence["id"])] = {"name": licence.get("name", ""), "url": licence.get("url", ""),
                                           "label": label}
    return allowed


def select_images(caption_data: dict, split: str) -> list[dict]:
    """Return kept pictures from one COCO captions file, each with its captions and licence."""
    allowed = allowed_licences(caption_data.get("licenses", []))
    if not allowed:
        raise ValueError("the caption file lists none of the allowed licences; refusing to guess")
    captions: dict[int, list[str]] = {}
    for annotation in caption_data.get("annotations", []):
        text = " ".join(str(annotation.get("caption", "")).split())
        if text:
            captions.setdefault(int(annotation["image_id"]), []).append(text)
    kept = []
    for image in caption_data.get("images", []):
        licence = allowed.get(int(image.get("license", -1)))
        texts = captions.get(int(image["id"]))
        if licence is None or not texts or not str(image.get("coco_url", "")).startswith("http://images.cocodataset.org/"):
            continue
        kept.append({
            "id": int(image["id"]), "split": split, "file_name": image.get("file_name", ""),
            "coco_url": image["coco_url"], "flickr_url": image.get("flickr_url", ""),
            "licence": licence["label"], "licence_url": licence["url"], "captions": texts,
        })
    kept.sort(key=lambda item: (item["split"], item["id"]))
    return kept


def http_get(url: str, *, timeout: float = 60.0, attempts: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except OSError as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise OSError(f"could not download {url}: {last}")


def download_file(url: str, path: Path) -> str:
    """Download to ``path`` (skipped if already there) and return its SHA-256."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        temporary.replace(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_caption_files(zip_path: Path) -> list[dict]:
    kept = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in CAPTION_FILES:
            split = "val" if "val" in name else "train"
            with archive.open(name) as handle:
                kept.extend(select_images(json.load(handle), split))
    return kept


def build_shards(items: list[dict], out: Path, *, image_size: int, fetch: Callable[[str], bytes],
                 workers: int = 8, shard_size: int = SHARD_SIZE, log=print,
                 deadline: float | None = None) -> dict:
    """Download, resize and write shards. Finished shards are skipped on re-runs.

    With ``deadline`` (a ``time.monotonic()`` value) it stops between shards
    once the time is up; ``totals["complete"]`` says whether every shard is done.
    """
    out.mkdir(parents=True, exist_ok=True)
    done = {path.name for path in shard_paths(out)}
    totals = {"images": 0, "failed": 0, "by_licence": {}, "complete": True}

    def one(item: dict):
        try:
            return item, load_image(fetch(item["coco_url"]), image_size)
        except Exception as exc:  # a broken or missing picture is skipped, not fatal
            return item, exc

    for shard_index, start in enumerate(range(0, len(items), shard_size)):
        name = f"images-{shard_index:05d}.pt"
        chunk = items[start:start + shard_size]
        records_path = out / f"manifest-{shard_index:05d}.jsonl"
        if name in done and records_path.exists():
            for line in records_path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                totals["images"] += 1
                totals["by_licence"][record["licence"]] = totals["by_licence"].get(record["licence"], 0) + 1
            continue
        if deadline is not None and time.monotonic() >= deadline:
            totals["complete"] = False
            log("Time is up for this session; the next one carries on from here.")
            break
        pictures, captions, records = [], [], []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for item, result in pool.map(one, chunk):
                if isinstance(result, Exception):
                    totals["failed"] += 1
                    continue
                pictures.append(result)
                captions.append(item["captions"])
                record = {key: item[key] for key in ("id", "split", "coco_url", "flickr_url", "licence", "licence_url")}
                records.append(record)
                totals["by_licence"][item["licence"]] = totals["by_licence"].get(item["licence"], 0) + 1
        if pictures:
            save_shard(out / name, torch.stack(pictures), captions, records)
            temporary = records_path.with_name(records_path.name + ".tmp")
            temporary.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
            temporary.replace(records_path)
        totals["images"] += len(pictures)
        log(f"{name}: {len(pictures)} pictures ({totals['images']} so far, {totals['failed']} failed)")
    return totals


def write_licence_notes(out: Path, totals: dict, annotations_sha256: str, image_size: int) -> None:
    lines = [
        "# Stratagem image data: COCO 2017, licence-filtered", "",
        f"Captions: {CAPTIONS_LICENCE}.", "",
        "Pictures: each keeps its own Flickr licence. Only these were kept:", "",
    ]
    for label, count in sorted(totals["by_licence"].items()):
        lines.append(f"- {label}: {count} pictures")
    lines += [
        "", "NonCommercial, NoDerivs and ShareAlike pictures were skipped.",
        "Per-picture licence, Flickr page and source address: manifest-*.jsonl.",
        f"Stored as {image_size}x{image_size} centre crops; the original files were not kept.",
        f"Caption archive SHA-256: {annotations_sha256}", "",
        "COCO's site also asks that use of the pictures follow the Flickr Terms of Use.", "",
    ]
    (out / "LICENSES.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, help="Folder for shards, manifest and LICENSES.md")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None, help="Stop after this many pictures")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list-only", action="store_true", help="Count allowed pictures without downloading them")
    parser.add_argument("--max-minutes", type=float, default=0,
                        help="Stop between shards after this many minutes; re-run to continue")
    args = parser.parse_args(argv)
    try:
        import PIL  # noqa: F401  (only checking Pillow is installed)
    except ImportError:
        parser.error('Pillow is needed to decode the pictures: pip install -e ".[vision]"')
    out = Path(args.out)
    zip_path = out / "source" / "annotations_trainval2017.zip"
    print(f"Caption archive: {ANNOTATIONS_URL}")
    digest = download_file(ANNOTATIONS_URL, zip_path)
    items = read_caption_files(zip_path)
    counts: dict[str, int] = {}
    for item in items:
        counts[item["licence"]] = counts.get(item["licence"], 0) + 1
    print(f"{len(items)} pictures have an allowed licence: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    if args.list_only:
        return
    if args.max_images is not None:
        items = items[:args.max_images]
    deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes > 0 else None
    totals = build_shards(items, out, image_size=args.image_size, fetch=http_get, workers=args.workers,
                          deadline=deadline)
    write_licence_notes(out, totals, digest, args.image_size)
    if not totals["complete"]:
        print(f"Paused: {totals['images']} pictures so far in {out}. Run again to continue.")
        return
    (out / COMPLETE_FILE).write_text(json.dumps({"images": totals["images"], "failed": totals["failed"],
                                                 "by_licence": totals["by_licence"], "image_size": args.image_size,
                                                 "annotations_sha256": digest}, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {totals['images']} pictures in {out} ({totals['failed']} could not be downloaded).")


if __name__ == "__main__":
    main()
