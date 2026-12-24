import io
import json

import pytest
import torch

from stratagem_model.coco_fetch import (
    allowed_licences,
    build_shards,
    normalise_licence_url,
    select_images,
    write_licence_notes,
)
from stratagem_model.vision_data import load_shards

# The licence table as it appears in COCO 2017 caption files.
LICENCES = [
    {"url": "http://creativecommons.org/licenses/by-nc-sa/2.0/", "id": 1, "name": "Attribution-NonCommercial-ShareAlike License"},
    {"url": "http://creativecommons.org/licenses/by-nc/2.0/", "id": 2, "name": "Attribution-NonCommercial License"},
    {"url": "http://creativecommons.org/licenses/by-nc-nd/2.0/", "id": 3, "name": "Attribution-NonCommercial-NoDerivs License"},
    {"url": "http://creativecommons.org/licenses/by/2.0/", "id": 4, "name": "Attribution License"},
    {"url": "http://creativecommons.org/licenses/by-sa/2.0/", "id": 5, "name": "Attribution-ShareAlike License"},
    {"url": "http://creativecommons.org/licenses/by-nd/2.0/", "id": 6, "name": "Attribution-NoDerivs License"},
    {"url": "http://flickr.com/commons/usage/", "id": 7, "name": "No known copyright restrictions"},
    {"url": "http://www.usa.gov/copyright.shtml", "id": 8, "name": "United States Government Work"},
]


def caption_file():
    images = [{"id": n, "license": n, "file_name": f"{n:012d}.jpg",
               "coco_url": f"http://images.cocodataset.org/train2017/{n:012d}.jpg",
               "flickr_url": f"http://farm.staticflickr.com/{n}.jpg"} for n in range(1, 9)]
    images.append({"id": 9, "license": 4, "coco_url": "http://elsewhere.example/9.jpg"})
    images.append({"id": 10, "license": 4, "coco_url": "http://images.cocodataset.org/train2017/10.jpg"})
    annotations = [{"image_id": n, "caption": f"  picture   number {n} "} for n in range(1, 10)]
    annotations.append({"image_id": 4, "caption": "another caption"})
    return {"licenses": LICENCES, "images": images, "annotations": annotations}


def test_only_attribution_commons_and_government_licences_are_allowed():
    allowed = allowed_licences(LICENCES)
    assert sorted(allowed) == [4, 7, 8]
    assert normalise_licence_url("HTTPS://www.Flickr.com/commons/usage/") == "flickr.com/commons/usage"


def test_selection_skips_restricted_offsite_and_uncaptioned_pictures():
    kept = select_images(caption_file(), "train")
    assert [item["id"] for item in kept] == [4, 7, 8]
    first = kept[0]
    assert first["captions"] == ["picture number 4", "another caption"]
    assert first["licence"] == "CC BY 2.0" and first["flickr_url"].endswith("4.jpg")
    with pytest.raises(ValueError, match="none of the allowed"):
        select_images({"licenses": LICENCES[:3], "images": [], "annotations": []}, "train")


def _jpeg(colour):
    Image = pytest.importorskip("PIL.Image")
    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), colour).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_shards_manifest_and_resume(tmp_path):
    items = select_images(caption_file(), "train")
    pictures = {item["coco_url"]: _jpeg((10 * item["id"], 0, 0)) for item in items}
    calls = []

    def fetch(url):
        calls.append(url)
        if url.endswith("000000000008.jpg"):
            raise OSError("gone")
        return pictures[url]

    totals = build_shards(items, tmp_path, image_size=16, fetch=fetch, workers=2, shard_size=2, log=lambda _: None)
    assert totals["images"] == 2 and totals["failed"] == 1
    source = load_shards(tmp_path)
    assert source.images.shape == (2, 3, 16, 16) and source.images.dtype == torch.uint8
    records = [json.loads(line) for p in sorted(tmp_path.glob("manifest-*.jsonl")) for line in p.read_text().splitlines()]
    assert [r["id"] for r in records] == [4, 7]
    assert {r["licence"] for r in records} == {"CC BY 2.0", "No known copyright restrictions (Flickr Commons)"}

    calls.clear()
    again = build_shards(items, tmp_path, image_size=16, fetch=fetch, workers=2, shard_size=2, log=lambda _: None)
    assert calls == ["http://images.cocodataset.org/train2017/000000000008.jpg"]  # finished shard skipped
    assert again["images"] == 2

    write_licence_notes(tmp_path, again, "abc", 16)
    notes = (tmp_path / "LICENSES.md").read_text()
    assert "CC BY 4.0" in notes and "CC BY 2.0: 1 pictures" in notes and "ShareAlike" in notes


def test_fetch_stops_between_shards_when_time_is_up(tmp_path):
    items = select_images(caption_file(), "train")
    pictures = {item["coco_url"]: _jpeg((5, 5, 5)) for item in items}
    totals = build_shards(items, tmp_path, image_size=16, fetch=pictures.__getitem__, workers=1, shard_size=1,
                          log=lambda _: None, deadline=0.0)
    assert totals["complete"] is False and totals["images"] == 0
    finished = build_shards(items, tmp_path, image_size=16, fetch=pictures.__getitem__, workers=1, shard_size=1,
                            log=lambda _: None)
    assert finished["complete"] is True and finished["images"] == 3
