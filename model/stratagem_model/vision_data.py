"""Image + caption data for training Stratagem's vision encoder.

Three sources:

* ``synthetic_shapes``: pictures drawn in code (coloured shapes at named
  places) with exact captions. No downloads, no licence questions. Used by
  the CI tests and as a warm-up.
* image shards: ``images-NNNNN.pt`` files written by the fetch step
  (``stratagem_model.coco_fetch``), each holding uint8 pictures already
  resized to the training size plus their captions.
* ``load_image``: one picture file decoded with Pillow (optional extra),
  for describing images after training.
"""
from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any, Iterator

import torch

from .vision import IGNORE_INDEX

PROMPTS = (
    "Describe the picture.",
    "What is in this image?",
    "What do you see?",
    "Describe this image briefly.",
)

COLOURS = {
    "red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 80, 220), "yellow": (240, 210, 40),
    "purple": (140, 60, 180), "orange": (245, 140, 30), "white": (245, 245, 245), "black": (20, 20, 20),
}
SHAPES = ("circle", "square", "triangle")
PLACES = {
    "top left": (0.25, 0.25), "top": (0.5, 0.25), "top right": (0.75, 0.25),
    "left": (0.25, 0.5), "middle": (0.5, 0.5), "right": (0.75, 0.5),
    "bottom left": (0.25, 0.75), "bottom": (0.5, 0.75), "bottom right": (0.75, 0.75),
}


def _draw(canvas: torch.Tensor, shape: str, centre: tuple[float, float], radius: float,
          colour: tuple[int, int, int]) -> None:
    size = canvas.size(-1)
    coords = torch.arange(size, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    cx, cy = centre[0] * size, centre[1] * size
    if shape == "circle":
        mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2
    elif shape == "square":
        mask = ((x - cx).abs() <= radius * 0.85) & ((y - cy).abs() <= radius * 0.85)
    else:  # upward triangle
        top, bottom = cy - radius, cy + radius * 0.8
        half_width = (y - top) / (bottom - top) * radius
        mask = (y >= top) & (y <= bottom) & ((x - cx).abs() <= half_width)
    for channel, value in enumerate(colour):
        canvas[channel][mask] = value


def synthetic_shapes(count: int, image_size: int = 128, *, seed: int = 0) -> tuple[torch.Tensor, list[str]]:
    """Draw ``count`` pictures of one or two shapes and caption them exactly."""
    rng = random.Random(seed)
    images = torch.empty((count, 3, image_size, image_size), dtype=torch.uint8)
    captions: list[str] = []
    places = list(PLACES)
    for index in range(count):
        background = rng.choice([(128, 128, 128), (90, 110, 130), (200, 190, 170)])
        canvas = torch.empty((3, image_size, image_size), dtype=torch.uint8)
        for channel, value in enumerate(background):
            canvas[channel].fill_(value)
        parts = []
        chosen = rng.sample(places, rng.choice((1, 2)))
        for place in chosen:
            shape = rng.choice(SHAPES)
            colour = rng.choice(list(COLOURS))
            large = rng.random() < 0.5
            radius = image_size * (0.17 if large else 0.09)
            _draw(canvas, shape, PLACES[place], radius, COLOURS[colour])
            where = "in the middle" if place == "middle" else f"at the {place}"
            parts.append(f"a {'large' if large else 'small'} {colour} {shape} {where}")
        images[index] = canvas
        captions.append(" and ".join(parts) + ".")
    return images, captions


def encode_image_example(tokenizer: Any, caption: str | None, num_patches: int, context_length: int,
                         prompt: str = PROMPTS[0], placeholder_id: int | None = None):
    """Build one chat-formatted example with an image.

    Layout (same chat format as ``stratagem-serve``)::

        <bos>\\n<user>\\n<image>\\n [image positions] \\n</image>\\n{prompt}<eos>\\n<assistant>\\n{caption}<eos>

    Returns (input_ids, image_mask, targets); targets are ``IGNORE_INDEX``
    everywhere except the caption and its closing <eos>. With ``caption=None``
    only the prompt is built (for describing a new picture).
    """
    placeholder = tokenizer.pad_id if placeholder_id is None else placeholder_id
    before = [tokenizer.bos_id] + tokenizer.encode("\n<user>\n<image>\n")
    after = tokenizer.encode("\n</image>\n" + prompt) + [tokenizer.eos_id] + tokenizer.encode("\n<assistant>\n")
    prompt_ids = before + [placeholder] * num_patches + after
    mask = [False] * len(before) + [True] * num_patches + [False] * len(after)
    if caption is None:
        if len(prompt_ids) > context_length:
            raise ValueError("prompt with image does not fit the model context")
        return (torch.tensor(prompt_ids), torch.tensor(mask), None)
    answer = tokenizer.encode(caption) + [tokenizer.eos_id]
    room = context_length + 1 - len(prompt_ids)
    if room < 2:
        raise ValueError("prompt with image does not fit the model context")
    answer = answer[:room]
    sequence = prompt_ids + answer
    input_ids = sequence[:-1]
    targets = [IGNORE_INDEX] * (len(prompt_ids) - 1) + answer
    image_mask = mask + [False] * (len(input_ids) - len(mask))
    return torch.tensor(input_ids), torch.tensor(image_mask[: len(input_ids)]), torch.tensor(targets)


def collate(examples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], pad_id: int):
    """Right-pad a list of examples into batch tensors."""
    length = max(ids.numel() for ids, _, _ in examples)
    batch = len(examples)
    input_ids = torch.full((batch, length), pad_id, dtype=torch.long)
    image_mask = torch.zeros((batch, length), dtype=torch.bool)
    targets = torch.full((batch, length), IGNORE_INDEX, dtype=torch.long)
    for row, (ids, mask, target) in enumerate(examples):
        input_ids[row, : ids.numel()] = ids
        image_mask[row, : mask.numel()] = mask
        targets[row, : target.numel()] = target
    return input_ids, image_mask, targets


class ImageCaptionSource:
    """Random batches from in-memory images, each with one or more captions."""

    def __init__(self, images: torch.Tensor, captions: list[list[str]] | list[str]) -> None:
        if images.dtype != torch.uint8 or images.ndim != 4:
            raise ValueError("images must be a uint8 tensor [N, 3, H, W]")
        if len(captions) != images.size(0):
            raise ValueError("need one caption list per image")
        self.images = images
        self.captions = [[c] if isinstance(c, str) else list(c) for c in captions]
        if any(not c for c in self.captions):
            raise ValueError("every image needs at least one caption")

    def __len__(self) -> int:
        return self.images.size(0)

    def batches(self, batch_size: int, tokenizer: Any, num_patches: int, context_length: int,
                *, seed: int = 0) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        rng = random.Random(seed)
        while True:
            picks = [rng.randrange(len(self)) for _ in range(batch_size)]
            examples = [
                encode_image_example(tokenizer, rng.choice(self.captions[i]), num_patches, context_length,
                                     prompt=rng.choice(PROMPTS))
                for i in picks
            ]
            yield (self.images[picks],) + collate(examples, tokenizer.pad_id)


def shard_paths(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("images-*.pt"))


def save_shard(path: str | Path, images: torch.Tensor, captions: list[list[str]], records: list[dict]) -> None:
    """Write one shard atomically. ``records`` hold each image's id and licence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"images": images.contiguous(), "captions": captions,
                "records": [json.dumps(r, sort_keys=True) for r in records]}, temporary)
    temporary.replace(path)


def load_shards(directory: str | Path, *, limit: int | None = None,
                image_size: int | None = None) -> ImageCaptionSource:
    """Load every shard in a directory into memory (uint8, about 48 KiB per 128px image)."""
    images, captions = [], []
    total = 0
    paths = shard_paths(directory)
    if not paths:
        raise FileNotFoundError(f"no images-*.pt shards in {directory}")
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=True)
        if image_size is not None and shard["images"].size(-1) != image_size:
            raise ValueError(f"{path.name} has {shard['images'].size(-1)}px images, expected {image_size}px")
        images.append(shard["images"])
        captions.extend(shard["captions"])
        total += shard["images"].size(0)
        if limit is not None and total >= limit:
            break
    stacked = torch.cat(images)
    if limit is not None:
        stacked, captions = stacked[:limit], captions[:limit]
    return ImageCaptionSource(stacked, captions)


def load_image(data: bytes, image_size: int) -> torch.Tensor:
    """Decode a PNG/JPEG/GIF/BMP/WebP picture into uint8 [3, size, size].

    Uses Pillow, an optional extra (``pip install -e ".[vision]"``) that only
    decodes the file format. The picture is centre-cropped to a square and
    resized, the same way the training shards are made.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError('reading pictures needs Pillow: pip install -e ".[vision]"') from exc
    Image.MAX_IMAGE_PIXELS = 80_000_000
    with Image.open(io.BytesIO(data)) as picture:
        picture = ImageOps.exif_transpose(picture).convert("RGB")
        square = ImageOps.fit(picture, (image_size, image_size), method=Image.Resampling.BICUBIC)
        raw = torch.frombuffer(bytearray(square.tobytes()), dtype=torch.uint8)
    return raw.view(image_size, image_size, 3).permute(2, 0, 1).contiguous()


def caption_accuracy(predicted: str, expected: str) -> float:
    """Share of the expected caption's words that appear in order-insensitive form."""
    want = expected.lower().rstrip(".").split()
    got = predicted.lower().rstrip(".").split()
    if not want:
        return 0.0
    remaining = list(got)
    hits = 0
    for word in want:
        if word in remaining:
            remaining.remove(word)
            hits += 1
    return hits / len(want)


def parameter_count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def human_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


__all__ = [
    "ImageCaptionSource", "PROMPTS", "caption_accuracy", "collate", "encode_image_example", "human_count",
    "load_image", "load_shards", "parameter_count", "save_shard", "shard_paths", "synthetic_shapes",
]
