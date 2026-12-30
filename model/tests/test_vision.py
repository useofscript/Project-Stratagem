import io
import json

import pytest
import torch

from stratagem_model.config import ModelConfig
from stratagem_model.describe import describe_picture, load_vlm
from stratagem_model.model import StratagemLM
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.vision import IGNORE_INDEX, StratagemVLM, StratagemVision, VisionConfig, pixels_from_uint8
from stratagem_model.vision_data import (
    ImageCaptionSource,
    caption_accuracy,
    collate,
    encode_image_example,
    load_image,
    load_shards,
    save_shard,
    synthetic_shapes,
)
from stratagem_model import vision_train


def tiny(context=96, width=32):
    lm = StratagemLM(ModelConfig(vocab_size=259, context_length=context, d_model=width, n_heads=2, n_layers=1))
    config = VisionConfig(image_size=32, patch_size=8, d_model=24, n_heads=2, n_layers=1, lm_width=width)
    return lm, config


def test_vision_encoder_makes_one_vector_per_patch():
    config = VisionConfig(image_size=32, patch_size=8, d_model=24, n_heads=2, n_layers=1, lm_width=16)
    out = StratagemVision(config)(torch.zeros(3, 3, 32, 32))
    assert out.shape == (3, 16, 24)
    with pytest.raises(ValueError):
        StratagemVision(config)(torch.zeros(1, 3, 16, 16))


def test_default_config_matches_plan():
    config = VisionConfig()
    assert config.num_patches == 64
    params = sum(p.numel() for p in StratagemVision(config).parameters())
    assert 9_000_000 < params < 13_000_000


@pytest.mark.parametrize("kwargs", [dict(image_size=30, patch_size=8), dict(d_model=25, n_heads=2), dict(lm_width=0)])
def test_bad_vision_configs_are_refused(kwargs):
    with pytest.raises(ValueError):
        VisionConfig(**kwargs)


def test_image_vectors_replace_marked_positions_only():
    torch.manual_seed(0)
    lm, config = tiny()
    vlm = StratagemVLM(lm, config)
    tokenizer = ByteTokenizer()
    ids, mask, _ = encode_image_example(tokenizer, None, config.num_patches, 96)
    pixels = pixels_from_uint8(torch.randint(0, 255, (1, 3, 32, 32), dtype=torch.uint8))
    embedded = vlm.input_embeddings(ids[None], mask[None], pixels)
    positions = lm.position_embedding(torch.arange(ids.numel()))
    text_only = lm.token_embedding(ids[None]) + positions
    assert torch.allclose(embedded[0, ~mask], text_only[0, ~mask])
    image_part = embedded[0, mask] - positions[mask]
    assert torch.allclose(image_part, vlm.image_embeddings(pixels)[0], atol=1e-6)


def test_mask_and_pixels_must_agree():
    lm, config = tiny()
    vlm = StratagemVLM(lm, config)
    ids, mask, _ = encode_image_example(ByteTokenizer(), None, config.num_patches, 96)
    with pytest.raises(ValueError, match="no pixels"):
        vlm(ids[None], mask[None], None)
    with pytest.raises(ValueError, match="exactly"):
        vlm(ids[None], mask[None], torch.zeros(2, 3, 32, 32))
    with pytest.raises(ValueError, match="width"):
        StratagemVLM(lm, VisionConfig(image_size=32, patch_size=8, d_model=24, n_heads=2, n_layers=1, lm_width=7))


def test_example_layout_trains_only_on_the_caption():
    tokenizer = ByteTokenizer()
    ids, mask, targets = encode_image_example(tokenizer, "a red circle.", 4, 96, prompt="Describe the picture.")
    assert int(mask.sum()) == 4 and ids.shape == mask.shape == targets.shape
    trained = targets[targets != IGNORE_INDEX].tolist()
    assert tokenizer.decode(trained) == "a red circle."
    assert trained[-1] == tokenizer.eos_id
    prompt_text = tokenizer.decode([t for t, m in zip(ids.tolist(), mask.tolist()) if not m])
    assert prompt_text.startswith("\n<user>\n<image>\n\n</image>\nDescribe the picture.\n<assistant>\n")
    with pytest.raises(ValueError):
        encode_image_example(tokenizer, "x", 200, 96)


def test_frozen_language_model_is_never_changed():
    torch.manual_seed(1)
    lm, config = tiny()
    before = {k: v.clone() for k, v in lm.state_dict().items()}
    vlm = StratagemVLM(lm, config, freeze_language_model=True)
    vlm.train()
    assert not lm.training
    optimizer = torch.optim.AdamW(vlm.trainable_parameters(), lr=1e-2)
    images, captions = synthetic_shapes(4, 32, seed=1)
    examples = [encode_image_example(ByteTokenizer(), c, config.num_patches, 96) for c in captions]
    ids, mask, targets = collate(examples, 0)
    vision_before = vlm.vision.patch_embedding.weight.clone()
    for _ in range(3):
        optimizer.zero_grad()
        _, loss = vlm(ids, mask, pixels_from_uint8(images), targets)
        loss.backward()
        optimizer.step()
    assert all(torch.equal(before[k], v) for k, v in lm.state_dict().items())
    assert not torch.equal(vision_before, vlm.vision.patch_embedding.weight)


def test_synthetic_shapes_are_drawn_and_captioned():
    images, captions = synthetic_shapes(6, 64, seed=3)
    assert images.shape == (6, 3, 64, 64) and images.dtype == torch.uint8
    assert all(c.startswith("a ") and c.endswith(".") for c in captions)
    again, same = synthetic_shapes(6, 64, seed=3)
    assert torch.equal(images, again) and captions == same
    # A shape actually changes pixels away from the plain background.
    assert all(len(torch.unique(img.reshape(3, -1), dim=1)[0]) > 1 for img in images)


def test_caption_accuracy():
    assert caption_accuracy("a large red circle at the top.", "a large red circle at the top.") == 1.0
    assert caption_accuracy("a small blue square", "a large red circle") == 0.25


def test_shards_round_trip(tmp_path):
    images, captions = synthetic_shapes(5, 32, seed=4)
    save_shard(tmp_path / "images-00000.pt", images[:3], [[c] for c in captions[:3]], [{"id": i} for i in range(3)])
    save_shard(tmp_path / "images-00001.pt", images[3:], [[c, "other"] for c in captions[3:]], [{"id": 3}, {"id": 4}])
    source = load_shards(tmp_path)
    assert len(source) == 5 and torch.equal(source.images, images)
    assert source.captions[4] == [captions[4], "other"]
    assert len(load_shards(tmp_path, limit=2)) == 2
    with pytest.raises(ValueError):
        load_shards(tmp_path, image_size=64)
    with pytest.raises(FileNotFoundError):
        load_shards(tmp_path / "missing")


def test_batches_have_matching_shapes():
    images, captions = synthetic_shapes(8, 32, seed=5)
    batch = next(ImageCaptionSource(images, captions).batches(4, ByteTokenizer(), 16, 96))
    pics, ids, mask, targets = batch
    assert pics.shape == (4, 3, 32, 32)
    assert ids.shape == mask.shape == targets.shape
    assert mask.sum(dim=1).tolist() == [16, 16, 16, 16]


def test_load_image_crops_and_resizes():
    Image = pytest.importorskip("PIL.Image")
    picture = Image.new("RGB", (80, 40), (255, 0, 0))
    for x in range(20):
        for y in range(40):
            picture.putpixel((x, y), (0, 0, 255))  # left strip is cut off by the centre crop
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    out = load_image(buffer.getvalue(), 16)
    assert out.shape == (3, 16, 16) and out.dtype == torch.uint8
    assert out[0].float().mean() > 250 and out[2].float().mean() < 5


def test_training_session_learns_resumes_and_describes(tmp_path):
    out = tmp_path / "vision"
    common = ["--tiny-lm", "--data", "synthetic", "--synthetic-count", "64", "--image-size", "32",
              "--patch-size", "8", "--vision-width", "32", "--vision-heads", "2", "--vision-layers", "1",
              "--batch-size", "8", "--warmup-steps", "2", "--log-every", "5", "--checkpoint-every", "0",
              "--eval-samples", "1", "--device", "cpu", "--precision", "fp32", "--out", str(out)]
    first = vision_train.run(vision_train.build_parser().parse_args(common + ["--steps", "12"]))
    assert first["step"] == 12 and torch.isfinite(torch.tensor(first["train_loss"]))
    second = vision_train.run(vision_train.build_parser().parse_args(common + ["--steps", "3", "--resume"]))
    assert second["step"] == 15
    meta = json.loads((out / "vision_meta.json").read_text())
    assert meta["train_lm"] is True and meta["step"] == 15

    vlm, tokenizer = load_vlm(out, torch.device("cpu"))
    images, _ = synthetic_shapes(1, 32, seed=99)
    text = describe_picture(vlm, tokenizer, images[0], max_tokens=5)
    assert isinstance(text, str)

    # Resuming with different data is refused instead of silently mixing runs.
    changed = common + ["--steps", "1", "--resume"]
    changed[changed.index("64")] = "65"
    with pytest.raises(ValueError, match="data changed"):
        vision_train.run(vision_train.build_parser().parse_args(changed))


def test_frozen_text_checkpoint_mode(tmp_path):
    torch.manual_seed(2)
    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    config = ModelConfig(vocab_size=259, context_length=96, d_model=32, n_heads=2, n_layers=1)
    config.save(lm_dir / "config.json")
    ByteTokenizer().save(lm_dir / "tokenizer.json")
    lm = StratagemLM(config)
    torch.save({"model": lm.state_dict()}, lm_dir / "model.pt")
    original = (lm_dir / "model.pt").read_bytes()
    out = tmp_path / "vision"
    args = vision_train.build_parser().parse_args([
        "--lm-checkpoint", str(lm_dir), "--data", "synthetic", "--synthetic-count", "16", "--image-size", "32",
        "--patch-size", "8", "--vision-width", "16", "--vision-heads", "2", "--vision-layers", "1",
        "--batch-size", "4", "--steps", "2", "--warmup-steps", "0", "--checkpoint-every", "0",
        "--eval-samples", "1", "--device", "cpu", "--out", str(out)])
    vision_train.run(args)
    assert (lm_dir / "model.pt").read_bytes() == original
    state = torch.load(out / "vision.pt", weights_only=True)
    assert "language_model" not in state and state["meta"]["train_lm"] is False
    vlm, _ = load_vlm(out, torch.device("cpu"))
    assert vlm.freeze_language_model

    # A changed text model is caught before describing.
    torch.save({"model": StratagemLM(config).state_dict(), "extra": 1}, lm_dir / "model.pt")
    with pytest.raises(ValueError, match="text model changed"):
        load_vlm(out, torch.device("cpu"))


def test_loops_are_cut_off():
    from stratagem_model.vision import trim_repeat

    phrase = list(b"a beard with a black beard... ")
    looped = list(b"A person in a coat with ") + phrase * 3
    trimmed, found = trim_repeat(looped)
    assert found and len(trimmed) == len(looped) - 40
    plain = list(b"a small red triangle at the top left and a large red triangle at the top.")
    assert trim_repeat(plain) == (plain, False)


def test_resume_loads_state_on_the_cpu(tmp_path, monkeypatch):
    # Loading the random-number state onto the GPU broke resuming on the PC.
    out = tmp_path / "v"
    args = ["--tiny-lm", "--data", "synthetic", "--synthetic-count", "16", "--image-size", "32", "--patch-size", "8",
            "--vision-width", "16", "--vision-heads", "2", "--vision-layers", "1", "--batch-size", "4",
            "--warmup-steps", "0", "--checkpoint-every", "0", "--eval-samples", "1", "--device", "cpu",
            "--out", str(out), "--steps", "1"]
    vision_train.run(vision_train.build_parser().parse_args(args))
    seen = []
    real_load = torch.load

    def spy(path, *a, **kw):
        seen.append(str(kw.get("map_location")))
        return real_load(path, *a, **kw)

    monkeypatch.setattr(vision_train.torch, "load", spy)
    assert vision_train.run(vision_train.build_parser().parse_args(args + ["--resume"]))["step"] == 2
    assert seen[0] == "cpu"


def test_printing_odd_characters_never_ends_a_session(monkeypatch):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr("sys.stdout", stream)
    vision_train.safe_console()
    print("caption with \ufffd and \u2603")
    stream.flush()


def test_captions_stop_at_the_end_of_the_line():
    from stratagem_model.describe import first_line, newline_ids, repeat_window

    tokenizer = ByteTokenizer()
    assert newline_ids(tokenizer) == frozenset({ord("\n") + 3})
    assert repeat_window(tokenizer) == 40
    assert first_line("  A man on a horse.\nAdams. Adams.\n") == "A man on a horse."
    assert first_line("\n\n") == ""

    class Pieces:
        vocab_size = 3 + 4
        token_bytes = [b"a", b".\n", b"man", b"\n\n"]

    assert newline_ids(Pieces()) == frozenset({4, 6})
    assert repeat_window(Pieces()) == 12


def test_describe_stops_after_a_line_break():
    torch.manual_seed(5)
    lm, config = tiny()
    vlm = StratagemVLM(lm, config)
    newline = ord("\n") + 3
    with torch.no_grad():
        # Make the model always predict a letter, then a line break.
        lm.lm_head.weight.zero_()
    calls = {"n": 0}
    original = vlm.forward

    def scripted(ids, mask=None, pixels=None, targets=None):
        logits, loss = original(ids, mask, pixels, targets)
        logits = torch.full_like(logits, -1e9)
        logits[:, -1, newline if calls["n"] >= 2 else ord("a") + 3] = 0
        calls["n"] += 1
        return logits, loss

    vlm.forward = scripted
    ids, mask, _ = encode_image_example(ByteTokenizer(), None, config.num_patches, 96)
    pixels = pixels_from_uint8(torch.zeros(1, 3, 32, 32, dtype=torch.uint8))
    out = vlm.describe(ids[None], mask[None], pixels, max_new_tokens=50, stop_ids={newline})
    assert out == [ord("a") + 3, ord("a") + 3, newline]
