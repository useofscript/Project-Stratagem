import json

import pytest
import torch

from stratagem_model import picture_card, vision_plan, vision_train
from stratagem_model.config import ModelConfig
from stratagem_model.describe import load_vlm
from stratagem_model.model import StratagemLM
from stratagem_model.serve import encode_chat_prompt_with_images
from stratagem_model.stratagem_bpe import StratagemBPE
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.vision_data import encode_image_example, save_shard, synthetic_shapes

TEXT = ("\n<user>\n<image>\n\n</image>\nDescribe the picture.\n<assistant>\n"
        "a large red circle at the top left and a small blue square in the middle. " * 40)


def text_model(folder, tokenizer, seed=0):
    folder.mkdir(parents=True)
    torch.manual_seed(seed)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=128, d_model=32, n_heads=2, n_layers=1)
    config.save(folder / "config.json")
    tokenizer.save(folder / "tokenizer.json")
    torch.save({"model": StratagemLM(config).state_dict()}, folder / "model.pt")


def history(path, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": "text", "model": "stratagem-bpe", "end_step": steps}) + "\n")


def train_args(lm, out, data, *extra):
    return vision_train.build_parser().parse_args([
        "--lm-checkpoint", str(lm), "--data", str(data), "--image-size", "32", "--patch-size", "8",
        "--vision-width", "16", "--vision-heads", "2", "--vision-layers", "1", "--batch-size", "4",
        "--steps", "2", "--warmup-steps", "0", "--checkpoint-every", "0", "--eval-samples", "1",
        "--device", "cpu", "--precision", "fp32", "--out", str(out), *extra])


@pytest.fixture
def training(tmp_path):
    root = tmp_path / "StratagemTraining"
    checkpoints = root / "checkpoints"
    text_model(checkpoints / "stratagem-60m", ByteTokenizer())
    text_model(checkpoints / "stratagem-bpe", StratagemBPE.train(TEXT, 300), seed=1)
    images, captions = synthetic_shapes(120, 32, seed=5)
    shards = root / "images"
    save_shard(shards / "images-00000.pt", images, [[c] for c in captions], [{"id": i} for i in range(120)])
    return root, checkpoints, shards


def test_word_piece_image_prompt_matches_the_server():
    tokenizer = StratagemBPE.train(TEXT, 320)
    ids, mask, _ = encode_image_example(tokenizer, None, 4, 512)
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "text", "text": "Describe the picture."}]}]
    server_ids, server_mask, _ = encode_chat_prompt_with_images(messages, tokenizer, 4)
    assert ids.tolist() == server_ids and mask.tolist() == server_mask


def test_pictures_stay_on_the_letter_model_until_the_word_model_is_ready(training):
    root, checkpoints, _ = training
    history(root / "logs" / "sessions.jsonl", 500)
    plan = vision_plan.session_plan(checkpoints, root / "logs" / "sessions.jsonl", min_steps=1000)
    assert plan["reads"] == "letters" and plan["out"].endswith("vision-v1") and plan["made_snapshot"]
    assert (checkpoints / "vision-lm-snapshot" / "model.pt").read_bytes() == \
        (checkpoints / "stratagem-60m" / "model.pt").read_bytes()
    assert "500 of the 1,000" in plan["note"]
    assert not (checkpoints / "vision-lm-words").exists()


def test_move_copies_the_word_model_once_and_starts_from_the_letter_reader(training):
    root, checkpoints, shards = training
    sessions = root / "logs" / "sessions.jsonl"
    history(sessions, 10)
    letters = vision_plan.session_plan(checkpoints, sessions, min_steps=1000)
    vision_train.run(train_args(letters["snapshot"], letters["out"], shards))

    history(sessions, 1000)
    good = checkpoints / "stratagem-bpe-good"
    text_model(good, StratagemBPE.load(checkpoints / "stratagem-bpe" / "tokenizer.json"), seed=7)
    plan = vision_plan.session_plan(checkpoints, sessions, min_steps=1000)
    assert plan["reads"] == "word pieces" and plan["made_snapshot"] and plan["card_model"] == "pictures"
    assert plan["copied_from"] == str(good), "the last good copy is preferred"
    assert plan["init_vision"] == str(checkpoints / "vision-v1")
    report = vision_train.run(train_args(plan["snapshot"], plan["out"], shards, "--init-vision", plan["init_vision"]))
    assert report["reads"] == "word pieces" and report["heldout_loss_per_byte"] > 0

    # Later sessions resume; the copy is not made again and the letter run is kept.
    again = vision_plan.session_plan(checkpoints, sessions, min_steps=1000)
    assert not again["made_snapshot"] and again["init_vision"] is None
    assert (checkpoints / "vision-v1" / "vision.pt").is_file()
    assert vision_train.run(train_args(again["snapshot"], again["out"], shards, "--resume"))["step"] == 4


def test_warm_start_copies_encoder_weights_and_refuses_other_shapes(training):
    root, checkpoints, shards = training
    old = checkpoints / "vision-v1"
    vision_train.run(train_args(checkpoints / "stratagem-60m", old, shards))
    new = checkpoints / "vision-words"
    args = train_args(checkpoints / "stratagem-bpe", new, shards, "--init-vision", str(old), "--steps", "1",
                      "--learning-rate", "1e-12")
    vision_train.run(args)
    before = torch.load(old / "vision.pt", weights_only=True)["vision"]
    after = torch.load(new / "vision.pt", weights_only=True)["vision"]
    assert all(torch.allclose(before[k], after[k], atol=1e-6) for k in before)
    wider = train_args(checkpoints / "stratagem-bpe", checkpoints / "other", shards, "--init-vision", str(old),
                       "--vision-width", "8")
    with pytest.raises(ValueError, match="different picture encoder shape"):
        vision_train.run(wider)


def test_letter_reader_loss_per_letter_equals_its_loss_per_token(training):
    _, checkpoints, shards = training
    report = vision_train.run(train_args(checkpoints / "stratagem-60m", checkpoints / "vision-v1", shards))
    assert report["reads"] == "letters"
    assert report["heldout_loss_per_byte"] == pytest.approx(report["heldout_loss"], rel=1e-5)


def test_picture_card_compares_readers_and_the_app_follows_it(training):
    root, checkpoints, shards = training
    sessions = root / "logs" / "sessions.jsonl"
    assert vision_plan.choose_for_app(checkpoints)[0] is None
    history(sessions, 0)
    letters = vision_plan.session_plan(checkpoints, sessions, min_steps=1)
    vision_train.run(train_args(letters["snapshot"], letters["out"], shards))
    assert vision_plan.choose_for_app(checkpoints)[0] == checkpoints / "vision-v1"

    history(sessions, 5)
    words = vision_plan.session_plan(checkpoints, sessions, min_steps=1)
    vision_train.run(train_args(words["snapshot"], words["out"], shards, "--init-vision", words["init_vision"]))
    chosen, why = vision_plan.choose_for_app(checkpoints)
    assert chosen == checkpoints / "vision-v1" and "report card" in why

    markdown = picture_card.session_cards(root, checkpoints / "vision-words", "pictures", shards, device="cpu",
                                          step=2)
    rows = [json.loads(line) for line in (root / "logs" / "report-card.jsonl").read_text().splitlines()]
    assert [row["model"] for row in rows] == ["pictures", "pictures-letters"]
    assert rows[0]["card_sha256"] == rows[1]["card_sha256"] and rows[0]["total"] == 2  # 120 pictures -> 2 held out
    assert "picture reader (word pieces)" in markdown and "old picture reader (letters)" in markdown
    new, old = rows
    expect_words = new["right"] >= old["right"] and new["loss"] <= old["loss"]
    assert (vision_plan.choose_for_app(checkpoints)[0] == checkpoints / "vision-words") == expect_words

    # The next card doesn't score the letter reader again.
    picture_card.session_cards(root, checkpoints / "vision-words", "pictures", shards, device="cpu")
    rows = [json.loads(line) for line in (root / "logs" / "report-card.jsonl").read_text().splitlines()]
    assert [row["model"] for row in rows] == ["pictures", "pictures-letters", "pictures"]

    # A better word-piece card switches the app over; the letter reader is still kept.
    better = dict(rows[-1], right=old["right"], loss=old["loss"] - 0.1)
    with (root / "logs" / "report-card.jsonl").open("a") as stream:
        stream.write(json.dumps(better) + "\n")
    assert vision_plan.choose_for_app(checkpoints)[0] == checkpoints / "vision-words"
    vlm, _ = load_vlm(vision_plan.choose_for_app(checkpoints)[0], torch.device("cpu"))
    assert vlm.language_model.config.vocab_size == 300
    assert (checkpoints / "vision-v1" / "vision.pt").is_file()


def test_plan_command_line_prints_json(training, capsys):
    root, checkpoints, _ = training
    history(root / "logs" / "sessions.jsonl", 0)
    assert vision_plan.main(["session", "--checkpoints", str(checkpoints),
                             "--history", str(root / "logs" / "sessions.jsonl")]) == 0
    assert json.loads(capsys.readouterr().out)["reads"] == "letters"
    assert vision_plan.main(["app", "--checkpoints", str(checkpoints)]) == 0
    assert json.loads(capsys.readouterr().out)["vision_checkpoint"] is None


def test_server_auto_picks_the_picture_reader_and_never_fails_on_it(training):
    from stratagem_model.serve import load_vision

    root, checkpoints, shards = training
    chat = checkpoints / "stratagem-chat"
    cpu = torch.device("cpu")
    assert load_vision(None, chat, cpu) == (None, "Pictures: off")
    vision, line = load_vision("auto", chat, cpu)
    assert vision is None and "no picture model" in line
    history(root / "logs" / "sessions.jsonl", 0)
    plan = vision_plan.session_plan(checkpoints, root / "logs" / "sessions.jsonl", min_steps=1000)
    vision_train.run(train_args(plan["snapshot"], plan["out"], shards))
    vision, line = load_vision("auto", chat, cpu)
    assert vision is not None and "letter picture reader" in line and "vision-v1" in line
    # A broken picture model only turns pictures off with auto...
    (checkpoints / "vision-v1" / "vision.pt").write_bytes(b"broken")
    vision, line = load_vision("auto", chat, cpu)
    assert vision is None and line.startswith("Pictures: off (could not load")
    # ...but a folder named by hand that can't be loaded is an error.
    with pytest.raises(Exception):  # noqa: B017 - torch's error type for a broken file differs by version
        load_vision(str(checkpoints / "vision-v1"), chat, cpu)
