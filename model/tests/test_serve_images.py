import base64
import io
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch

from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.serve import (
    encode_chat_prompt_with_images,
    generate_completion,
    make_handler,
    messages_have_images,
)
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.vision import StratagemVLM, VisionConfig
from stratagem_model.vision_data import encode_image_example

Image = pytest.importorskip("PIL.Image")


def png_url(colour=(200, 30, 30)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20), colour).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def tiny_vlm():
    torch.manual_seed(3)
    lm = StratagemLM(ModelConfig(vocab_size=259, context_length=160, d_model=32, n_heads=2, n_layers=1))
    config = VisionConfig(image_size=32, patch_size=8, d_model=24, n_heads=2, n_layers=1, lm_width=32)
    return StratagemVLM(lm, config)


def picture_message(text="Describe the picture.", url=None):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url or png_url()}},
                                         {"type": "text", "text": text}]}]


def test_picture_prompt_matches_the_training_layout():
    tokenizer = ByteTokenizer()
    ids, mask, images = encode_chat_prompt_with_images(picture_message(), tokenizer, 16)
    trained_ids, trained_mask, _ = encode_image_example(tokenizer, None, 16, 160)
    assert ids == trained_ids.tolist() and mask == trained_mask.tolist()
    assert len(images) == 1 and images[0].startswith(b"\x89PNG")


def test_files_with_picture_signatures_count_as_pictures():
    data = base64.b64decode(png_url().split(",", 1)[1])
    part = {"type": "file", "file": {"filename": "cat.png",
                                     "file_data": "data:image/png;base64," + base64.b64encode(data).decode()}}
    messages = [{"role": "user", "content": [part, {"type": "text", "text": "What is this?"}]}]
    assert messages_have_images(messages)
    assert not messages_have_images([{"role": "user", "content": "hi"}])


def test_remote_picture_addresses_are_never_fetched():
    with pytest.raises(ValueError, match="data URLs"):
        encode_chat_prompt_with_images(picture_message(url="https://example.com/cat.png"), ByteTokenizer(), 16)


def test_too_many_pictures_or_too_long_is_refused():
    tokenizer = ByteTokenizer()
    many = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png_url()}}] * 7}]
    with pytest.raises(ValueError, match="at most 6"):
        encode_chat_prompt_with_images(many, tokenizer, 16)
    vlm = tiny_vlm()
    with pytest.raises(ValueError, match="longer than"):
        generate_completion(vlm.language_model, tokenizer, picture_message("x" * 200), max_tokens=2,
                            vision=(vlm, tokenizer))


def test_pictures_without_vision_are_refused_and_with_vision_answered():
    vlm = tiny_vlm()
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError, match="can't see images yet"):
        generate_completion(vlm.language_model, tokenizer, picture_message(), max_tokens=2)
    streamed = []
    text, prompt_tokens, completion_tokens = generate_completion(
        vlm.language_model, tokenizer, picture_message(), max_tokens=4, temperature=0,
        vision=(vlm, tokenizer), on_token=streamed.append)
    assert isinstance(text, str) and prompt_tokens > 16 and 0 <= completion_tokens <= 4
    assert "".join(streamed) == text


def test_http_server_answers_a_picture():
    vlm = tiny_vlm()
    tokenizer = ByteTokenizer()
    server = ThreadingHTTPServer(("127.0.0.1", 0),
                                 make_handler(vlm.language_model, tokenizer, threading.Lock(), "", (vlm, tokenizer)))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = json.dumps({"model": "stratagem-native", "messages": picture_message(), "max_tokens": 3}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request) as response:
            payload = json.load(response)
        assert payload["choices"][0]["message"]["role"] == "assistant"
    finally:
        server.shutdown()
        server.server_close()
