"""Top-p, top-k, penalties and stop words."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch

import stratagem_model.serve as serve
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.sampling import (SERVER_DEFAULTS, Sampling, StopFilter, adjust_logits, from_request,
                                      pick_next)
from stratagem_model.tokenizer import ByteTokenizer


def test_plain_settings_pick_exactly_as_before():
    logits = torch.randn(1, 50)
    assert int(pick_next(logits, [], [], Sampling(temperature=0))) == int(torch.argmax(logits))
    old = torch.Generator().manual_seed(7)
    new = torch.Generator().manual_seed(7)
    expected = torch.multinomial(torch.softmax(logits / 0.8, dim=-1), 1, generator=old)
    assert int(pick_next(logits, [5, 6], [6], Sampling(temperature=0.8), new)) == int(expected)


def test_repetition_penalty_lowers_seen_pieces_but_never_the_end_marker():
    logits = torch.tensor([2.0, 2.0, 2.0, 4.0, -1.0, 4.0])
    out = adjust_logits(logits, [2, 3, 4], [], Sampling(repetition_penalty=2.0))
    assert out[3] == 2.0 and out[4] == -2.0, "positive scores shrink, negative ones grow more negative"
    assert out[2] == 2.0, "ids 0-2 (pad, start, end) are never penalised"
    assert out[5] == 4.0, "unseen pieces are unchanged"


def test_frequency_and_presence_penalties_count_the_answer():
    logits = torch.zeros(10)
    out = adjust_logits(logits, [], [5, 5, 6], Sampling(frequency_penalty=0.5, presence_penalty=1.0))
    assert out[5] == pytest.approx(-2.0) and out[6] == pytest.approx(-1.5) and out[7] == 0


def test_top_k_and_top_p_keep_only_the_likeliest():
    logits = torch.tensor([[0.0, 3.0, 1.0, 2.9]])
    for _ in range(20):
        assert int(pick_next(logits, [], [], Sampling(temperature=1.5, top_k=1))) == 1
        assert int(pick_next(logits, [], [], Sampling(temperature=1.5, top_p=0.01))) == 1
        assert int(pick_next(logits, [], [], Sampling(temperature=1.0, top_k=2))) in {1, 3}


def test_request_settings_are_read_and_checked():
    assert from_request({}) == SERVER_DEFAULTS
    parsed = from_request({"temperature": 0, "top_p": 0.5, "top_k": 40, "rep_pen": 1.2, "stop": "\nUser:",
                           "frequency_penalty": 0.3, "presence_penalty": None})
    assert parsed == Sampling(temperature=0.0, top_p=0.5, top_k=40, repetition_penalty=1.2,
                              frequency_penalty=0.3, presence_penalty=0.0, stop=("\nUser:",))
    assert from_request({"stop": ["###", ""]}).stop == ("###",)
    for bad in ({"temperature": 3}, {"top_p": 0}, {"top_k": 2.5}, {"repetition_penalty": True},
                {"stop": [1]}, {"stop": ["x"] * 9}):
        with pytest.raises(ValueError):
            from_request(bad)


def test_stop_word_split_across_pieces_is_never_shown():
    shown: list[str] = []
    stops = StopFilter(("\nUser:",), shown.append)
    for piece in ["Hello", " there\n", "Us", "er: next"]:
        if stops.feed(piece):
            break
    assert "".join(shown) == "Hello there" and stops.text == "Hello there" and stops.stopped


def test_held_text_is_shown_when_no_stop_word_comes():
    shown: list[str] = []
    stops = StopFilter(("END",), shown.append)
    assert not stops.feed("almost EN")
    assert "".join(shown) == "almost ", "the possible start of a stop word waits"
    assert stops.finish() == "almost EN" and "".join(shown) == "almost EN"


def _tiny_model() -> StratagemLM:
    torch.manual_seed(0)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))


def test_generation_stops_at_a_stop_word():
    model, messages = _tiny_model(), [{"role": "user", "content": "Hi"}]
    plain, _, _ = serve.generate_completion(model, ByteTokenizer(), messages, max_tokens=12, temperature=0)
    assert len(plain) >= 2
    stopped, _, _ = serve.generate_completion(model, ByteTokenizer(), messages, max_tokens=12,
                                              sampling=Sampling(temperature=0, stop=(plain[1],)))
    assert stopped == plain[: plain.index(plain[1])]


def _post(server, body):
    request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                     method="POST")
    return urllib.request.urlopen(request, timeout=5)


def test_http_passes_settings_through_and_rejects_bad_ones(monkeypatch):
    seen = {}

    def fake_generation(model, tokenizer, messages, *, max_tokens=128, sampling=None, **_):
        seen.update(max_tokens=max_tokens, sampling=sampling)
        return "ok", 1, 1

    monkeypatch.setattr(serve, "generate_completion", fake_generation)
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(_tiny_model(), ByteTokenizer(),
                                                                      threading.Lock(), ""))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        message = [{"role": "user", "content": "hi"}]
        with _post(server, {"messages": message, "max_tokens": 900, "top_p": 0.9, "stop": ["\n{{user}}:"]}) as reply:
            assert json.loads(reply.read())["choices"][0]["message"]["content"] == "ok"
        assert seen["max_tokens"] == 900
        assert seen["sampling"].top_p == 0.9 and seen["sampling"].stop == ("\n{{user}}:",)
        assert seen["sampling"].repetition_penalty == SERVER_DEFAULTS.repetition_penalty
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(server, {"messages": message, "top_p": 2})
        assert error.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(server, {"messages": message, "max_tokens": 5000})
        assert error.value.code == 400
    finally:
        server.shutdown()
