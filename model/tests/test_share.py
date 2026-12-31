"""The share address for other apps (roleplay front ends, sites)."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import stratagem_model.serve as serve
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.share import (ShareOptions, cors_headers, is_home_network, key_ok, normalize_messages,
                                  parse_origins)
from stratagem_model.tokenizer import ByteTokenizer

KEY = "sk-stratagem-test-key-0123456789"


def test_key_is_required_and_compared_exactly():
    assert key_ok({"Authorization": f"Bearer {KEY}"}, KEY)
    assert key_ok({"Authorization": f"bearer {KEY}"}, KEY)
    assert key_ok({"X-API-Key": KEY}, KEY)
    assert not key_ok({}, KEY)
    assert not key_ok({"Authorization": "Bearer "}, KEY)
    assert not key_ok({"Authorization": f"Bearer {KEY}x"}, KEY)
    with pytest.raises(ValueError):
        ShareOptions("short")


def test_browser_sites_get_cors_headers_only_when_allowed():
    assert cors_headers("https://any.site", ("*",))["Access-Control-Allow-Origin"] == "*"
    allowed = parse_origins("https://chat.example.com/, https://other.example")
    assert allowed == ("https://chat.example.com", "https://other.example")
    named = cors_headers("https://chat.example.com", allowed)
    assert named["Access-Control-Allow-Origin"] == "https://chat.example.com" and named["Vary"] == "Origin"
    assert cors_headers("https://evil.example", allowed) == {}
    assert "Authorization" in named["Access-Control-Allow-Headers"]
    assert parse_origins("") == ("*",)


def test_roleplay_messages_are_tidied():
    messages = [
        {"role": "developer", "content": "You are Mira, a ship's navigator."},
        {"role": "user", "name": "Sam", "content": "Where are we?"},
        {"role": "assistant", "name": "Mira", "content": "Mira: Near the reef."},
        {"role": "assistant", "content": ""},
    ]
    assert normalize_messages(messages) == [
        {"role": "system", "content": "You are Mira, a ship's navigator."},
        {"role": "user", "content": "Sam: Where are we?"},
        {"role": "assistant", "content": "Mira: Near the reef."},
    ]
    assert normalize_messages("not a list") == "not a list"


@pytest.fixture
def share_server(monkeypatch):
    seen = {}

    def fake_generation(model, tokenizer, messages, *, max_tokens=128, sampling=None, on_token=None, **_):
        seen["messages"] = messages
        if on_token:
            on_token("Aye.")
        return "Aye.", 3, 1

    monkeypatch.setattr(serve, "generate_completion", fake_generation)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(
        model, ByteTokenizer(), threading.Lock(), "", None, ShareOptions(KEY)))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()


def _request(url, method="GET", body=None, key=KEY, origin="https://rp.example"):
    headers = {"Content-Type": "application/json", "Origin": origin}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=5)


def test_share_address_needs_the_key(share_server):
    base, _ = share_server
    for key in (None, "wrong-key-but-long-enough-0000"):
        with pytest.raises(urllib.error.HTTPError) as error:
            _request(base + "/v1/models", key=key)
        assert error.value.code == 401
        assert error.value.headers["Access-Control-Allow-Origin"] == "*", "the browser can read the 401"
    with _request(base + "/v1/models") as reply:
        assert json.loads(reply.read())["data"][0]["id"] == serve.MODEL_ID


def test_browser_preflight_is_answered_without_a_key(share_server):
    base, _ = share_server
    with _request(base + "/v1/chat/completions", method="OPTIONS", key=None) as reply:
        assert reply.status == 204
        assert "POST" in reply.headers["Access-Control-Allow-Methods"]
        assert reply.headers["Access-Control-Allow-Private-Network"] is None
    request = urllib.request.Request(base + "/v1/chat/completions", method="OPTIONS", headers={
        "Origin": "https://rp.example", "Access-Control-Request-Private-Network": "true"})
    with urllib.request.urlopen(request, timeout=5) as reply:
        assert reply.headers["Access-Control-Allow-Private-Network"] == "true"


def test_any_model_name_and_roleplay_messages_work(share_server):
    base, seen = share_server
    body = {"model": "gpt-3.5-turbo", "messages": [
        {"role": "system", "content": "You are Mira."},
        {"role": "user", "name": "Sam", "content": "Ready?"},
        {"role": "assistant", "content": ""}]}
    with _request(base + "/v1/chat/completions", "POST", body) as reply:
        answer = json.loads(reply.read())
        assert reply.headers["Access-Control-Allow-Origin"] == "*"
    assert answer["choices"][0]["message"]["content"] == "Aye."
    assert seen["messages"] == [{"role": "system", "content": "You are Mira."},
                                {"role": "user", "content": "Sam: Ready?"}]
    with _request(base + "/v1/chat/completions", "POST", {**body, "stream": True}) as reply:
        text = reply.read().decode()
    assert '"content": "Aye."' in text and text.rstrip().endswith("data: [DONE]")


def test_app_address_still_checks_the_model_name():
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(model, ByteTokenizer(), threading.Lock(), ""))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(urllib.error.HTTPError) as error:
            _request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions", "POST",
                     {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hi"}]}, key=None)
        assert error.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as error:
            _request(f"http://127.0.0.1:{server.server_port}/v1/models", method="OPTIONS", key=None)
        assert error.value.code == 404
    finally:
        server.shutdown()


def test_home_network_addresses():
    for address in ("127.0.0.1", "::1", "192.168.1.20", "10.0.0.7", "172.16.4.2", "172.31.255.1",
                    "169.254.10.1", "fe80::1%eth0", "fd12:3456::1", "::ffff:192.168.0.9"):
        assert is_home_network(address), address
    for address in ("8.8.8.8", "172.32.0.1", "100.64.0.1", "2001:4860::8888", "::ffff:1.1.1.1", "nonsense", ""):
        assert not is_home_network(address), address


def _lan_server(monkeypatch, home: bool):
    monkeypatch.setattr(serve, "is_home_network", lambda address: home)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(
        model, ByteTokenizer(), threading.Lock(), "", None, ShareOptions(KEY, lan_only=True)))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_lan_only_refuses_devices_outside_the_home_network(monkeypatch):
    server = _lan_server(monkeypatch, home=False)
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        for method in ("GET", "OPTIONS"):
            with pytest.raises(urllib.error.HTTPError) as error:
                _request(base + "/v1/models", method=method)
            assert error.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as error:
            _request(base + "/v1/chat/completions", method="POST",
                     body={"messages": [{"role": "user", "content": "hi"}]})
        assert error.value.code == 403
    finally:
        server.shutdown()


def test_lan_only_still_answers_home_devices_with_the_key(monkeypatch):
    server = _lan_server(monkeypatch, home=True)
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        with _request(base + "/v1/models") as reply:
            assert reply.status == 200
        with pytest.raises(urllib.error.HTTPError) as error:
            _request(base + "/v1/models", key=None)
        assert error.value.code == 401
    finally:
        server.shutdown()
