import json
import threading
import urllib.error
import urllib.request
import pytest
import torch
from http.server import ThreadingHTTPServer
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.serve import encode_chat_prompt, generate_completion, make_handler
from stratagem_model.tokenizer import ByteTokenizer

def test_chat_prompt_uses_sft_role_serialization():
    tokenizer = ByteTokenizer()
    ids = encode_chat_prompt([{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}],tokenizer)
    text = tokenizer.decode(ids)
    assert text.startswith("\n<system>\nBe concise.")
    assert "\n<user>\nHello" in text
    assert text.endswith("\n<assistant>\n")

@pytest.mark.parametrize("messages",[[],[{"role":"alien","content":"x"}],[{"role":"user","content":""}]])
def test_chat_prompt_rejects_invalid_messages(messages):
    with pytest.raises(ValueError):
        encode_chat_prompt(messages,ByteTokenizer())

def test_generate_completion_returns_text_and_token_counts():
    torch.manual_seed(7)
    model = StratagemLM(ModelConfig(vocab_size=259,context_length=32,d_model=16,n_heads=2,n_layers=1))
    text,prompt_tokens,completion_tokens = generate_completion(
        model,ByteTokenizer(),[{"role":"user","content":"Hi"}],max_tokens=3,temperature=0.8)
    assert isinstance(text,str) and prompt_tokens > 0 and 0 <= completion_tokens <= 3
    deterministic, _, _ = generate_completion(model,ByteTokenizer(),[{"role":"user","content":"Hi"}],max_tokens=2,temperature=0)
    assert isinstance(deterministic,str)

def test_http_server_health_models_auth_and_completion():
    torch.manual_seed(8)
    model = StratagemLM(ModelConfig(vocab_size=259,context_length=64,d_model=16,n_heads=2,n_layers=1))
    server = ThreadingHTTPServer(("127.0.0.1",0),make_handler(model,ByteTokenizer(),threading.Lock(),"test-secret"))
    server.daemon_threads = True
    server.block_on_close = False
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        def get(path):
            request = urllib.request.Request(base+path,headers={"Authorization":"Bearer test-secret"})
            with urllib.request.urlopen(request) as response:
                return json.load(response)
        health = get("/health")
        assert health["status"] == "ok" and health["context_length"] == 64
        assert get("/v1/models")["data"][0]["id"] == "stratagem-native"
        assert get("/api/version")["version"] == "0.1.0"
        assert get("/api/tags")["models"][0]["name"] == "stratagem-native"
        data = json.dumps({"model":"stratagem-native","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":False}).encode()
        request = urllib.request.Request(base+"/v1/chat/completions",data=data,headers={"Content-Type":"application/json"},method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 401
        error.value.close()
        request.add_header("Authorization","Bearer test-secret")
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["usage"]["prompt_tokens"] > 0
        show = urllib.request.Request(base+"/api/show",data=json.dumps({"name":"stratagem-native"}).encode(),
                                      headers={"Content-Type":"application/json","Authorization":"Bearer test-secret"},method="POST")
        with urllib.request.urlopen(show) as response:
            assert json.load(response)["model_info"]["stratagem.context_length"] == 64
        stream_request = urllib.request.Request(base+"/v1/chat/completions",
            data=json.dumps({"model":"stratagem-native","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":True}).encode(),
            headers={"Content-Type":"application/json","Authorization":"Bearer test-secret"},method="POST")
        with urllib.request.urlopen(stream_request,timeout=5) as response:
            stream_body = response.read().decode()
        assert "chat.completion.chunk" in stream_body and "data: [DONE]" in stream_body
        assert "\n\n" in stream_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)



def test_load_model_reads_native_checkpoint(tmp_path):
    torch.manual_seed(9)
    config = ModelConfig(vocab_size=259,context_length=32,d_model=16,n_heads=2,n_layers=1)
    model = StratagemLM(config)
    config.save(tmp_path / "config.json")
    ByteTokenizer().save(tmp_path / "tokenizer.json")
    torch.save({"model":model.state_dict()},tmp_path / "model.pt")
    from stratagem_model.serve import load_model
    loaded, tokenizer, device = load_model(tmp_path,"cpu")
    assert loaded.config == config
    assert tokenizer.vocab_size == 259
    assert device.type == "cpu"


def test_http_stream_flushes_content_before_generation_finishes(monkeypatch):
    import stratagem_model.serve as serve

    first_chunk_sent = threading.Event()
    allow_generation_to_finish = threading.Event()

    def controlled_generation(model, tokenizer, messages, *, max_tokens=128, temperature=0.8, on_token=None, **_):
        on_token("first")
        first_chunk_sent.set()
        assert allow_generation_to_finish.wait(timeout=3)
        on_token("second")
        return "firstsecond", 1, 2

    monkeypatch.setattr(serve, "generate_completion", controlled_generation)
    model = StratagemLM(ModelConfig(vocab_size=259, context_length=64, d_model=16, n_heads=2, n_layers=1))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, ByteTokenizer(), threading.Lock(), ""))
    server.daemon_threads = True
    server.block_on_close = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
        data=json.dumps({
            "model": "stratagem-native",
            "messages": [{"role": "user", "content": "stream now"}],
            "stream": True,
            "max_tokens": 2,
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            assert first_chunk_sent.wait(timeout=1)
            role_line = response.readline().decode()
            assert '"role": "assistant"' in role_line
            assert response.readline().decode().strip() == ""
            content_line = response.readline().decode()
            assert '"content": "first"' in content_line
            assert response.readline().decode().strip() == ""
            # Generation is deliberately blocked until the client has received
            # the first content delta, proving the server does not buffer it.
            assert not allow_generation_to_finish.is_set()
            allow_generation_to_finish.set()
            remaining = response.read().decode()
        assert '"content": "second"' in remaining
        assert "data: [DONE]" in remaining
    finally:
        allow_generation_to_finish.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
