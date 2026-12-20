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

def test_http_server_health_models_auth_and_completion():
    torch.manual_seed(8)
    model = StratagemLM(ModelConfig(vocab_size=259,context_length=64,d_model=16,n_heads=2,n_layers=1))
    server = ThreadingHTTPServer(("127.0.0.1",0),make_handler(model,ByteTokenizer(),threading.Lock(),"test-secret"))
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base+"/health") as response:
            assert json.load(response)["status"] == "ok"
        with urllib.request.urlopen(base+"/v1/models") as response:
            assert json.load(response)["data"][0]["id"] == "stratagem-native"
        data = json.dumps({"model":"stratagem-native","messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":False}).encode()
        request = urllib.request.Request(base+"/v1/chat/completions",data=data,headers={"Content-Type":"application/json"},method="POST")
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request)
        assert error.value.code == 401
        request.add_header("Authorization","Bearer test-secret")
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["usage"]["prompt_tokens"] > 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
