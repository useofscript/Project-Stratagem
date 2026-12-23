"""Local OpenAI-compatible inference server for native Stratagem checkpoints."""
from __future__ import annotations
import argparse, codecs, json, os, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import torch
from .config import ModelConfig
from .model import StratagemLM
from .inference import forward_with_cache
from .tokenizer_loader import load_tokenizer
from .file_input import FileInputError, decode_data_url, read_file_bytes

MODEL_ID = "stratagem-native"
MAX_REQUEST_BYTES = 24 * 1024 * 1024
MAX_FILES_PER_REQUEST = 16

def message_text(content: Any) -> tuple[str, int]:
    """Flatten OpenAI-style message content into text. Returns (text, files read).

    Accepts a plain string, or a list of parts: ``{"type":"text"}`` and
    ``{"type":"file","file":{"filename":...,"file_data":"data:...;base64,..."}}``.
    Text files, code and PDFs become tagged ``<file>`` blocks. Images are
    refused until a checkpoint with a trained vision encoder is loaded.
    """
    if isinstance(content, str):
        return content, 0
    if not isinstance(content, list) or not content:
        raise ValueError("content must be a string or a non-empty array of parts")
    pieces: list[str] = []
    files = 0
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            raise ValueError(f"content part {index} must be an object")
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError(f"content part {index} text must be a string")
            pieces.append(text)
        elif kind == "file":
            details = part.get("file")
            if not isinstance(details, dict):
                raise ValueError(f"content part {index} file must be an object")
            files += 1
            if files > MAX_FILES_PER_REQUEST:
                raise ValueError(f"at most {MAX_FILES_PER_REQUEST} files per request")
            try:
                _, data = decode_data_url(details.get("file_data"))
                attachment = read_file_bytes(str(details.get("filename") or "file"), data)
            except FileInputError as exc:
                raise ValueError(f"content part {index}: {exc}") from exc
            if attachment.kind == "image":
                raise ValueError("this Stratagem checkpoint can't see images yet")
            pieces.append(attachment.as_prompt_text())
        elif kind in {"image_url", "input_image", "image"}:
            raise ValueError("this Stratagem checkpoint can't see images yet")
        else:
            raise ValueError(f"content part {index} has an unsupported type")
    return "\n".join(pieces), files

def encode_chat_prompt(messages: list[dict[str, Any]], tokenizer: Any) -> list[int]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    ids = [tokenizer.bos_id]
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        role, content = message.get("role"), message.get("content")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"message {index} has an unsupported role")
        content, _ = message_text(content)
        if not content.strip():
            raise ValueError(f"message {index} content must not be empty")
        ids.extend(tokenizer.encode(f"\n<{role}>\n"))
        ids.extend(tokenizer.encode(content))
        ids.append(tokenizer.eos_id)
    ids.extend(tokenizer.encode("\n<assistant>\n"))
    return ids

@torch.inference_mode()
def generate_completion(model: StratagemLM, tokenizer: Any, messages: list[dict[str, Any]],
                        *, max_tokens: int = 128, temperature: float = 0.8, on_token=None) -> tuple[str, int, int]:
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 512:
        raise ValueError("max_tokens must be an integer from 1 to 512")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    input_ids = encode_chat_prompt(messages, tokenizer)[-model.config.context_length:]
    prompt_tokens = len(input_ids)
    tokens = torch.tensor([input_ids], dtype=torch.long, device=next(model.parameters()).device)
    generated: list[int] = []
    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    was_training = model.training
    model.eval()
    try:
        logits, cache = forward_with_cache(model, tokens)
        for step in range(max_tokens):
            next_logits = logits[:, -1, :]
            next_id = (torch.argmax(next_logits, dim=-1, keepdim=True) if temperature == 0
                       else torch.multinomial(torch.softmax(next_logits / float(temperature), dim=-1), 1))
            token_id = int(next_id.item())
            if token_id == tokenizer.eos_id:
                break
            generated.append(token_id)
            if on_token is not None:
                if hasattr(tokenizer, "token_bytes"):
                    raw_token = (tokenizer.token_bytes[token_id - 3]
                                 if 3 <= token_id < tokenizer.vocab_size else b"")
                else:
                    raw_token = bytes([token_id - 3]) if 3 <= token_id < tokenizer.vocab_size else b""
                delta = utf8_decoder.decode(raw_token, final=False)
                if delta:
                    on_token(delta)
            tokens = torch.cat((tokens, next_id), dim=1)
            if step + 1 < max_tokens:
                cache_length = cache[0][0].size(-2) if cache is not None else model.config.context_length
                if cache is not None and cache_length < model.config.context_length:
                    logits, cache = forward_with_cache(model, next_id, cache)
                else:
                    # Once the absolute-position context is full, preserve the
                    # model's existing sliding-window behavior via full prefill.
                    logits, _ = model(tokens[:, -model.config.context_length:])
                    cache = None
    finally:
        try:
            if on_token is not None:
                tail = utf8_decoder.decode(b"", final=True)
                if tail:
                    on_token(tail)
        finally:
            model.train(was_training)
    return tokenizer.decode(generated), prompt_tokens, len(generated)

def load_model(checkpoint: str | Path, device_name: str = "auto"):
    directory = Path(checkpoint)
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu") if device_name == "auto" else torch.device(device_name)
    config = ModelConfig.load(directory / "config.json")
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary does not match model configuration")
    state = torch.load(directory / "model.pt", map_location=device, weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError("checkpoint does not contain a valid model state")
    model = StratagemLM(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, tokenizer, device

def make_handler(model: StratagemLM, tokenizer: Any, model_lock: threading.Lock, api_key: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "StratagemNative/0.1"
        def log_message(self, fmt: str, *args: Any) -> None:
            print("[StratagemNative] " + (fmt % args))
        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        def _authorized(self) -> bool:
            return not api_key or self.headers.get("Authorization", "") == "Bearer " + api_key
        def do_GET(self) -> None:
            if not self._authorized():
                self._json(401, {"error":{"message":"Unauthorized","type":"authentication_error"}})
                return
            path = urlparse(self.path).path
            if path == "/health":
                self._json(200, {"status":"ok","model":MODEL_ID,"device":str(next(model.parameters()).device)})
            elif path == "/api/version":
                self._json(200, {"version":"0.1.0"})
            elif path in {"/v1/models", "/api/tags"}:
                model_record = {"id":MODEL_ID,"name":MODEL_ID,"model":MODEL_ID,"object":"model","created":0,"owned_by":"project-stratagem"}
                if path == "/api/tags":
                    self._json(200, {"models":[{"name":MODEL_ID,"model":MODEL_ID,"modified_at":"1970-01-01T00:00:00Z","size":0,"details":{"family":"stratagem","parameter_size":"experimental"}}]})
                else:
                    self._json(200, {"object":"list","data":[model_record]})
            else:
                self._json(404, {"error":{"message":"Not found","type":"not_found"}})
        def do_POST(self) -> None:
            if not self._authorized():
                self._json(401, {"error":{"message":"Unauthorized","type":"authentication_error"}})
                return
            path = urlparse(self.path).path
            if path == "/api/show":
                try:
                    length = int(self.headers.get("Content-Length","0"))
                    payload = json.loads(self.rfile.read(length)) if 0 < length <= 16384 else {}
                    if not isinstance(payload, dict):
                        raise ValueError("request body must be a JSON object")
                    if payload.get("name") != MODEL_ID and payload.get("model") != MODEL_ID:
                        self._json(404, {"error":{"message":"Unknown model","type":"model_not_found"}})
                        return
                    self._json(200, {"modelfile":"FROM stratagem-native","details":{"family":"stratagem"},"model_info":{"general.architecture":"stratagem","stratagem.context_length":model.config.context_length}})
                except (ValueError, TypeError, json.JSONDecodeError):
                    self._json(400, {"error":{"message":"Invalid model details request","type":"invalid_request_error"}})
                return
            if path != "/v1/chat/completions":
                self._json(404, {"error":{"message":"Not found","type":"not_found"}})
                return
            try:
                length = int(self.headers.get("Content-Length","0"))
                if length < 1 or length > MAX_REQUEST_BYTES:
                    raise ValueError("request body must be between 1 byte and 24 MiB")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                stream = payload.get("stream", False)
                if not isinstance(stream, bool):
                    raise ValueError("stream must be a boolean")
                if payload.get("model", MODEL_ID) != MODEL_ID:
                    self._json(404, {"error":{"message":"Unknown model","type":"model_not_found"}})
                    return
                completion_id = "chatcmpl-" + uuid.uuid4().hex
                created = int(time.time())
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type","text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control","no-cache")
                    self.send_header("X-Accel-Buffering","no")
                    self.send_header("Connection","close")
                    self.close_connection = True
                    self.end_headers()
                    def send_chunk(delta: dict[str, Any]) -> None:
                        chunk = {"id":completion_id,"object":"chat.completion.chunk","created":created,"model":MODEL_ID,
                                 "choices":[{"index":0,"delta":delta,"finish_reason":None}]}
                        self.wfile.write(("data: "+json.dumps(chunk,ensure_ascii=False)+"\n\n").encode("utf-8"))
                        self.wfile.flush()
                    send_chunk({"role":"assistant"})
                    try:
                        with model_lock:
                            generate_completion(model, tokenizer, payload.get("messages"),
                                max_tokens=payload.get("max_tokens",128), temperature=payload.get("temperature",0.8),
                                on_token=lambda text: send_chunk({"content":text}))
                        finish = {"id":completion_id,"object":"chat.completion.chunk","created":created,"model":MODEL_ID,
                                  "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
                        self.wfile.write(("data: "+json.dumps(finish)+"\n\n").encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception as exc:
                        print("[StratagemNative] streaming inference failed: "+type(exc).__name__)
                else:
                    with model_lock:
                        content, prompt_tokens, completion_tokens = generate_completion(
                            model, tokenizer, payload.get("messages"),
                            max_tokens=payload.get("max_tokens",128), temperature=payload.get("temperature",0.8))
                    self._json(200, {
                        "id":completion_id,"object":"chat.completion","created":created,"model":MODEL_ID,
                        "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,
                                 "total_tokens":prompt_tokens+completion_tokens}})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._json(400, {"error":{"message":str(exc),"type":"invalid_request_error"}})
            except Exception as exc:
                print("[StratagemNative] inference failed: "+type(exc).__name__)
                self._json(500, {"error":{"message":"Native inference failed","type":"server_error"}})
    return Handler

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default=os.environ.get("STRATAGEM_HOST","127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("STRATAGEM_PORT","11436")))
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    api_key = os.environ.get("STRATAGEM_API_KEY","")
    if args.host not in {"127.0.0.1","localhost","::1"} and not api_key:
        parser.error("STRATAGEM_API_KEY is required when binding beyond loopback")
    model, tokenizer, device = load_model(args.checkpoint,args.device)
    server = ThreadingHTTPServer((args.host,args.port),make_handler(model,tokenizer,threading.Lock(),api_key))
    print(f"Stratagem native inference ready at http://{args.host}:{args.port} on {device}")
    print("API: POST /v1/chat/completions; model id: "+MODEL_ID)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Stratagem native inference.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
