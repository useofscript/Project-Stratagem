# Native Stratagem inference server

This experimental server loads a checkpoint produced by Stratagem's own
training/SFT pipeline and exposes an OpenAI-compatible local chat endpoint.
It does not use Ollama or third-party model weights.

## Start

From the repository's model directory:

    python -m pip install -e ".[dev]"
    stratagem-serve --checkpoint .\checkpoints\stratagem-sft --host 127.0.0.1 --port 11436

The checkpoint directory must contain model.pt, config.json, and tokenizer.json.
CUDA is selected automatically when PyTorch detects it; use --device cpu or
--device cuda to override this.

## API

- GET /health: readiness and compute device.
- GET /v1/models: OpenAI-compatible model list.
- POST /v1/chat/completions: OpenAI-style messages, model, max_tokens (1-512),
  temperature (>0 to 2), and stream.
- GET /api/version, GET /api/tags, POST /api/show: small Ollama-compatible
  discovery endpoints so the existing Stratagem bridge can inspect the native
  model and its context length.

Both non-streaming JSON and Server-Sent Events are supported. For stream=true,
the server currently computes the full completion first and then emits a
valid SSE response. This is buffered SSE, not token-by-token streaming.

## Use with the existing bridge

Set OLLAMA_URL to http://127.0.0.1:11436 and STRATAGEM_FAST_MODE=true in the
bridge environment. Fast mode skips the Ollama-native optimizer, while the
compatibility endpoints allow bridge health, model discovery, and target
request forwarding to work with the native service. The model ID is
stratagem-native. Do not expect the optimizer model configured for Ollama to
run on this native checkpoint.

## Security

For non-loopback binding, set STRATAGEM_API_KEY before starting the server.
Clients must send Authorization: Bearer <key>. The key protects health,
model discovery, and chat routes. Keep loopback binding unless remote access
is explicitly required and protected.

## Limitations

The model still needs substantial pretraining and supervised fine-tuning.
Exposing an API does not make an untrained checkpoint capable. The server has
a request-local key/value (KV) cache for incremental decoding, avoiding
repeated computation of the prompt and prior generated tokens. When the
absolute-position context window fills, it falls back to the existing
sliding-window recomputation behavior. It still has no batching, quantization,
speculative decoding, or tool-call execution; requests are serialized to limit
concurrent GPU memory pressure.

## Tools

Send an OpenAI-style `tools` array with a chat request to let Stratagem ask
for a tool. The server adds a short list of the tools to the system message
(`chat_format.render_tools`) and ends the prompt with `\n<assistant`, so the
model chooses between `>\n` (an answer) and `_tool_call>\n` plus one line of
JSON (a tool call). A tool call comes back as `message.tool_calls`
(`finish_reason: "tool_calls"`), or as one `tool_calls` delta when streaming;
it is never streamed as text. A call to a tool that wasn't offered comes back
as text and runs nothing. The server never runs tools itself: the host runs
them, under the user's permissions, and sends the result back as a `tool`
message. Pictures and tools can't be combined yet.
