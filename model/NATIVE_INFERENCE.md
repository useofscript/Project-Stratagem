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
- POST /v1/chat/completions: OpenAI-style messages, model, max_tokens
  (1-2048), stream, and the sampling settings below.
- GET /api/version, GET /api/tags, POST /api/show: small Ollama-compatible
  discovery endpoints so the existing Stratagem bridge can inspect the native
  model and its context length.

### Sampling settings

All optional. A request that leaves one out gets the server default, which is
tuned to stop the small model looping (`sampling.SERVER_DEFAULTS`).

| Setting | Range | Server default | What it does |
| --- | --- | --- | --- |
| `temperature` | 0 to 2 | 0.8 | How adventurous the picks are; 0 always takes the likeliest piece |
| `top_p` | 0.01 to 1 | 0.95 | Only pick from the likeliest pieces that add up to this share |
| `top_k` | 0 to 1000 | 0 (off) | Only pick from this many likeliest pieces |
| `repetition_penalty` (also `rep_pen`, `repeat_penalty`) | 1 to 2 | 1.1 | Makes pieces already in the last 512 less likely (never the end marker) |
| `frequency_penalty` | -2 to 2 | 0 | OpenAI's: lower a piece by this much for each time it is in the answer |
| `presence_penalty` | -2 to 2 | 0 | OpenAI's: lower a piece by this much once it is in the answer |
| `stop` | string or up to 8 strings | none | The answer ends before the first of these, which is never sent |

The report card and the chat session's sample answers call the generator
with plain temperature, so their scores stay comparable with earlier ones.

Both non-streaming JSON and Server-Sent Events are supported. With
stream=true each piece of the answer is sent as soon as it is written.

## Speed and memory

- Each request sets aside one key/value memory block for the whole window
  (`inference.KVCache`), so every new token costs one small step and nothing
  is copied again as the answer grows. For the 71M word-piece model (12
  layers, 640 wide, 2048 window) that block is about 60 MB in bf16.
- A chat that is too long for the window first gets shorter file excerpts,
  then loses its oldest turns (system notes and the newest question stay) so
  a quarter of the window, or max_tokens if smaller, is free for the answer.
- If an answer still fills the window, the newest three quarters are read
  again once and generation carries on cheaply, instead of re-reading the
  whole window for every token.
- `--precision auto` (the default) runs in bfloat16 on GPUs that support it
  (float16 on older ones) and float32 on the CPU. If the GPU can't load the
  model, the server says so and answers on the CPU. A short warm-up at start
  means the first answer doesn't pay GPU set-up costs. Other tools that load
  checkpoints (evaluation, report card) still use float32.
- On the CPU, `--threads auto` (the default, or `STRATAGEM_THREADS`) times a
  few thread counts at start-up (1, 2, 4, 8... up to 32, within any CPU limit
  from systemd or Docker) and keeps the fastest, preferring fewer when it's
  within 5%. Big servers answer one word at a time faster with fewer threads
  than PyTorch picks by itself. `--threads 16` sets it by hand. `/health`
  shows the count. `python -m stratagem_model.cpu_threads [--checkpoint DIR]`
  prints words per second for each count, normal and 8-bit; CI adds that
  table for its own cloud machine.
- `stratagem-speed-test` times a short chat, a long chat and a full window
  (time to first word, words per second). CI runs it on a small practice
  model with the real 2048 window and adds the table to the job summary. On
  the PC: `stratagem-speed-test --checkpoint <folder>`.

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
a request-local key/value (KV) cache for incremental decoding (see Speed and
memory) and a checked 8-bit copy on the CPU. It still has no batching or
speculative decoding, and runs no tools itself (the app does); requests are
answered one at a time.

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
