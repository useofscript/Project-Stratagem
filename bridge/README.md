# Stratagem Intelligence bridge

## Runtime configuration

All settings are optional environment variables. Defaults are shown below.

| Variable | Default | Purpose |
|---|---:|---|
| \`OLLAMA_URL\` | \`http://127.0.0.1:11434\` | Ollama origin. Keep Ollama bound to loopback unless deliberately using a protected remote host. |
| \`BRIDGE_PORT\` | \`11435\` | Local bridge port. |
| \`BRIDGE_TOKEN\` | required | Shared secret for all bridge endpoints, including health and runtime configuration. |
| \`STRATAGEM_OPTIMIZE\` | \`true\` | Enable local prompt analysis. |
| \`STRATAGEM_OPTIMIZER_MODEL\` | \`qwen3.5:9b\` | Installed Ollama model used for prompt analysis. |
| \`STRATAGEM_PROFILE\` | \`auto\` | auto, roleplay, coding, creative, or general. |
| \`STRATAGEM_FAST_MODE\` | \`false\` | Skip optimizer inference. |
| \`STRATAGEM_MANAGE_CONTEXT\` | \`true\` | Apply bounded first-and-recent history selection to target requests. |
| \`STRATAGEM_COMPACT_ROLEPLAY_HISTORY\` | \`true\` | Replace repeated phrases in older roleplay turns with short aliases and a compact vocabulary legend when estimated savings justify it. System/developer instructions and the latest user turn are never rewritten. |
| \`STRATAGEM_TARGET_CONTEXT_TOKENS\` | \`8192\` | Target history-selection budget only; does not set Ollama's runtime context. \`OLLAMA_NUM_CTX\` is a legacy alias. |
| \`OPTIMIZER_NUM_CTX\` | \`8192\` | Native optimizer context option, clamped to its model's reported limit. |
| \`OLLAMA_KEEP_ALIVE\` | \`10m\` | Keep optimizer model resident between native analysis calls. |
| \`STRATAGEM_MAX_RECENT_MESSAGES\` | \`24\` | Recent user/assistant messages retained, in addition to system/developer instructions and the first user message. |
| \`STRATAGEM_MAX_CONTEXT_CHARS\` | \`24000\` | Maximum approximate character budget; also capped at roughly three characters per requested context token. |
| \`STRATAGEM_OPTIMIZER_TIMEOUT_MS\` | \`15000\` | Optimizer response timeout. |
| \`STRATAGEM_ASR_URL\` | unset | Local OpenAI-compatible transcription service; bridge calls \`/v1/audio/transcriptions\`. |
| \`STRATAGEM_ASR_TOKEN\` | unset | Optional bearer token for the local ASR service. |
| \`STRATAGEM_ASR_MODEL\` | \`whisper-1\` | Model name sent to the ASR service. |
| \`OLLAMA_REQUEST_TIMEOUT_MS\` | \`600000\` | Target request/stream timeout. |
| \`STRATAGEM_CONTENT_ADAPTER\` | \`none\` | \`html\` strips HTML markup from text message parts. Disabled by default to avoid damaging character cards and Markdown. |
| \`OLLAMA_THINKING_MODE\` | \`default\` | Maps to \`reasoning_effort\` (\`high\` or \`none\`) for supported OpenAI-compatible models. |
| \`TARGET_TEMPERATURE\` | \`0.8\` | Default target sampling temperature. |
| \`TARGET_TOP_P\` | \`0.9\` | Default target top-p. |
| \`OPTIMIZER_TEMPERATURE\` | \`0.1\` | Optimizer sampling temperature. |
| \`OPTIMIZER_TOP_P\` | \`0.9\` | Optimizer top-p. |
| \`OPTIMIZER_TOP_K\` | \`40\` | Optimizer top-k. |
| \`OPTIMIZER_REPEAT_PENALTY\` | \`1.1\` | Optimizer repeat penalty. |
| \`BRIDGE_MAX_CONCURRENT_REQUESTS\` | \`8\` | Maximum concurrent requests. |
| \`BRIDGE_RATE_LIMIT_PER_MINUTE\` | \`120\` | Authenticated requests allowed per minute. |

The OpenAI-compatible target request fills only the supported \`temperature\` and \`top_p\` fields when the client omits them. Streaming defaults to true when omitted; an explicit client \`stream: false\` is respected. Target context length and keep-alive are not set per request through this endpoint. Configure the Ollama server with \`OLLAMA_CONTEXT_LENGTH\` or a Modelfile to change its runtime context. The optimizer uses native \`/api/chat\`, where \`OPTIMIZER_NUM_CTX\` and \`OLLAMA_KEEP_ALIVE\` are applied. Ollama's Node fetch implementation uses persistent connection pooling by default. The bridge forwards response chunks as they arrive and does not buffer the complete generation.

## Context policy

When context management is enabled (the default), the bridge preserves every system/developer message in its original position and the first user message, then retains the most recent configured messages. Assistant tool-call messages are retained with all corresponding tool results, including multi-tool calls. If the approximate character budget is exceeded, it drops complete older messages before the newest turn; it never slices a message in half. The target-history budget is capped at roughly three characters per requested context token and is also used for optimizer analysis. This is a conservative character-based estimate, not a tokenizer. Set `STRATAGEM_MANAGE_CONTEXT=false` to forward the full target history.

For detected or explicitly selected roleplay requests, the optional compact-history tokenizer scans older retained text for repeated names and phrases. It replaces repeated exact phrases with short aliases and inserts a compact vocabulary legend so the target model can reconstruct their meaning. The latest user turn and all existing system/developer messages remain unchanged. Compression is skipped unless estimated character savings exceed the legend cost by at least 80 characters. This is a reversible prompt-level dictionary compressor, not a replacement tokenizer for Ollama; actual token savings depend on the target model tokenizer. Metrics expose compacted request count, aliases, and estimated characters saved. Set `STRATAGEM_COMPACT_ROLEPLAY_HISTORY=false` to disable it.

The target context budget controls only which history the bridge retains; it does not set Ollama's runtime context. The OpenAI-compatible endpoint does not expose per-request \`num_ctx\` or \`keep_alive\`. To raise the actual target context, configure \`OLLAMA_CONTEXT_LENGTH\` in the Ollama server environment or create a Modelfile with \`PARAMETER num_ctx\`. The bridge reads the model's reported architecture limit to avoid budgeting history beyond that maximum.

## Runtime controls

All routes require \`X-Bridge-Token\`.

- \`GET /health\`: live Ollama availability without exposing internal URLs or model names.
- \`GET /intelligence/config\`: current non-secret runtime settings.
- \`POST /intelligence/config\`: change supported settings without restarting. Optimizer model changes are accepted only if the model is present in Ollama's model list. Example body: \`{"optimizer_model":"qwen3.5:9b","profile":"roleplay","fast_mode":false,"target_context_budget":8192,"optimizer_num_ctx":8192}\`.
- \`GET /intelligence/metrics\`: aggregate request counts, latency, time-to-first-byte, optimizer cache use, and circuit-breaker state. No prompts or tokens are logged.
- \`POST /intelligence/preview\`: classify and preview supplemental guidance.

For a one-request bypass, send \`X-Stratagem-Bypass: true\`. Send \`X-Stratagem-Optimize: false\` to skip analysis for a request. \`STRATAGEM_FAST_MODE=true\` disables optimizer inference globally. Very short user messages also skip optimizer inference.

## Reliability and security

- Bridge binds to \`127.0.0.1\`; the default Ollama origin is loopback.
- Only GET \`/v1/models\`, GET \`/api/tags\`, and POST \`/v1/chat/completions\` are proxied.
- The bridge retries temporary upstream HTTP 502/503/504 responses and connection failures before a response begins. It never retries after streaming starts.
- Client disconnects cancel target-generation upstream work. Stream timeouts apply until the stream completes.
- Authenticated requests are limited to 120 per minute by default, with a configurable concurrent-request ceiling and a 20 MiB body limit.
- After three optimizer failures, optimizer analysis is paused for 60 seconds; target generation continues without supplemental guidance.
- Authenticated requests are limited to 120 per minute by default, with a configurable concurrent-request ceiling and a 20 MiB body limit.
- After three optimizer failures, optimizer analysis is paused for 60 seconds; target generation continues without supplemental guidance.
- Optimizer failure is fail-open for generation, with a circuit breaker and a bounded analysis cache.
- SSE stream interruptions are returned as structured error events when possible.
- Do not publish the bridge port directly. Expose only the authenticated middleman through a tunnel, and separately verify that the Worker enforces its own client authentication, path allowlist, and rate limits.
- Keep Ollama bound to localhost. Do not set \`OLLAMA_HOST=0.0.0.0\` for a local-only installation.

## Formatting adapters

The default adapter is \`none\`. The optional \`html\` adapter removes script/style blocks and HTML tags from text parts and decodes common entities. It does not modify image/audio payloads. Enable it only for a client known to wrap message text in HTML; test character cards and code examples before enabling it.


## Multimodal optimizer inputs

- Base64 image data URLs in OpenAI `image_url` or `input_image` parts are decoded and passed to the native Ollama `/api/chat` optimizer as `images`. The default limit is four images and 8 MiB total; each image is limited to 5 MiB. Remote image URLs are not fetched.
- Set `STRATAGEM_OPTIMIZER_VISION=false` to disable optimizer vision. Use a vision-capable optimizer model. Unsupported vision models fail open; target generation still receives the original request.
- Audio payloads are transcribed only when `STRATAGEM_ASR_URL` points to a local OpenAI-compatible `/v1/audio/transcriptions` endpoint. The URL must resolve to localhost, 127.0.0.1, or ::1; remote ASR is intentionally rejected. Optional settings: `STRATAGEM_ASR_TOKEN` and `STRATAGEM_ASR_MODEL`.
- The target Ollama endpoint does not accept audio payloads. When local ASR is configured, the bridge replaces audio parts with transcript text before forwarding. Without ASR, audio requests receive HTTP 400 with setup guidance rather than an unsupported payload being passed through.

The Cloudflare Worker source and security deployment guide are in `worker/`. It enforces exact-origin CORS, bearer auth, strict route allowlisting, request-size and timeout limits, safe upstream routing, and optional Cloudflare Rate Limiting bindings.


## Native Stratagem target model (experimental)

The bridge can forward target chat requests to Stratagem's native inference
server instead of Ollama. Start the native server on loopback port 11436,
then set the bridge process environment:

- `OLLAMA_URL=http://127.0.0.1:11436`
- `STRATAGEM_FAST_MODE=true`

The native server implements the small discovery surface the bridge needs
(`/api/version`, `/api/tags`, and `/api/show`) plus the OpenAI-compatible
chat completion endpoint. Fast mode is required because prompt optimization
still uses Ollama's native `/api/chat` API and a separately installed
optimizer model. The native server currently emits buffered SSE, not
token-by-token streaming. Its checkpoint must be trained separately; this
configuration does not make a random checkpoint useful.
