# Project Stratagem

**Current release line: 0.5.0 · Chat Edition**

Stratagem is an AI built from scratch and trained on your own PC. It is **not
a wrapper** around someone else's model: it has its own word splitter, its own
model (started from random numbers), its own training, its own tests and its
own Windows chat app. Nothing is sent to an outside AI service.

## What it is made of

| Part | What it does | Where |
| --- | --- | --- |
| Desktop app | A chat window (Rust, egui) that starts the model, shows training progress and manages tools | `src/` |
| The model | A decoder-only Transformer (about 71 million settings) that reads 2,048 word pieces at once, plus a picture reader | `model/stratagem_model/` |
| Word splitter | Stratagem's own 16,384-piece vocabulary, learned from its own training text | `docs/WORD_SPLITTER.md` |
| Training | Sessions on your Windows PC through a GitHub Actions runner: books and code, chat, and pictures | `scripts/`, `docs/WINDOWS_RUNNER.md` |
| Training data | Every source, its licence and how the licence is checked | `docs/DATA_SOURCES.md` |
| Report card | 57 questions asked after every training session, so you can see if it is getting better | `docs/REPORT_CARD.md` |
| Tools | Tool servers (MCP) that ask you first, plus a sandbox for running code | `docs/DESKTOP_TOOLS.md`, `docs/SANDBOX.md` |
| Memory | Searches your old chats and files on this PC for things said before | `docs/MEMORY_SEARCH.md` |
| Home server | Runs the chat server on a Linux server (made for the Dell R740) as a background service, on its processors, reached from your PC through an SSH tunnel | `deploy/linux/`, `docs/R740_SETUP.md` |

## Quick start

1. **Get the app.** Download `Project-Stratagem.exe` from the Releases page, or
   from **Actions > Build Project Stratagem Windows App** (the newest green
   run, under Artifacts). Or build it yourself (see *Build from source*).
2. **Set up Python for the model.** Install Python 3.10 or newer and the CUDA
   build of PyTorch, then install the model package once:

   ```powershell
   cd model
   python -m pip install -e .
   ```

3. **Train it.** Follow `docs/WINDOWS_RUNNER.md` to connect your PC to GitHub
   Actions, put the training text in place and start training sessions.
   Checkpoints are saved in `%USERPROFILE%\StratagemTraining\checkpoints`.
4. **Chat.** Open the app. It finds the newest model in that folder and
   starts it by itself. **Settings > Training** shows how training is going.
5. **Optional: Docker.** To let Stratagem run shell commands in a locked-down
   container, install Docker Desktop and follow `docs/SANDBOX.md`. Without
   Docker it can still run short Python programs in a safer Python sandbox.

The app also still has the older Ollama control panel (bridge, Cloudflare
tunnel and Clank World gateway) under **Settings > Connectors**. That part is
described further down, under *Connectors: the older Ollama control panel*.

## Chat window (0.5.0)

The app now opens on a ChatGPT-style chat window that talks to Stratagem's own
model on this PC. Nothing is sent to an outside service.

- **Chats list** on the left: start a **New chat**, reopen an old one, or delete it. Chats are saved as files in `%LOCALAPPDATA%\ProjectStratagem\chats`.
- **Streaming replies**: the answer appears word by word. **Stop** ends it early.
- **Looks back at old chats**: Stratagem can search your saved chats and their text files on this PC for something said before (see `docs/MEMORY_SEARCH.md`).
- **Try again and Edit**: **Try again** under the last answer asks for a new one; **Edit** under your last message puts it back in the message box to change and resend.
- **Code and formatting**: replies show headings, lists, `inline code` and code blocks with a **Copy code** button.
- **Pictures and files**: use **Attach** or drop files onto the window. Pictures need a checkpoint that can see; text files, code and PDFs are read as text.
- **Enter** sends, **Shift+Enter** starts a new line.

The model starts by itself when the app opens (turn this off in **Settings > Model & chat > Start the model when the app opens**). The top right says which model is answering (the chat model, or the book-and-code model before chat training has made one). When training saves a newer model, a bar offers **Switch now**. If the model is offline, press **Start model** at the top right. The app looks
for the training checkpoint at `%USERPROFILE%\StratagemTraining\checkpoints\stratagem-60m`
and fills in the folders under **Settings > Model & chat** when it finds them.

Everything else lives in **Settings** (bottom left):

| Section | What's there |
| --- | --- |
| Model & chat | Start/stop Stratagem's model, its folders and port, answer length, creativity, optional instructions, chat server address |
| Training | How training is going on this PC: the last session, a chart of the text model's error score, the latest report card for the chat model and the book-and-code model, and the last 15 sessions. Read from `StratagemTraining\logs\sessions.jsonl` and `logs\report-card.jsonl`; refreshes every 30 seconds and warns when no session has finished for 3 hours |
| Tools (MCP) | Tool servers Stratagem may use: add one, check it and list its tools, and pick Ask / Always allow / Never allow for the server and each tool. Saved as `mcp_servers.json` and `mcp_permissions.json` (the Python `PermissionStore` format). Also **Run code (sandbox)**: whether Stratagem may run short Python programs, and shell commands in a Docker container when Docker is set up (see `docs/SANDBOX.md` for the setup steps). |
| Share with apps | Let roleplay front ends (like SillyTavern) and sites that take a custom OpenAI-compatible URL use Stratagem as their model. Off by default, this PC only, key required. See `docs/SHARING.md` |
| Connectors | Ollama, the bridge, the Cloudflare tunnel and the Clank World gateway (the old dashboard) |
| Prompt helper | The optional Ollama prompt optimizer in the bridge |
| Paths & tokens | Program paths, gateway addresses and the encrypted bridge token |
| Activity logs | What the app and its services have been doing |

## Connectors: the older Ollama control panel

Before Stratagem had its own model, this app was a control panel for a local
Ollama setup. That part still works and lives under **Settings > Connectors**.
None of it is needed to chat with Stratagem's own model.

### What it manages

- Ollama: detect port 11434, launch `ollama serve`, and test `/api/tags` to list installed models
- Node bridge: launch the existing `bridge.mjs` with the configured token environment variable
- Cloudflare Tunnel: launch `cloudflared tunnel --url <target>` and write process output to its own log
- Process control: stop only processes started by Stratagem; services already running before launch are left alone
- Configuration: save executable paths and local URLs under `%LOCALAPPDATA%\ProjectStratagem`
- Token protection: encrypt the bridge token with Windows DPAPI for the current Windows account
- Activity: view application events and open the individual service logs

The app includes a redesigned command center, sidebar navigation, service-health indicators, quick actions, a Cloudflare Worker connection panel, Settings, and Activity. The Dashboard includes a safe Restart Bridge action that only stops the Node.js process whose command line matches the configured bridge.mjs path, then relaunches it with the saved token. A chess king icon is used for the app window and Windows executable. Native Windows clipboard integration is enabled for Ctrl+C, Ctrl+X, Ctrl+V, and the app's Copy buttons. The Windows build is a standalone `Project-Stratagem.exe`; Ollama, Node.js, and cloudflared remain separate prerequisites. The bridge script is bundled in the repository and can be installed from the Intelligence page.

### Requirements for the connectors

- Windows 10 or Windows 11 (64-bit)
- [Ollama](https://ollama.com/download)
- [Node.js](https://nodejs.org/)
- [Cloudflare Tunnel / cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
- The bundled Stratagem Intelligence bridge (installable from the Intelligence page)

## Stratagem Intelligence (0.4.0)

The repository includes the bundled middleware at `bridge/bridge.mjs`. In the desktop app, open **Intelligence** to enable or disable prompt optimization, choose the local Ollama optimizer model, select an automatic or fixed profile, and inspect a prompt before using it.

To install or update the bridge, use **Install bundled bridge (backup existing)** on the Intelligence page. If a bridge already exists at the configured path, Stratagem creates a numbered backup before replacing it. Then choose **Restart bridge to apply**. The optimizer model must already be installed in Ollama; the default is `qwen3.5:9b`.

Profiles:
- `auto`: infer roleplay, coding, creative, or general from the request.
- `roleplay`: prioritize character consistency, player agency, and turn-taking.
- `coding`: prioritize explicit requirements, correctness, and minimal changes.
- `creative`: prioritize the requested voice, format, and creative constraints.
- `general`: avoid a specialized task profile.

Prompt analysis is sent only to the configured local Ollama endpoint. The bridge does not rewrite retained message content or client-supplied generation parameters. By default, it removes older middle turns when applying bounded target context selection; set `STRATAGEM_MANAGE_CONTEXT=false` to forward the full target history. If optimizer analysis is unavailable, generation continues without supplemental guidance while the configured context and target defaults remain active. The authenticated local `/intelligence/preview` endpoint is used by the desktop Prompt Inspector.

## Bridge reliability, context, and tuning

By default, the bridge applies bounded context selection to target requests. It retains all system/developer instructions, the first user turn, recent messages, and assistant tool-call messages associated with retained tool results. Older middle turns may be dropped to satisfy the configured message and character budgets. Set `STRATAGEM_MANAGE_CONTEXT=false` to disable target-history selection. The content of retained messages, including multimodal parts, is forwarded unchanged; optimizer analysis represents image and audio parts with safe placeholders.

The bridge uses an 8,192-token target history-selection budget and clamps it to the model's reported architecture limit. This does not configure Ollama's actual runtime context: the OpenAI-compatible `/v1/chat/completions` endpoint does not expose `num_ctx` or per-request `keep_alive`. Configure the Ollama server with `OLLAMA_CONTEXT_LENGTH` or use a Modelfile if the runtime context must be raised. The optimizer uses native `/api/chat`, so its separate `OPTIMIZER_NUM_CTX` and `OLLAMA_KEEP_ALIVE` settings are applied directly. The retained history character budget is capped at approximately three characters per requested target context token. Client-supplied `temperature` and `top_p` values take precedence over bridge defaults.

### Runtime endpoints

All bridge endpoints require the `X-Bridge-Token` header.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Authenticated bridge and Ollama health check |
| `GET /intelligence/config` | Read active Intelligence settings |
| `POST /intelligence/config` | Update validated runtime settings, including optimizer model and profile |
| `GET /intelligence/metrics` | Read aggregate latency, cache, token-usage, concurrency, and circuit-breaker metrics |
| `POST /intelligence/preview` | Preview optimizer profile and supplemental guidance |

Metrics and request logs do not include prompt text, character cards, bridge tokens, or user message content. Streaming requests are forwarded incrementally. The bridge retries only before an upstream response begins; it does not replay a generation after streaming has started. Client disconnects cancel the upstream request, and interrupted SSE streams receive an error event where possible.

The optimizer caches matching analyses for five minutes (up to 128 entries), skips short prompts, and supports fast mode to bypass optimization. After repeated optimizer failures, a circuit breaker pauses optimizer calls for 60 seconds while target generation continues without supplemental guidance. The bridge limits concurrent requests (default 8), authenticated requests per minute (default 120), and request bodies (20 MiB).

### Optional bridge environment settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `STRATAGEM_FAST_MODE` | `false` | Bypass optimizer inference |
| `STRATAGEM_MANAGE_CONTEXT` | `true` | Retain system/developer instructions, first user turn, and recent target history |
| `STRATAGEM_TARGET_CONTEXT_TOKENS` | `8192` | Target history-selection budget only; `OLLAMA_NUM_CTX` remains a legacy alias |
| `OPTIMIZER_NUM_CTX` | `8192` | Optimizer context request, clamped to the optimizer model's reported limit |
| `OLLAMA_KEEP_ALIVE` | `10m` | Keep optimizer model resident between native analysis calls |
| `STRATAGEM_MAX_RECENT_MESSAGES` | `24` | Recent messages retained for target context and optimizer analysis |
| `STRATAGEM_MAX_CONTEXT_CHARS` | `24000` | Maximum context character budget for target history and optimizer analysis |
| `STRATAGEM_OPTIMIZER_TIMEOUT_MS` | `15000` | Optimizer request timeout |
| `OLLAMA_REQUEST_TIMEOUT_MS` | `600000` | Target generation timeout |
| `STRATAGEM_CONTENT_ADAPTER` | `none` | Optional HTML cleanup for optimizer analysis only |
| `OLLAMA_THINKING_MODE` | `default` | Maps to OpenAI-compatible `reasoning_effort` (`high` or `none`) for supported models |
| `BRIDGE_MAX_CONCURRENT_REQUESTS` | `8` | Maximum concurrent bridge requests |
| `BRIDGE_RATE_LIMIT_PER_MINUTE` | `120` | Authenticated request limit per minute |

Target sampling defaults use the supported OpenAI-compatible `temperature` and `top_p` fields (`TARGET_TEMPERATURE` and `TARGET_TOP_P`). Optimizer sampling uses native Ollama options: `OPTIMIZER_TEMPERATURE`, `OPTIMIZER_TOP_P`, `OPTIMIZER_TOP_K`, and `OPTIMIZER_REPEAT_PENALTY`.

Image inputs using base64 data URLs are now attached to the local optimizer's native Ollama `/api/chat` request (up to four images and 8 MiB total). Remote image URLs are deliberately not fetched, preventing the optimizer from becoming an SSRF-capable URL fetcher. Ollama's OpenAI-compatible vision input expects base64 image data rather than remote image URLs, so clients should send base64 data URLs. Use a vision-capable optimizer model; if it cannot process images, optimization fails open and target generation still receives the original image content. Audio is transcribed only when `STRATAGEM_ASR_URL` points to a local OpenAI-compatible transcription service (for example, a local faster-whisper server). The bridge replaces audio parts with transcript text before sending the request to Ollama. Without local ASR, it returns a clear HTTP 400 instead of forwarding an unsupported audio payload. See `worker/README.md` for the Cloudflare gateway security and deployment requirements.

## Clipboard support

The Windows desktop build enables eframe's OS clipboard integration. Text fields support the normal Windows shortcuts (`Ctrl+C`, `Ctrl+X`, and `Ctrl+V`), and buttons that copy URLs, tokens, or logs write to the Windows clipboard rather than an app-local fallback.

## Connection diagnosis (when Clank World says the key is wrong)

A Clank World request crosses four hops, and each has its own credential:

```
Clank World --(API_KEY)--> Worker --(X-Bridge-Token = BRIDGE_TOKEN)--> Quick Tunnel --> bridge.mjs --> Ollama
```

A `401` in Clank World can come from **two different places**: the Worker rejecting the API key, or the bridge rejecting the Worker's `BRIDGE_TOKEN` (the Worker passes that 401 back). They look the same from Clank World.

In **Settings**, enter the Clank World key and click **Test Worker Key**. Stratagem tests each hop in order and names the first one that fails:

| Result | What it means | Fix |
| --- | --- | --- |
| Hop 1 rejected | The running bridge uses a different token (often an old bridge still running) | **Restart Bridge** |
| Hop 1: Bearer works, X-Bridge-Token doesn't | bridge.mjs checks the wrong header | Make bridge.mjs accept `X-Bridge-Token` |
| Hop 2 fails | Tunnel is down or still starting | Wait or restart the tunnel |
| Hop 3: Worker rejected the key | Key doesn't match the Worker's `API_KEY` | `npx wrangler secret put API_KEY` |
| Hop 3: key passed, bridge rejected | Worker `BRIDGE_TOKEN` doesn't match Stratagem's token | `npx wrangler secret put BRIDGE_TOKEN` |
| Hop 3 unreachable | Worker `BRIDGE_URL` points at an old tunnel | Set `BRIDGE_URL` to the current tunnel URL |

To tell the two 401s apart, it also sends a deliberately wrong key and compares the answers. The key you test with stays in memory only. It is never saved or logged.

Common gotchas:

- **Every Quick Tunnel restart gets a new URL.** Each time the tunnel restarts, update the Worker's `BRIDGE_URL`.
- **Don't pipe secrets with `echo`.** `echo abc | wrangler secret put API_KEY` stores `abc` plus a newline. Type the value at the prompt instead.
- Base URL in Clank World is the Worker URL plus `/v1`. Stratagem now strips extra `/v1` or `/chat/completions` you paste into Settings.

**Restart Bridge (apply saved token)** stops only a `node.exe` listener on port 11435 that runs `bridge.mjs`. The path check ignores slash direction and letter case, and it also catches a bridge started as `node bridge.mjs` from its own folder. Unrelated listeners are left alone and listed in Activity.

## Build from source

Install the Rust stable toolchain, then run from the repository root:

```powershell
cargo build --release
.\target\release\Project-Stratagem.exe
```

The executable is written to `target\release\Project-Stratagem.exe`.

## Download a Windows build

Open the repository's Releases page to download the latest Windows executable or portable ZIP. Tagged versions automatically run formatting, compilation, tests, package the app, and create a prerelease with the Windows assets.

### First launch of the connectors

1. Open **Settings** and verify the path to your existing `bridge.mjs`.
2. Verify the Node.js and `cloudflared.exe` paths. Stratagem searches the current `PATH` automatically, but you can browse to each executable.
3. Set the token environment-variable name to what your bridge actually reads. It defaults to `BRIDGE_TOKEN`.
4. Set the local bridge token to match the Cloudflare Worker `BRIDGE_TOKEN` secret. The app's Show and Copy controls let you retrieve it.
5. Select **Save encrypted token**, then **Save Settings**.
6. Return to **Dashboard** and select **Start All**.
7. In **Settings**, set the Cloudflare Worker URL (default: `https://ollama-gateway.pizzadoe173.workers.dev`), enter your Clank World key, and click **Test Worker Key**.
8. In Clank World, use the Worker URL with `/v1` appended as the Base URL. The API Key must be the Worker `API_KEY` secret, not the local bridge URL or bridge token. The Worker forwards requests using its own `BRIDGE_TOKEN` secret.

The default Ollama URL is `http://127.0.0.1:11434`; the default bridge/tunnel target is `http://127.0.0.1:11435`.

## Cloudflare note

Stratagem starts a **Quick Tunnel**, which creates a temporary public URL. It records cloudflared output in `%LOCALAPPDATA%\ProjectStratagem\logs\tunnel.log`. It does not edit your Cloudflare Worker URL, Worker secret, or remote gateway configuration. Those settings still need to match the active tunnel and bridge token.

## Data and logs

- Settings: `%LOCALAPPDATA%\ProjectStratagem\settings.json`
- Encrypted token: `%LOCALAPPDATA%\ProjectStratagem\token.dpapi`
- Application log: `%LOCALAPPDATA%\ProjectStratagem\logs\stratagem.log`
- Service logs: `ollama.log`, `native-model.log`, `bridge.log`, and `tunnel.log` in the same logs directory

The token file is protected with Windows DPAPI and is intended to be decrypted by the same Windows user account on the same machine. Do not expect it to be portable between Windows accounts or PCs.

## Safety behavior

- Stratagem checks whether configured model and bridge ports are already responding before starting duplicate services.
- **Stop All** terminates only child processes that Stratagem itself launched, including the native model server when managed by the app.
- Existing Ollama services or bridge processes are not terminated.
- Service stdout and stderr are written to separate log files so startup failures can be diagnosed.


## The model in more detail

The `model/` folder holds Stratagem's own language model. It is trained from
random weights with next-word prediction and does not load any other model's
weights. See [`model/README.md`](model/README.md) for training commands,
[`docs/WORD_SPLITTER.md`](docs/WORD_SPLITTER.md) for the word splitter,
[`docs/CHAT_DATA.md`](docs/CHAT_DATA.md) for chat training and
[`docs/MULTIMODAL.md`](docs/MULTIMODAL.md) for files and pictures.

Tools go through a permission-gated executor and an MCP client: every tool
call must pass schema checks and your Ask / Always allow / Never allow choice
before it runs. See [`model/AGENT_RUNTIME.md`](model/AGENT_RUNTIME.md),
[`model/MCP_CLIENT.md`](model/MCP_CLIENT.md) and
[`model/MCP_SESSION.md`](model/MCP_SESSION.md).

The app runs the model with `stratagem-serve` (see
[`model/NATIVE_INFERENCE.md`](model/NATIVE_INFERENCE.md)), an OpenAI-style
chat server on port 11436 that streams answers word by word. The app does not
install Python or PyTorch, and it only has a model to run after training has
saved one.
