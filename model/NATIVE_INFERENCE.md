# Native Stratagem inference server

This experimental server loads a checkpoint produced by Stratagem's own
training/SFT pipeline and exposes an OpenAI-compatible local chat endpoint.
It does not use Ollama or load third-party model weights.

## Start

From the repository's model directory:

    python -m pip install -e ".[dev]"
    stratagem-serve --checkpoint .\checkpoints\stratagem-sft --host 127.0.0.1 --port 11436

The checkpoint directory must contain model.pt, config.json, and tokenizer.json.
CUDA is selected automatically when PyTorch detects it; use --device cpu or
--device cuda to override this.

## API

- GET /health: readiness and compute device.
- GET /v1/models: lists stratagem-native.
- POST /v1/chat/completions: accepts OpenAI-style messages, model, max_tokens
  (1-512), and temperature (>0 to 2).

Example PowerShell request:

    $body = @{
      model = "stratagem-native"
      messages = @(@{ role = "user"; content = "Explain Rust ownership." })
      max_tokens = 96
      temperature = 0.7
      stream = $false
    } | ConvertTo-Json -Depth 8
    Invoke-RestMethod http://127.0.0.1:11436/v1/chat/completions -Method Post -ContentType "application/json" -Body $body

Streaming is deliberately rejected in this milestone rather than falsely
claiming token streaming. The model recomputes over its context for each token
and does not yet have a KV cache. Requests are serialized to limit concurrent
GPU memory pressure.

For non-loopback binding, set STRATAGEM_API_KEY before starting the server.
Clients must send Authorization: Bearer <key>. Keep loopback binding unless
remote access is explicitly required and protected.

## Limitations

The model still needs substantial pretraining and supervised fine-tuning.
Exposing an API does not make an untrained checkpoint capable. This is an
experimental integration milestone, not a production inference engine. It
does not yet provide streaming, KV cache, batching, quantization, speculative
decoding, or tool-call execution.
