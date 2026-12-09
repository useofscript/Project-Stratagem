# Cloudflare Ollama Gateway

This Worker is the public OpenAI-compatible edge for the local Stratagem bridge. It is intentionally a narrow reverse proxy, not a general-purpose URL fetcher.

## Required bindings

| Binding | Type | Purpose |
|---|---|---|
| `API_KEY` | Secret | Client-facing bearer credential. |
| `BRIDGE_TOKEN` | Secret | Shared with the local bridge's `BRIDGE_TOKEN`; never exposed to clients. |
| `BRIDGE_URL` | Text | HTTPS origin for the active Cloudflare Tunnel. Do not use a temporary Quick Tunnel for a permanent deployment. |
| `ALLOWED_ORIGINS` | Text | Comma-separated browser origins allowed by CORS. Defaults to `https://clank.world` and `https://www.clank.world`. |
| `RATE_LIMITER` | Rate limit | 120 authenticated requests per API key per 60 seconds, per Cloudflare location. |
| `AUTH_FAILURE_LIMITER` | Rate limit | 20 failed authentication attempts per client IP per 60 seconds, per Cloudflare location. |

Keep both credentials in Cloudflare secret bindings. Do not place them in source code, Worker variables, browser logs, or Git.

The rate-limit binding uses Cloudflare's approximate per-location Rate Limiting API. It is not a strict global quota; a strict worldwide quota requires a Durable Object.

## Security behavior

- Bearer authentication is required for every API route.
- `/health` is public but returns only a generic status, not bridge configuration or availability.
- CORS reflects only exact origins in `ALLOWED_ORIGINS`; it does not use wildcard access.
- Only `GET /v1/models`, `GET /api/tags`, and `POST /v1/chat/completions` are forwarded.
- The Worker injects the bridge token itself and never forwards the client's Authorization header.
- The upstream URL must be HTTPS, have no credentials/query/fragment/path prefix, and is configured only by the trusted `BRIDGE_URL` binding.
- Redirects are not followed. Upstream errors do not disclose internal exception details.
- Request bodies are capped at 20 MiB and upstream calls have a bounded timeout.
- Only a small response-header allowlist is returned. Responses stream from the local bridge.
- Failed authentication and authenticated traffic have separate rate-limit bindings.

## Deploy

Use the existing `ollama-gateway` Worker. Preserve its current `API_KEY` and `BRIDGE_TOKEN` secret values when updating bindings. Configure the bindings above in Cloudflare, then deploy `index.mjs` as the Worker entry point.

For a browser client hosted elsewhere, set `ALLOWED_ORIGINS` to its exact origin, including scheme and port where applicable. Multiple origins are comma-separated. Do not add `*`.

The current bridge endpoint is a Cloudflare Tunnel. A temporary `trycloudflare.com` Quick Tunnel URL changes when the tunnel restarts; use a named, persistent Cloudflare Tunnel and update `BRIDGE_URL` to its stable HTTPS hostname for reliable operation.

## Local tests

Run:

```sh
node --check worker/index.mjs
node --test worker/index.test.mjs
```
