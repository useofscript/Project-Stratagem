import test from "node:test";
import assert from "node:assert/strict";
import gateway, {
  constantTimeEqual, corsHeaders, isAllowedOrigin, isValidBridgeUrl, readLimitedBody,
  applyRateLimit, MAX_FALLBACK_RATE_KEYS
} from "./index.mjs";

const key = "a".repeat(64);

test("API key comparison accepts exact credentials and rejects mismatches", () => {
  assert.equal(constantTimeEqual("Bearer " + key, "Bearer " + key), true);
  assert.equal(constantTimeEqual("Bearer " + key, "Bearer " + "b".repeat(64)), false);
  assert.equal(constantTimeEqual("Bearer short", "Bearer " + key), false);
});

test("CORS only reflects configured origins", () => {
  const allowed = new Request("https://gateway.example/v1/models", {
    headers: { Origin: "https://clank.world" }
  });
  const canonical = new Request("https://gateway.example/v1/models", {
    headers: { Origin: "https://www.clank.world" }
  });
  const denied = new Request("https://gateway.example/v1/models", {
    headers: { Origin: "https://attacker.example" }
  });
  assert.equal(isAllowedOrigin(allowed, {}), true);
  assert.equal(isAllowedOrigin(canonical, {}), true);
  assert.equal(isAllowedOrigin(denied, {}), false);
  assert.equal(corsHeaders(allowed, {}).get("Access-Control-Allow-Origin"), "https://clank.world");
  assert.equal(corsHeaders(denied, {}).has("Access-Control-Allow-Origin"), false);
});

test("bridge upstream URL must use HTTPS and contain no credentials or path prefix", () => {
  assert.equal(isValidBridgeUrl("https://tunnel.example"), true);
  assert.equal(isValidBridgeUrl("http://127.0.0.1:11435"), false);
  assert.equal(isValidBridgeUrl("http://example.com"), false);
  assert.equal(isValidBridgeUrl("https://user:pass@tunnel.example"), false);
  assert.equal(isValidBridgeUrl("https://tunnel.example/private"), false);
});

test("request body reader enforces the hard byte limit", async () => {
  const request = new Request("https://gateway.example/v1/chat/completions", {
    method: "POST",
    body: new Uint8Array([1, 2, 3])
  });
  const result = await readLimitedBody(request, 2);
  assert.equal(result.ok, false);
  assert.equal(result.status, 413);
});

test("fallback rate limiter prunes expired keys before admitting new clients", async () => {
  const state = new Map();
  for (let i = 0; i < MAX_FALLBACK_RATE_KEYS; i++) {
    state.set("client:" + i, { startedAt: Date.now() - 61000, count: 1 });
  }
  assert.equal(await applyRateLimit(null, "new-client", state), true);
  assert.equal(state.size, 1);
  assert.equal(state.has("new-client"), true);
});

test("fallback rate limiter stays bounded under high-cardinality traffic", async () => {
  const state = new Map();
  for (let i = 0; i < MAX_FALLBACK_RATE_KEYS; i++) {
    state.set("client:" + i, { startedAt: Date.now(), count: 1 });
  }
  assert.equal(await applyRateLimit(null, "new-client", state), false);
  assert.equal(state.size, MAX_FALLBACK_RATE_KEYS);
  assert.equal(await applyRateLimit(null, "client:0", state), true);
});

test("public health response contains no backend configuration details", async () => {
  const response = await gateway.fetch(new Request("https://gateway.example/health"), {});
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { status: "ok", gateway: "ollama-gateway" });
});

test("unsupported routes are rejected before upstream access", async () => {
  const response = await gateway.fetch(new Request("https://gateway.example/admin", {
    headers: { Authorization: "Bearer " + key }
  }), { API_KEY: key, BRIDGE_URL: "https://bridge.example", BRIDGE_TOKEN: "secret" });
  assert.equal(response.status, 404);
});

test("unauthorized requests are rejected", async () => {
  const response = await gateway.fetch(new Request("https://gateway.example/v1/models"), {
    API_KEY: key, BRIDGE_URL: "https://bridge.example", BRIDGE_TOKEN: "secret"
  });
  assert.equal(response.status, 401);
});


test("authenticated proxy strips client credentials and injects only the bridge token", async () => {
  const originalFetch = globalThis.fetch;
  let captured;
  globalThis.fetch = async (url, options) => {
    captured = { url: String(url), headers: options.headers };
    return new Response("proxied", { status: 200, headers: { "content-type": "text/plain", "set-cookie": "must-not-leak" } });
  };
  try {
    const response = await gateway.fetch(new Request("https://gateway.example/v1/models", {
      headers: {
        Authorization: "Bearer " + key,
        Origin: "https://clank.world",
        "X-Bridge-Token": "attacker-controlled",
        Cookie: "session=private"
      }
    }), {
      API_KEY: key,
      BRIDGE_TOKEN: "bridge-secret",
      BRIDGE_URL: "https://bridge.example",
      RATE_LIMITER: { limit: async () => ({ success: true }) }
    });
    assert.equal(response.status, 200);
    assert.equal(await response.text(), "proxied");
    assert.equal(captured.url, "https://bridge.example/v1/models");
    assert.equal(captured.headers.get("authorization"), null);
    assert.equal(captured.headers.get("cookie"), null);
    assert.equal(captured.headers.get("x-bridge-token"), "bridge-secret");
    assert.equal(response.headers.get("set-cookie"), null);
    assert.equal(response.headers.get("Access-Control-Allow-Origin"), "https://clank.world");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("Cloudflare rate-limit bindings reject requests when the key quota is exhausted", async () => {
  const response = await gateway.fetch(new Request("https://gateway.example/v1/models", {
    headers: { Authorization: "Bearer " + key }
  }), {
    API_KEY: key,
    BRIDGE_TOKEN: "bridge-secret",
    BRIDGE_URL: "https://bridge.example",
    RATE_LIMITER: { limit: async () => ({ success: false }) }
  });
  assert.equal(response.status, 429);
});

test("preflight is allowed only for a supported API route and an allowed origin", async () => {
  const allowed = await gateway.fetch(new Request("https://gateway.example/v1/chat/completions", {
    method: "OPTIONS",
    headers: { Origin: "https://clank.world" }
  }), {});
  const unknown = await gateway.fetch(new Request("https://gateway.example/admin", {
    method: "OPTIONS",
    headers: { Origin: "https://clank.world" }
  }), {});
  assert.equal(allowed.status, 204);
  assert.equal(unknown.status, 404);
});
