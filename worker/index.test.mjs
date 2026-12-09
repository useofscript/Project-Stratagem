import test from "node:test";
import assert from "node:assert/strict";
import gateway, {
  constantTimeEqual, corsHeaders, isAllowedOrigin, isValidBridgeUrl, readLimitedBody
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
  const denied = new Request("https://gateway.example/v1/models", {
    headers: { Origin: "https://attacker.example" }
  });
  assert.equal(isAllowedOrigin(allowed, {}), true);
  assert.equal(isAllowedOrigin(denied, {}), false);
  assert.equal(corsHeaders(allowed, {}).get("Access-Control-Allow-Origin"), "https://clank.world");
  assert.equal(corsHeaders(denied, {}).has("Access-Control-Allow-Origin"), false);
});

test("bridge upstream URL must use HTTPS and contain no credentials or path prefix", () => {
  assert.equal(isValidBridgeUrl("https://tunnel.example"), true);
  assert.equal(isValidBridgeUrl("http://127.0.0.1:11435"), true);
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
