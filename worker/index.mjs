const DEFAULT_ORIGINS = ["https://clank.world", "https://www.clank.world"];
const MAX_BODY_BYTES = 20 * 1024 * 1024;
const DEFAULT_UPSTREAM_TIMEOUT_MS = 600000;
const ALLOWED_ROUTES = new Map([
  ["/v1/models", "GET"],
  ["/api/tags", "GET"],
  ["/v1/chat/completions", "POST"]
]);

function json(data, status = 200, headers = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...headers }
  });
}

function parseOrigins(env) {
  const configured = typeof env.ALLOWED_ORIGINS === "string" && env.ALLOWED_ORIGINS.trim()
    ? env.ALLOWED_ORIGINS.split(",").map(value => value.trim()).filter(Boolean)
    : DEFAULT_ORIGINS;
  return new Set(configured);
}

function corsHeaders(request, env) {
  const origin = request.headers.get("Origin");
  const headers = new Headers({ "Vary": "Origin" });
  if (origin && parseOrigins(env).has(origin)) {
    headers.set("Access-Control-Allow-Origin", origin);
    headers.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    headers.set("Access-Control-Allow-Headers", "Authorization, Content-Type");
    headers.set("Access-Control-Max-Age", "600");
  }
  return headers;
}

function isAllowedOrigin(request, env) {
  const origin = request.headers.get("Origin");
  return !origin || parseOrigins(env).has(origin);
}

function constantTimeEqual(actual, expected) {
  if (typeof actual !== "string" || typeof expected !== "string") return false;
  const left = new TextEncoder().encode(actual);
  const right = new TextEncoder().encode(expected);
  if (left.length !== right.length) return false;
  let difference = 0;
  for (let i = 0; i < left.length; i++) difference |= left[i] ^ right[i];
  return difference === 0;
}

function isValidBridgeUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === "https:" &&
      !url.username && !url.password && !url.search && !url.hash &&
      (url.pathname === "/" || url.pathname === "");
  } catch {
    return false;
  }
}

async function readLimitedBody(request, maxBytes = MAX_BODY_BYTES) {
  const declared = Number(request.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > maxBytes) {
    return { ok: false, status: 413 };
  }
  if (!request.body) return { ok: true, body: undefined };
  const reader = request.body.getReader();
  const chunks = [];
  let size = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        await reader.cancel("Request body limit exceeded");
        return { ok: false, status: 413 };
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const body = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    body.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { ok: true, body };
}

async function digestKey(value) {
  const bytes = new TextEncoder().encode(value);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return [...digest].map(byte => byte.toString(16).padStart(2, "0")).join("");
}

function errorResponse(message, status, headers) {
  return json({ error: { message, type: status === 401 ? "authentication_error" : "gateway_error" } }, status, headers);
}

const MAX_FALLBACK_RATE_KEYS = 10000;
const FALLBACK_RATE_WINDOW_MS = 60000;
const fallbackSweepTimes = new WeakMap();

async function applyRateLimit(binding, key, fallbackState, limit = 60) {
  if (binding && typeof binding.limit === "function") {
    const result = await binding.limit({ key });
    return result.success === true;
  }
  const now = Date.now();
  if (fallbackState.size >= MAX_FALLBACK_RATE_KEYS && !fallbackState.has(key)) {
    const lastSweep = fallbackSweepTimes.get(fallbackState) || 0;
    if (now - lastSweep >= FALLBACK_RATE_WINDOW_MS) {
      fallbackSweepTimes.set(fallbackState, now);
      for (const [entry, value] of fallbackState) {
        if (now - value.startedAt >= FALLBACK_RATE_WINDOW_MS) fallbackState.delete(entry);
      }
    }
    // Keep fallback memory bounded under high-cardinality traffic. Existing
    // clients retain their counters; new keys fail closed until entries expire.
    if (fallbackState.size >= MAX_FALLBACK_RATE_KEYS) return false;
  }
  const previous = fallbackState.get(key);
  if (!previous || now - previous.startedAt >= FALLBACK_RATE_WINDOW_MS) {
    fallbackState.set(key, { startedAt: now, count: 1 });
    return true;
  }
  if (previous.count >= limit) return false;
  previous.count++;
  return true;
}

async function proxy(request, env, cors) {
  const url = new URL(request.url);
  const expectedMethod = ALLOWED_ROUTES.get(url.pathname);
  if (!expectedMethod || request.method !== expectedMethod) {
    return errorResponse("Not found", 404, cors);
  }
  if (!env.BRIDGE_URL || !isValidBridgeUrl(env.BRIDGE_URL)) {
    return errorResponse("Gateway upstream is not configured correctly.", 503, cors);
  }
  if (!env.BRIDGE_TOKEN) {
    return errorResponse("Gateway bridge authentication is not configured.", 503, cors);
  }

  const limited = await readLimitedBody(request);
  if (!limited.ok) return errorResponse("Request body exceeds the 20 MiB limit.", limited.status, cors);

  const target = new URL(url.pathname + url.search, env.BRIDGE_URL);
  const headers = new Headers({
    "accept": request.headers.get("accept") || "*/*",
    "x-bridge-token": env.BRIDGE_TOKEN,
    "x-request-id": crypto.randomUUID()
  });
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);

  const timeoutMs = Number.isInteger(Number(env.UPSTREAM_TIMEOUT_MS))
    ? Math.min(Math.max(Number(env.UPSTREAM_TIMEOUT_MS), 1000), 900000)
    : DEFAULT_UPSTREAM_TIMEOUT_MS;
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = AbortSignal.any([request.signal, timeout]);

  let upstream;
  try {
    upstream = await fetch(target, {
      method: request.method,
      headers,
      body: limited.body,
      redirect: "manual",
      signal
    });
  } catch {
    return errorResponse("The gateway could not reach the local bridge.", 502, cors);
  }

  const responseHeaders = new Headers(cors);
  for (const name of ["content-type", "cache-control", "retry-after", "x-request-id"]) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }
  responseHeaders.set("cache-control", "no-store");
  const responseBody = [204, 205, 304].includes(upstream.status) ? null : upstream.body;
  return new Response(responseBody, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: responseHeaders
  });
}

const fallbackRateState = new Map();

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const cors = corsHeaders(request, env);

    if (!isAllowedOrigin(request, env)) {
      return errorResponse("Origin is not allowed.", 403, new Headers({ "Vary": "Origin" }));
    }

    if (request.method === "OPTIONS") {
      if (!ALLOWED_ROUTES.has(url.pathname)) return errorResponse("Not found", 404, cors);
      return new Response(null, { status: 204, headers: cors });
    }

    if (url.pathname === "/health" && request.method === "GET") {
      return json({ status: "ok", gateway: "ollama-gateway" }, 200, cors);
    }

    const auth = request.headers.get("Authorization") || "";
    const expected = typeof env.API_KEY === "string" && env.API_KEY.length > 0
      ? "Bearer " + env.API_KEY
      : "";
    if (!expected || !constantTimeEqual(auth, expected)) {
      const ip = request.headers.get("CF-Connecting-IP") || "unknown";
      const allowed = await applyRateLimit(env.AUTH_FAILURE_LIMITER, "auth:" + ip, fallbackRateState, 20);
      if (!allowed) return errorResponse("Too many authentication failures.", 429, cors);
      return errorResponse("Unauthorized", 401, cors);
    }

    const apiKeyHash = await digestKey(env.API_KEY);
    const allowed = await applyRateLimit(env.RATE_LIMITER, "api:" + apiKeyHash, fallbackRateState, 60);
    if (!allowed) return errorResponse("Rate limit exceeded.", 429, cors);

    return proxy(request, env, cors);
  }
};

export {
  ALLOWED_ROUTES,
  constantTimeEqual,
  corsHeaders,
  digestKey,
  isAllowedOrigin,
  isValidBridgeUrl,
  parseOrigins,
  readLimitedBody,
  applyRateLimit,
  MAX_FALLBACK_RATE_KEYS
};
