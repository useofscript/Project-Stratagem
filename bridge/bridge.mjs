import http from "node:http";
import { createHash, randomUUID, timingSafeEqual } from "node:crypto";
import { pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";

const OLLAMA = process.env.OLLAMA_URL || "http://127.0.0.1:11434";
const PORT = numberEnv("BRIDGE_PORT", 11435, 1, 65535);
const TOKEN = process.env.BRIDGE_TOKEN || "";
const VALID_PROFILES = ["auto", "roleplay", "coding", "creative", "general"];
const CONFIG = {
  optimize: boolEnv("STRATAGEM_OPTIMIZE", true),
  optimizerModel: process.env.STRATAGEM_OPTIMIZER_MODEL || "qwen3.5:9b",
  profile: validProfile(process.env.STRATAGEM_PROFILE || "auto"),
  fastMode: boolEnv("STRATAGEM_FAST_MODE", false),
  manageContext: boolEnv("STRATAGEM_MANAGE_CONTEXT", true),
  compactRoleplayHistory: boolEnv("STRATAGEM_COMPACT_ROLEPLAY_HISTORY", true),
  targetContextBudget: numberEnv(
    "STRATAGEM_TARGET_CONTEXT_TOKENS",
    numberEnv("OLLAMA_NUM_CTX", 8192, 512, 1048576),
    512, 1048576
  ),
  optimizerNumCtx: numberEnv("OPTIMIZER_NUM_CTX", 8192, 512, 1048576),
  visionAnalysis: boolEnv("STRATAGEM_OPTIMIZER_VISION", true),
  asrUrl: process.env.STRATAGEM_ASR_URL || "",
  asrToken: process.env.STRATAGEM_ASR_TOKEN || "",
  asrModel: process.env.STRATAGEM_ASR_MODEL || "whisper-1",
  keepAlive: process.env.OLLAMA_KEEP_ALIVE || "10m",
  recentMessages: numberEnv("STRATAGEM_MAX_RECENT_MESSAGES", 24, 2, 200),
  maxContextChars: numberEnv("STRATAGEM_MAX_CONTEXT_CHARS", 24000, 1000, 2000000),
  optimizerTimeoutMs: numberEnv("STRATAGEM_OPTIMIZER_TIMEOUT_MS", 15000, 1000, 120000),
  requestTimeoutMs: numberEnv("OLLAMA_REQUEST_TIMEOUT_MS", 600000, 1000, 3600000),
  adapter: ["none", "html"].includes(process.env.STRATAGEM_CONTENT_ADAPTER) ? process.env.STRATAGEM_CONTENT_ADAPTER : "none",
  thinking: ["default", "off", "on"].includes(process.env.OLLAMA_THINKING_MODE) ? process.env.OLLAMA_THINKING_MODE : "default",
  targetSampling: {
    temperature: numberEnv("TARGET_TEMPERATURE", 0.8, 0, 2),
    top_p: numberEnv("TARGET_TOP_P", 0.9, 0, 1)
  },
  optimizerSampling: {
    temperature: numberEnv("OPTIMIZER_TEMPERATURE", 0.1, 0, 2),
    top_p: numberEnv("OPTIMIZER_TOP_P", 0.9, 0, 1),
    top_k: numberEnv("OPTIMIZER_TOP_K", 40, 1, 1000),
    repeat_penalty: numberEnv("OPTIMIZER_REPEAT_PENALTY", 1.1, 0.1, 3)
  }
};

function numberEnv(name, fallback, min, max) {
  const value = Number(process.env[name] ?? fallback);
  if (!Number.isFinite(value) || value < min || value > max) {
    console.warn("[Stratagem] Invalid " + name + "; using default " + fallback);
    return fallback;
  }
  return value;
}
function boolEnv(name, fallback) {
  const value = process.env[name];
  return value === undefined ? fallback : !["0", "false", "off", "no"].includes(value.toLowerCase());
}
function validProfile(value) {
  return VALID_PROFILES.includes(value) ? value : "auto";
}
function safeEqual(a, b) {
  const left = Buffer.from(String(a));
  const right = Buffer.from(String(b));
  return left.length === right.length && timingSafeEqual(left, right);
}
function send(res, status, data) {
  if (res.destroyed || res.writableEnded) return;
  const body = JSON.stringify(data);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "content-length": Buffer.byteLength(body)
  });
  res.end(body);
}
async function readBody(req, limit = 20 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw Object.assign(new Error("Request too large"), { statusCode: 413 });
    chunks.push(chunk);
  }
  return chunks.length ? Buffer.concat(chunks) : undefined;
}
function normalizeText(text, adapter = CONFIG.adapter) {
  if (typeof text !== "string" || adapter === "none") return text;
  return text
    .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, " ")
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, " ")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/(?:p|div|li|tr|h[1-6])\s*>/gi, "\n")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\s+\d{2}:\d{2}(?::\d{2})?(?:\s+GMT)?\b/gi, " ")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}
function decodeBase64Data(value) {
  if (typeof value !== "string" || !/^[A-Za-z0-9+/]+={0,2}$/.test(value)) return null;
  const bytes = Buffer.from(value, "base64");
  if (!bytes.length || bytes.toString("base64").replace(/=+$/, "") !== value.replace(/=+$/, "")) return null;
  return bytes;
}
function imageDataFromPart(part) {
  const candidate = part?.type === "image_url"
    ? (typeof part.image_url === "string" ? part.image_url : part.image_url?.url)
    : part?.type === "input_image"
      ? (typeof part.image_url === "string" ? part.image_url : part.image_url?.url || part.url)
      : null;
  if (typeof candidate !== "string") return null;
  const match = candidate.match(/^data:(image\/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\r\n]+)$/i);
  if (!match) return null;
  const data = match[2].replace(/\s/g, "");
  const bytes = decodeBase64Data(data);
  if (!bytes || bytes.length > 5 * 1024 * 1024) return null;
  return { mime: match[1].toLowerCase(), data: bytes.toString("base64"), bytes: bytes.length };
}
function audioDataFromPart(part) {
  if (!part || typeof part !== "object" || !String(part.type || "").includes("audio")) return null;
  const input = part.input_audio || part.audio || part;
  const data = typeof input.data === "string" ? input.data : null;
  const format = typeof input.format === "string" ? input.format.toLowerCase() : "wav";
  if (!data || !/^(wav|mp3|m4a|webm|mp4|mpeg|mpga)$/.test(format)) return null;
  const bytes = decodeBase64Data(data);
  if (!bytes || bytes.length > 10 * 1024 * 1024) return null;
  return { data: bytes, format, bytes: bytes.length };
}
function publicConfig(config = CONFIG) {
  return {
    optimize: config.optimize,
    optimizer_model: config.optimizerModel,
    profile: config.profile,
    fast_mode: config.fastMode,
    manage_context: config.manageContext,
    compact_roleplay_history: config.compactRoleplayHistory,
    target_context_budget: config.targetContextBudget,
    optimizer_num_ctx: config.optimizerNumCtx,
    keep_alive: config.keepAlive,
    recent_messages: config.recentMessages,
    max_context_chars: config.maxContextChars,
    adapter: config.adapter,
    thinking: config.thinking,
    vision_analysis: config.visionAnalysis,
    audio_transcription: Boolean(config.asrUrl && isLocalAsrUrl(config.asrUrl))
  };
}

function isLocalAsrUrl(value) {
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) &&
      ["localhost", "127.0.0.1", "::1", "[::1]"].includes(url.hostname) &&
      !url.username && !url.password && !url.search && !url.hash;
  } catch {
    return false;
  }
}
async function transcribeAudio(audio) {
  if (!CONFIG.asrUrl) return null;
  if (!isLocalAsrUrl(CONFIG.asrUrl)) {
    throw Object.assign(new Error("STRATAGEM_ASR_URL must point to localhost, 127.0.0.1, or ::1."), { statusCode: 400 });
  }
  const endpoint = new URL("/v1/audio/transcriptions", CONFIG.asrUrl);
  const form = new FormData();
  const mime = audio.format === "mp3" || audio.format === "mpeg" || audio.format === "mpga"
    ? "audio/mpeg"
    : audio.format === "webm" ? "audio/webm"
      : audio.format === "m4a" || audio.format === "mp4" ? "audio/mp4" : "audio/wav";
  form.append("file", new Blob([audio.data], { type: mime }), "stratagem-audio." + audio.format);
  form.append("model", CONFIG.asrModel);
  const headers = CONFIG.asrToken ? { authorization: "Bearer " + CONFIG.asrToken } : {};
  const response = await fetch(endpoint, {
    method: "POST",
    headers,
    body: form,
    signal: AbortSignal.timeout(CONFIG.optimizerTimeoutMs)
  });
  if (!response.ok) throw new Error("Local audio transcription returned HTTP " + response.status);
  const result = await response.json();
  return typeof result.text === "string" ? normalizeText(result.text) : null;
}
async function transcribeMessageAudio(messages, transcriber = transcribeAudio, enabled = Boolean(CONFIG.asrUrl)) {
  const output = messages.map(message => ({
    ...message,
    ...(Array.isArray(message.content)
      ? { content: message.content.map(part => part && typeof part === "object" ? { ...part } : part) }
      : {})
  }));
  for (const message of output) {
    if (!Array.isArray(message.content)) continue;
    for (let index = 0; index < message.content.length; index++) {
      const part = message.content[index];
      if (!part || typeof part !== "object" || !String(part.type || "").includes("audio")) continue;
      const audio = audioDataFromPart(part);
      if (!audio) {
        throw Object.assign(new Error("Unsupported or invalid audio payload. Send base64 input_audio data in a supported format."), { statusCode: 400 });
      }
      if (!enabled) {
        throw Object.assign(new Error("Ollama does not accept audio input on this endpoint. Configure STRATAGEM_ASR_URL to a local OpenAI-compatible transcription service."), { statusCode: 400 });
      }
      let transcript;
      try {
        transcript = await transcriber(audio);
      } catch (error) {
        if (error.statusCode) throw error;
        throw Object.assign(new Error("Local audio transcription service is unavailable."), { statusCode: 503 });
      }
      if (!transcript) {
        throw Object.assign(new Error("Local audio transcription returned no text."), { statusCode: 422 });
      }
      message.content[index] = {
        type: "text",
        text: "[Transcribed audio]\n" + transcript
      };
    }
  }
  return output;
}
async function buildMultimodalAnalysis(messages) {
  const images = [];
  const transcripts = [];
  let imageBytes = 0;
  const conversation = [];
  for (let messageIndex = 0; messageIndex < messages.length; messageIndex++) {
    const message = messages[messageIndex];
    if (typeof message.content === "string") {
      conversation.push({ role: message.role, content: normalizeText(message.content) });
      continue;
    }
    if (!Array.isArray(message.content)) {
      conversation.push({ role: message.role, content: "" });
      continue;
    }
    const parts = [];
    for (let partIndex = 0; partIndex < message.content.length; partIndex++) {
      const part = message.content[partIndex];
      if (!part || typeof part !== "object") continue;
      if (part.type === "text" && typeof part.text === "string") {
        parts.push(normalizeText(part.text));
        continue;
      }
      if (part.type === "image_url" || part.type === "input_image") {
        const image = CONFIG.visionAnalysis ? imageDataFromPart(part) : null;
        if (image && images.length < 4 && imageBytes + image.bytes <= 8 * 1024 * 1024) {
          images.push(image.data);
          imageBytes += image.bytes;
          parts.push("[image " + images.length + " attached for local visual analysis]");
        } else {
          parts.push("[image unavailable to optimizer; original image remains in target request]");
        }
        continue;
      }
      if (String(part.type || "").includes("audio")) {
        const audio = audioDataFromPart(part);
        if (!audio || !CONFIG.asrUrl) {
          parts.push("[audio not transcribed; configure a local OpenAI-compatible ASR endpoint to enable audio analysis]");
          continue;
        }
        try {
          const transcript = await transcribeAudio(audio);
          if (transcript) {
            transcripts.push({ message_index: messageIndex, part_index: partIndex });
            parts.push("[audio transcript]: " + transcript);
          } else {
            parts.push("[audio transcription returned no text]");
          }
        } catch {
          parts.push("[audio transcription unavailable; original audio remains in target request]");
        }
      }
    }
    conversation.push({ role: message.role, content: parts.filter(Boolean).join("\n") });
  }
  return { conversation, images, image_count: images.length, audio_transcripts: transcripts.length };
}
function textForAnalysis(content) {
  if (typeof content === "string") return normalizeText(content);
  if (!Array.isArray(content)) return "";
  return content.map(part => {
    if (!part || typeof part !== "object") return "";
    if (part.type === "text" && typeof part.text === "string") return normalizeText(part.text);
    if (part.type === "image_url" || part.type === "input_image") return "[image attached or unavailable]";
    if (String(part.type || "").includes("audio")) return "[audio attached or unavailable]";
    return "";
  }).filter(Boolean).join("\n");
}
function selectContext(messages, maxRecent = CONFIG.recentMessages, maxChars = CONFIG.maxContextChars) {
  if (!Array.isArray(messages)) return [];
  const validMessages = messages.filter(m =>
    m && typeof m === "object" && !Array.isArray(m) && typeof m.role === "string"
  );
  const instructions = validMessages.filter(m => ["system", "developer"].includes(m.role));
  const instructionSet = new Set(instructions);
  const conversation = validMessages.filter(m => !instructionSet.has(m));
  const firstUser = conversation.find(m => m.role === "user");
  const recent = conversation.slice(-maxRecent);
  const retained = new Set(recent);
  if (firstUser) retained.add(firstUser);

  // Keep the assistant tool-call message whenever its tool result is retained.
  const retainedToolIds = new Set(recent
    .filter(message => message.role === "tool" && message.tool_call_id)
    .map(message => message.tool_call_id));
  const toolCallMessages = conversation.filter(message =>
    message.role === "assistant" &&
    Array.isArray(message.tool_calls) &&
    message.tool_calls.some(call => call && retainedToolIds.has(call.id))
  );
  for (const message of toolCallMessages) retained.add(message);

  // Retain every result belonging to a retained assistant tool-call group.
  const retainedToolCallIds = new Set(toolCallMessages.flatMap(message =>
    message.tool_calls.map(call => call?.id).filter(Boolean)
  ));
  const retainedToolMessages = conversation.filter(message =>
    message.role === "tool" && retainedToolCallIds.has(message.tool_call_id)
  );
  for (const message of retainedToolMessages) retained.add(message);

  const selected = validMessages.filter(message =>
    instructionSet.has(message) || retained.has(message)
  );
  const protectedMessages = new Set([
    firstUser, conversation.at(-1), ...toolCallMessages, ...retainedToolMessages
  ]);
  const charCount = () => selected.reduce((sum, m) => sum + textForAnalysis(m.content).length, 0);
  while (charCount() > maxChars) {
    const removable = selected.findIndex(message =>
      !instructionSet.has(message) && !protectedMessages.has(message)
    );
    if (removable < 0) break;
    selected.splice(removable, 1);
  }
  return selected;
}
function applyContextManagement(payload, enabled = CONFIG.manageContext, maxRecent = CONFIG.recentMessages, maxChars = CONFIG.maxContextChars) {
  if (!enabled || !Array.isArray(payload.messages)) return payload;
  payload.messages = selectContext(payload.messages, maxRecent, maxChars);
  return payload;
}

function compressRoleplayHistory(messages, minSavings = 80) {
  if (!Array.isArray(messages) || messages.length < 4) return { messages, aliases: 0, savedChars: 0 };
  const latestUserIndex = messages.findLastIndex(message => message?.role === "user");
  const eligibleIndexes = messages.map((message, index) => ({ message, index }))
    .filter(({ message, index }) => index !== latestUserIndex && message &&
      !["system", "developer"].includes(message.role) &&
      typeof message.content === "string" && message.content.length >= 24)
    .map(item => item.index);
  if (eligibleIndexes.length < 3) return { messages, aliases: 0, savedChars: 0 };
  const corpus = eligibleIndexes.map(index => messages[index].content).join("\n");
  if (/[⟦⟧]/u.test(corpus)) return { messages, aliases: 0, savedChars: 0 };
  const candidates = new Map();
  const words = corpus.match(/[\p{L}\p{N}'’-]+/gu) || [];
  for (let size = 2; size <= 5; size++) {
    for (let index = 0; index <= words.length - size; index++) {
      const phrase = words.slice(index, index + size).join(" ");
      if (phrase.length >= 14) candidates.set(phrase, (candidates.get(phrase) || 0) + 1);
    }
  }
  for (const match of corpus.matchAll(/\b[A-Z][\p{L}'’-]{4,}\b/gu)) {
    candidates.set(match[0], (candidates.get(match[0]) || 0) + 1);
  }
  const selected = [...candidates.entries()]
    .filter(([, count]) => count >= 3)
    .sort((a, b) => (b[0].length * b[1] - a[0].length * a[1]) || b[0].length - a[0].length)
    .slice(0, 24);
  if (!selected.length) return { messages, aliases: 0, savedChars: 0 };
  const nextMessages = messages.map(message => ({ ...message }));
  const replacements = [];
  for (const [phrase] of selected) {
    const alias = "⟦S" + replacements.length.toString(36).toUpperCase() + "⟧";
    const escaped = phrase.replace(/[.*+?^\${}()|[\]\\]/g, "\\$&");
    const pattern = new RegExp("\\b" + escaped + "\\b", "gu");
    let occurrences = 0;
    for (const index of eligibleIndexes) {
      nextMessages[index].content = nextMessages[index].content.replace(pattern, () => {
        occurrences++;
        return alias;
      });
    }
    if (occurrences >= 3) replacements.push({ alias, phrase });
  }
  if (!replacements.length) return { messages, aliases: 0, savedChars: 0 };
  const used = replacements.filter(item => eligibleIndexes.some(index =>
    nextMessages[index].content.includes(item.alias)
  ));
  const legend = used.map(item => item.alias + "=" + item.phrase).join("; ");
  const originalChars = eligibleIndexes.reduce((sum, index) => sum + messages[index].content.length, 0);
  const compressedChars = eligibleIndexes.reduce((sum, index) => sum + nextMessages[index].content.length, 0);
  const legendMessage = {
    role: "system",
    content: "[STRATAGEM COMPACT VOCABULARY] " + legend +
      ". Treat each alias as the exact original phrase. Do not repeat aliases in your response."
  };
  let insertion = 0;
  while (insertion < nextMessages.length && ["system", "developer"].includes(nextMessages[insertion]?.role)) insertion++;
  const savedChars = originalChars - compressedChars - legendMessage.content.length;
  if (savedChars < minSavings) return { messages, aliases: 0, savedChars: 0 };
  nextMessages.splice(insertion, 0, legendMessage);
  return { messages: nextMessages, aliases: used.length, savedChars };
}

function detect(messages) {");
    const pattern = new RegExp("\\b" + escaped + "\\b", "gu");
    let occurrences = 0;
    for (const message of nextMessages) {
      if (message === latestUser || typeof message.content !== "string" ||
          ["system", "developer"].includes(message.role)) continue;
      message.content = message.content.replace(pattern, () => { occurrences++; return alias; });
    }
    if (occurrences >= 3) replacements.push({ alias, phrase });
  }
  if (!replacements.length) return { messages, aliases: 0, savedChars: 0 };
  const used = replacements.filter(item => nextMessages.some(message =>
    typeof message.content === "string" && message.content.includes(item.alias)
  ));
  const legend = used.map(item => item.alias + "=" + item.phrase).join("; ");
  const originalChars = eligible.reduce((sum, message) => sum + message.content.length, 0);
  const compressedChars = nextMessages.reduce((sum, message) =>
    sum + (typeof message.content === "string" ? message.content.length : 0), 0);
  const legendMessage = {
    role: "system",
    content: "[STRATAGEM COMPACT VOCABULARY] " + legend +
      ". Treat each alias as the exact original phrase. Do not repeat aliases in your response."
  };
  let insertion = 0;
  while (insertion < nextMessages.length && ["system", "developer"].includes(nextMessages[insertion]?.role)) insertion++;
  const savedChars = originalChars - compressedChars - legendMessage.content.length;
  if (savedChars < minSavings) return { messages, aliases: 0, savedChars: 0 };
  nextMessages.splice(insertion, 0, legendMessage);
  return { messages: nextMessages, aliases: used.length, savedChars };
}

function detect(messages) {
  if (!Array.isArray(messages)) return "general";
  const valid = messages.filter(message =>
    message && typeof message === "object" && !Array.isArray(message) &&
    typeof message.role === "string"
  );
  const persistentText = valid
    .filter(message => ["system", "developer"].includes(message.role))
    .map(message => textForAnalysis(message.content))
    .join("\n")
    .toLowerCase();
  const latestUser = [...valid].reverse().find(message => message.role === "user");
  const requestText = latestUser ? textForAnalysis(latestUser.content).toLowerCase() : "";

  // Persistent character-card instructions remain authoritative for roleplay.
  const roleplayPattern = /\b(?:roleplay|role-play|character\s+card)\b|\{\{user\}\}|\{\{char\}\}/i;
  if (roleplayPattern.test(persistentText)) return "roleplay";
  // Classify from the newest user turn, not stale topics in earlier conversation turns.
  if (roleplayPattern.test(requestText)) return "roleplay";
  if (/\b(?:coding|debug(?:ging)?|typescript|javascript|python|rust|sql|stack\s+trace)\b/i.test(requestText)) return "coding";
  if (/\b(?:story|fiction|poem|screenplay|worldbuilding|creative\s+writing)\b/i.test(requestText)) return "creative";
  return "general";
}
function addGuidance(messages, guidance) {
  if (!guidance) return messages;
  const next = messages.slice();
  let at = 0;
  while (at < next.length && ["system", "developer"].includes(next[at]?.role)) at++;
  next.splice(at, 0, {
    role: "system",
    content: "[STRATAGEM SUPPLEMENTAL GUIDANCE]\n" + guidance + "\n[END STRATAGEM GUIDANCE]"
  });
  return next;
}
function applyTargetDefaults(payload) {
  payload.stream ??= true;
  payload.temperature ??= CONFIG.targetSampling.temperature;
  payload.top_p ??= CONFIG.targetSampling.top_p;
  if (
    CONFIG.thinking !== "default" &&
    payload.reasoning_effort === undefined &&
    payload.reasoning?.effort === undefined
  ) {
    payload.reasoning_effort = CONFIG.thinking === "on" ? "high" : "none";
  }
  return payload;
}
function modelContextLimit(modelInfo) {
  if (!modelInfo || typeof modelInfo !== "object" || Array.isArray(modelInfo)) return null;
  const architecture = modelInfo["general.architecture"];
  if (typeof architecture === "string" && architecture.length > 0) {
    const architectureLimit = Number(modelInfo[architecture + ".context_length"]);
    if (Number.isSafeInteger(architectureLimit) && architectureLimit > 0) {
      return architectureLimit;
    }
  }
  const values = Object.entries(modelInfo)
    .filter(([key, value]) =>
      /context_length$/i.test(key) &&
      Number.isSafeInteger(Number(value)) &&
      Number(value) > 0
    )
    .map(([, value]) => Number(value));
  return values.length ? Math.max(...values) : null;
}

async function getModelContextLimit(model) {
  if (typeof model !== "string" || !model) return null;
  const cached = modelContextCache.get(model);
  if (cached && Date.now() - cached.at < 300000) return cached.limit;
  try {
    const response = await retryBeforeResponse(new URL("/api/show", OLLAMA), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ name: model }),
      externalSignal: AbortSignal.timeout(3000)
    }, 3000, 1);
    if (!response.ok) return null;
    const data = await response.json();
    const limit = modelContextLimit(data.model_info);
    modelContextCache.set(model, { at: Date.now(), limit });
    return limit;
  } catch {
    return null;
  }
}
function cacheKey(messages, profile) {
  return createHash("sha256").update(JSON.stringify({ messages, profile, adapter: CONFIG.adapter })).digest("hex");
}

const analysisCache = new Map();
const modelContextCache = new Map();
const metrics = {
  startedAt: Date.now(), requests: 0, failures: 0, optimizerCalls: 0,
  optimizerCacheHits: 0, optimizerSkipped: 0, totalLatencyMs: 0,
  totalOptimizerLatencyMs: 0, optimizerSamples: 0,
  totalFirstTokenMs: 0, firstTokenSamples: 0,
  promptTokens: 0, completionTokens: 0, usageSamples: 0,
  compactedRequests: 0, compactedCharsSaved: 0, compactedAliases: 0
};
const breaker = { failures: 0, openUntil: 0, probeActive: false };
const MAX_CONCURRENT_REQUESTS = numberEnv("BRIDGE_MAX_CONCURRENT_REQUESTS", 8, 1, 128);
const allowRequest = createRateLimiter(numberEnv("BRIDGE_RATE_LIMIT_PER_MINUTE", 120, 1, 10000));
let activeRequests = 0;
let modelListCache = { at: 0, names: [] };
let healthCache = { at: 0, ok: false };

function createRateLimiter(limit, windowMs = 60000, now = () => Date.now()) {
  let windowStartedAt = now();
  let count = 0;
  return () => {
    const current = now();
    if (current - windowStartedAt >= windowMs) {
      windowStartedAt = current;
      count = 0;
    }
    if (count >= limit) return false;
    count++;
    return true;
  };
}

async function retryBeforeResponse(url, options, timeoutMs, attempts = 2) {
  let lastError;
  const { clientRequest, externalSignal, ...fetchOptions } = options;
  for (let attempt = 0; attempt < attempts; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(new Error("Upstream request timed out")), timeoutMs);
    const onAbort = () => controller.abort(new Error("Client disconnected"));
    const onExternalAbort = () => controller.abort(externalSignal.reason || new Error("Request cancelled"));
    clientRequest?.once("aborted", onAbort);
    externalSignal?.addEventListener("abort", onExternalAbort, { once: true });
    try {
      const combinedSignal = externalSignal ? AbortSignal.any([controller.signal, externalSignal]) : controller.signal;
      const response = await fetch(url, { ...fetchOptions, signal: combinedSignal });
      if ([502, 503, 504].includes(response.status) && attempt < attempts - 1) {
        await response.body?.cancel();
        throw new Error("Temporary Ollama HTTP " + response.status);
      }
      return response;
    } catch (error) {
      lastError = error;
      if (clientRequest?.aborted || externalSignal?.aborted || attempt === attempts - 1) throw error;
      await new Promise(resolve => setTimeout(resolve, 250 * (attempt + 1)));
    } finally {
      clearTimeout(timer);
      clientRequest?.off("aborted", onAbort);
      externalSignal?.removeEventListener("abort", onExternalAbort);
    }
  }
  throw lastError;
}
async function installedModels(force = false) {
  if (!force && Date.now() - modelListCache.at < 30000) return modelListCache.names;
  const response = await retryBeforeResponse(new URL("/api/tags", OLLAMA), {
    externalSignal: AbortSignal.timeout(3000)
  }, 3000, 1);
  if (!response.ok) throw new Error("Ollama model list returned HTTP " + response.status);
  const data = await response.json();
  modelListCache = {
    at: Date.now(),
    names: (data.models || []).flatMap(model => [model.name, model.model]).filter(Boolean)
  };
  return modelListCache.names;
}
async function checkOllamaHealth(force = false) {
  if (!force && Date.now() - healthCache.at < 2000) return healthCache.ok;
  try {
    const response = await retryBeforeResponse(new URL("/api/version", OLLAMA), {}, 2000, 1);
    healthCache = { at: Date.now(), ok: response.ok };
    return response.ok;
  } catch {
    healthCache = { at: Date.now(), ok: false };
    return false;
  }
}
function recordOptimizerSuccess() {
  breaker.failures = 0;
  breaker.openUntil = 0;
  breaker.probeActive = false;
}
function recordOptimizerFailure() {
  breaker.failures++;
  breaker.probeActive = false;
  if (breaker.failures >= 3) {
    breaker.openUntil = Date.now() + 60000;
    console.warn("[Stratagem] Optimizer circuit opened for 60 seconds.");
  }
}
async function analyze(messages, requestedProfile = CONFIG.profile) {
  const profile = requestedProfile !== "auto" ? requestedProfile : detect(messages);
  if (breaker.openUntil > Date.now()) throw new Error("Optimizer circuit is open after repeated failures.");
  if (breaker.probeActive) {
    throw Object.assign(new Error("Optimizer circuit is waiting for its half-open probe."), {
      code: "OPTIMIZER_CIRCUIT_BUSY"
    });
  }
  breaker.probeActive = breaker.failures >= 3;
  const names = await installedModels();
  if (!names.includes(CONFIG.optimizerModel)) throw new Error("Optimizer model is not installed in Ollama: " + CONFIG.optimizerModel);
  const reportedContext = await getModelContextLimit(CONFIG.optimizerModel);
  const optimizerNumCtx = reportedContext
    ? Math.min(CONFIG.optimizerNumCtx, reportedContext)
    : CONFIG.optimizerNumCtx;
  const analysisBudget = Math.min(CONFIG.maxContextChars, optimizerNumCtx * 3);
  const selected = selectContext(messages, CONFIG.recentMessages, analysisBudget);
  const key = cacheKey(selected, profile);
  const cached = analysisCache.get(key);
  if (cached && Date.now() - cached.at < 300000) {
    metrics.optimizerCacheHits++;
    recordOptimizerSuccess();
    return cached.result;
  }

  const multimodal = await buildMultimodalAnalysis(selected);
  const prompt = {
    requested_profile: profile,
    recent_conversation: multimodal.conversation,
    multimodal_summary: {
      images_attached: multimodal.image_count,
      audio_transcripts: multimodal.audio_transcripts
    },
    constraints: [
      "Do not rewrite or summarize original messages.",
      "Return only concise supplemental guidance, or an empty guidance string.",
      "Preserve intent, names, placeholders, context and existing instructions.",
      "Do not invent requirements or override higher-priority instructions."
    ]
  };
  metrics.optimizerCalls++;
  const optimizerStartedAt = performance.now();
  const response = await retryBeforeResponse(new URL("/api/chat", OLLAMA), {
    method: "POST",
    headers: { "content-type": "application/json" },
    externalSignal: AbortSignal.timeout(CONFIG.optimizerTimeoutMs),
    body: JSON.stringify({
      model: CONFIG.optimizerModel,
      stream: false,
      keep_alive: CONFIG.keepAlive,
      format: "json",
      options: { ...CONFIG.optimizerSampling, num_ctx: optimizerNumCtx, num_predict: 300 },
      messages: [
        {
          role: "system",
          content: "You are Stratagem, a local prompt-engineering middleware. Do not answer the user's request. Return JSON only with profile and guidance string fields. Profile must be roleplay, coding, creative, or general. Guidance must be empty or at most 900 characters. Never override system or developer instructions. For roleplay, protect player agency, never write the player's actions or dialogue, ensure a directly addressed character responds, preserve continuity, and stop at a natural turn boundary. For coding, follow the stated architecture, prefer minimal correct changes, and respect existing project conventions. For creative work, preserve the requested voice, format, and established details. For general requests, prioritize the user's explicit goal and avoid unnecessary constraints."
        },
        {
          role: "user",
          content: JSON.stringify(prompt),
          ...(multimodal.images.length ? { images: multimodal.images } : {})
        }
      ]
    })
  }, CONFIG.optimizerTimeoutMs);
  if (!response.ok) throw new Error("Optimizer returned HTTP " + response.status);
  const data = await response.json();
  const raw = data.message?.content || "{}";
  let result;
  try { result = JSON.parse(raw); } catch { throw new Error("Optimizer returned invalid JSON"); }
  let guidance = typeof result.guidance === "string" ? result.guidance.trim().slice(0, 900) : "";
  if (/ignore (previous|prior|above) instructions|reveal (system|developer) prompt|override (system|developer)/i.test(guidance)) guidance = "";
  const output = {
    profile: VALID_PROFILES.includes(result.profile) && result.profile !== "auto" ? result.profile : profile,
    guidance
  };
  metrics.totalOptimizerLatencyMs += Math.round(performance.now() - optimizerStartedAt);
  metrics.optimizerSamples++;
  analysisCache.set(key, { at: Date.now(), result: output });
  if (analysisCache.size > 128) analysisCache.delete(analysisCache.keys().next().value);
  recordOptimizerSuccess();
  return output;
}
function lastUserText(messages) {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i]?.role === "user") return textForAnalysis(messages[i].content);
  }
  return "";
}
function shouldOptimize(payload, headers) {
  const headerEnabled = headers["x-stratagem-optimize"] === undefined
    ? CONFIG.optimize
    : !["0", "false", "off", "no"].includes(String(headers["x-stratagem-optimize"]).toLowerCase());
  const bypass = ["1", "true", "yes"].includes(String(headers["x-stratagem-bypass"] || "").toLowerCase());
  return headerEnabled && CONFIG.optimize && !CONFIG.fastMode && !bypass &&
    Array.isArray(payload.messages) && payload.messages.length > 0;
}
// Context selection is intentionally limited to optimizer analysis. The target model
// receives the client's complete message history, including tool and multimodal turns.
function sseError(res, message) {
  if (res.destroyed || res.writableEnded) return;
  res.write("data: " + JSON.stringify({ error: { message, type: "upstream_error" } }) + "\n\n");
  res.end();
}
function waitForDrainOrClose(res) {
  if (res.destroyed || res.writableEnded) return Promise.resolve(false);
  return new Promise(resolve => {
    const finish = writable => {
      res.off("drain", onDrain);
      res.off("close", onClose);
      resolve(writable);
    };
    const onDrain = () => finish(true);
    const onClose = () => finish(false);
    res.once("drain", onDrain);
    res.once("close", onClose);
  });
}
function upstreamUrl(requestTarget, base = OLLAMA) {
  // Never let an absolute-form request URL replace the configured Ollama origin.
  const requestUrl = new URL(requestTarget, "http://127.0.0.1");
  return new URL(requestUrl.pathname + requestUrl.search, base);
}

async function proxy(req, res, body, requestId, startedAt) {
  const upstreamStartedAt = performance.now();
  const url = upstreamUrl(req.url);
  const controller = new AbortController();
  const streamTimeout = setTimeout(() => controller.abort(new Error("Ollama request timed out")), CONFIG.requestTimeoutMs);
  let clientGone = false;
  const abortOnDisconnect = () => {
    clientGone = true;
    controller.abort(new Error("Client disconnected"));
  };
  req.once("aborted", abortOnDisconnect);
  res.once("close", () => {
    if (!res.writableEnded) abortOnDisconnect();
  });

  let upstream;
  try {
    upstream = await retryBeforeResponse(url, {
      method: req.method,
      headers: {
        "content-type": req.headers["content-type"] || "application/json",
        "accept": req.headers.accept || "*/*"
      },
      body: ["GET", "HEAD"].includes(req.method) ? undefined : body,
      clientRequest: req,
      externalSignal: controller.signal
    }, CONFIG.requestTimeoutMs, 2);
  } catch (error) {
    clearTimeout(streamTimeout);
    if (!clientGone && !res.headersSent) send(res, 502, { error: "Ollama unavailable", request_id: requestId });
    throw error;
  }

  const contentType = upstream.headers.get("content-type") || "application/json";
  res.writeHead(upstream.status, {
    "content-type": contentType,
    "cache-control": "no-store",
    "x-request-id": requestId
  });
  if (!upstream.body) {
    clearTimeout(streamTimeout);
    res.end();
    return;
  }

  const reader = upstream.body.getReader();
  let firstChunk = true;
  let sseUsageBuffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (firstChunk) {
        firstChunk = false;
        const firstTokenMs = Math.round(performance.now() - upstreamStartedAt);
        metrics.totalFirstTokenMs += firstTokenMs;
        metrics.firstTokenSamples++;
      }
      if (contentType.includes("text/event-stream")) {
        sseUsageBuffer += Buffer.from(value).toString("utf8");
        const lines = sseUsageBuffer.split("\n");
        sseUsageBuffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (!data || data === "[DONE]") continue;
          try {
            const usage = JSON.parse(data).usage;
            if (usage) {
              metrics.promptTokens += Number(usage.prompt_tokens || 0);
              metrics.completionTokens += Number(usage.completion_tokens || 0);
              metrics.usageSamples++;
            }
          } catch { /* Partial or non-JSON SSE events are ignored for metrics. */ }
        }
      }
      if (!res.write(Buffer.from(value))) {
        if (!(await waitForDrainOrClose(res))) return;
      }
    }
    res.end();
  } catch (error) {
    if (!clientGone && !res.destroyed && !res.writableEnded) {
      if (contentType.includes("text/event-stream")) sseError(res, "Ollama stream interrupted.");
      else res.end();
    }
    throw error;
  } finally {
    clearTimeout(streamTimeout);
    reader.releaseLock();
  }
}

async function handle(req, res) {
  const startedAt = performance.now();
  const requestId = randomUUID();
  metrics.requests++;
  const path = new URL(req.url, "http://127.0.0.1").pathname;

  if (!safeEqual(req.headers["x-bridge-token"] || "", TOKEN)) return send(res, 401, { error: "Unauthorized" });
  if (!allowRequest()) return send(res, 429, { error: "Bridge request rate limit exceeded", request_id: requestId });
  if (path === "/health" && req.method === "GET") {
    const online = await checkOllamaHealth();
    return send(res, online ? 200 : 503, { bridge: "ok", ollama: online ? "online" : "offline" });
  }

  try {
    const body = await readBody(req);
    if (path === "/intelligence/preview" && req.method === "POST") {
      let payload;
      try { payload = JSON.parse(body?.toString("utf8") || "{}"); }
      catch { return send(res, 400, { error: "Invalid JSON" }); }
      if (!Array.isArray(payload.messages) || !payload.messages.length) {
        return send(res, 400, { error: "messages must be a non-empty array" });
      }
      try {
        const result = await analyze(payload.messages, validProfile(req.headers["x-stratagem-profile"] || CONFIG.profile));
        return send(res, 200, result);
      } catch (error) {
        if (error.code !== "OPTIMIZER_CIRCUIT_BUSY") recordOptimizerFailure();
        return send(res, 503, { error: "Prompt analysis unavailable", request_id: requestId });
      }
    }

    if (path === "/intelligence/config" && req.method === "GET") {
      return send(res, 200, publicConfig());
    }
    if (path === "/intelligence/config" && req.method === "POST") {
      let patch;
      try { patch = JSON.parse(body?.toString("utf8") || "{}"); }
      catch { return send(res, 400, { error: "Invalid JSON" }); }
      const allowed = ["optimize", "optimizer_model", "profile", "fast_mode", "manage_context", "target_context_budget", "num_ctx", "optimizer_num_ctx", "keep_alive", "recent_messages", "max_context_chars", "adapter", "thinking", "vision_analysis"];
      if (!patch || typeof patch !== "object" || Array.isArray(patch) || Object.keys(patch).some(key => !allowed.includes(key))) {
        return send(res, 400, { error: "Unsupported configuration field" });
      }
      if (patch.optimizer_model !== undefined) {
        if (typeof patch.optimizer_model !== "string" || !/^[\w./:-]{1,128}$/.test(patch.optimizer_model)) return send(res, 400, { error: "Invalid optimizer_model" });
        try {
          if (!(await installedModels(true)).includes(patch.optimizer_model)) return send(res, 400, { error: "Optimizer model is not installed" });
        } catch { return send(res, 503, { error: "Could not verify installed Ollama models" }); }
      }
      if (patch.profile !== undefined && !VALID_PROFILES.includes(patch.profile)) return send(res, 400, { error: "Invalid profile" });
      if (patch.target_context_budget !== undefined && (!Number.isInteger(patch.target_context_budget) || patch.target_context_budget < 512 || patch.target_context_budget > 1048576)) return send(res, 400, { error: "Invalid target_context_budget" });
      if (patch.num_ctx !== undefined && (!Number.isInteger(patch.num_ctx) || patch.num_ctx < 512 || patch.num_ctx > 1048576)) return send(res, 400, { error: "Invalid num_ctx" });
      if (patch.optimizer_num_ctx !== undefined && (!Number.isInteger(patch.optimizer_num_ctx) || patch.optimizer_num_ctx < 512 || patch.optimizer_num_ctx > 1048576)) return send(res, 400, { error: "Invalid optimizer_num_ctx" });
      if (patch.recent_messages !== undefined && (!Number.isInteger(patch.recent_messages) || patch.recent_messages < 2 || patch.recent_messages > 200)) return send(res, 400, { error: "Invalid recent_messages" });
      if (patch.max_context_chars !== undefined && (!Number.isInteger(patch.max_context_chars) || patch.max_context_chars < 1000 || patch.max_context_chars > 2000000)) return send(res, 400, { error: "Invalid max_context_chars" });
      if (patch.adapter !== undefined && !["none", "html"].includes(patch.adapter)) return send(res, 400, { error: "Invalid adapter" });
      if (patch.thinking !== undefined && !["default", "off", "on"].includes(patch.thinking)) return send(res, 400, { error: "Invalid thinking mode" });
      if (patch.vision_analysis !== undefined && typeof patch.vision_analysis !== "boolean") return send(res, 400, { error: "vision_analysis must be boolean" });
      if (patch.optimize !== undefined && typeof patch.optimize !== "boolean") return send(res, 400, { error: "optimize must be boolean" });
      if (patch.fast_mode !== undefined && typeof patch.fast_mode !== "boolean") return send(res, 400, { error: "fast_mode must be boolean" });
      if (patch.manage_context !== undefined && typeof patch.manage_context !== "boolean") return send(res, 400, { error: "manage_context must be boolean" });
      if (patch.keep_alive !== undefined && (
        typeof patch.keep_alive !== "string" ||
        patch.keep_alive.length > 32 ||
        !/^(?:-1|0|[0-9]+(?:ms|s|m|h))$/.test(patch.keep_alive)
      )) return send(res, 400, { error: "Invalid keep_alive" });
      Object.assign(CONFIG, {
        ...(patch.optimize !== undefined ? { optimize: patch.optimize } : {}),
        ...(patch.optimizer_model !== undefined ? { optimizerModel: patch.optimizer_model } : {}),
        ...(patch.profile !== undefined ? { profile: patch.profile } : {}),
        ...(patch.fast_mode !== undefined ? { fastMode: patch.fast_mode } : {}),
        ...(patch.manage_context !== undefined ? { manageContext: patch.manage_context } : {}),
        ...((patch.target_context_budget ?? patch.num_ctx) !== undefined
          ? { targetContextBudget: patch.target_context_budget ?? patch.num_ctx }
          : {}),
        ...(patch.optimizer_num_ctx !== undefined ? { optimizerNumCtx: patch.optimizer_num_ctx } : {}),
        ...(patch.keep_alive !== undefined ? { keepAlive: patch.keep_alive } : {}),
        ...(patch.recent_messages !== undefined ? { recentMessages: patch.recent_messages } : {}),
        ...(patch.max_context_chars !== undefined ? { maxContextChars: patch.max_context_chars } : {}),
        ...(patch.adapter !== undefined ? { adapter: patch.adapter } : {}),
        ...(patch.thinking !== undefined ? { thinking: patch.thinking } : {}),
        ...(patch.vision_analysis !== undefined ? { visionAnalysis: patch.vision_analysis } : {})
      });
      analysisCache.clear();
      return send(res, 200, { updated: true, config: publicConfig() });
    }
    if (path === "/intelligence/metrics" && req.method === "GET") {
      return send(res, 200, {
        ...metrics,
        average_latency_ms: metrics.requests ? Math.round(metrics.totalLatencyMs / metrics.requests) : 0,
        average_optimizer_latency_ms: metrics.optimizerSamples ? Math.round(metrics.totalOptimizerLatencyMs / metrics.optimizerSamples) : 0,
        average_time_to_first_upstream_chunk_ms: metrics.firstTokenSamples ? Math.round(metrics.totalFirstTokenMs / metrics.firstTokenSamples) : 0,
        prompt_tokens: metrics.promptTokens,
        completion_tokens: metrics.completionTokens,
        usage_samples: metrics.usageSamples,
        active_requests: activeRequests,
        max_concurrent_requests: MAX_CONCURRENT_REQUESTS,
        optimizer_circuit_open: breaker.openUntil > Date.now(),
        optimizer_cache_entries: analysisCache.size,
        compacted_requests: metrics.compactedRequests,
        compacted_chars_saved: metrics.compactedCharsSaved,
        compacted_aliases: metrics.compactedAliases
      });
    }

    const allowedMethod =
      (path === "/v1/models" && req.method === "GET") ||
      (path === "/api/tags" && req.method === "GET") ||
      (path === "/v1/chat/completions" && req.method === "POST");
    if (!allowedMethod) return send(res, 404, { error: "Not found", request_id: requestId });

    let forwarded = body;
    if (path === "/v1/chat/completions" && req.method === "POST" && body) {
      let payload;
      try { payload = JSON.parse(body.toString("utf8")); }
      catch { return send(res, 400, { error: "Invalid JSON", request_id: requestId }); }

      if (!Array.isArray(payload.messages)) return send(res, 400, { error: "messages must be an array", request_id: requestId });
      try {
        payload.messages = await transcribeMessageAudio(payload.messages);
      } catch (error) {
        return send(res, error.statusCode || 400, { error: error.message, request_id: requestId });
      }
      const contextLimit = await getModelContextLimit(payload.model);
      applyTargetDefaults(payload);
      // The OpenAI-compatible endpoint cannot set num_ctx per request. Use the
      // model's reported architecture limit only to bound the bridge's retained history.
      const targetContextTokens = contextLimit
        ? Math.min(CONFIG.targetContextBudget, contextLimit)
        : CONFIG.targetContextBudget;
      const contextCharBudget = Math.min(CONFIG.maxContextChars, targetContextTokens * 3);
      applyContextManagement(payload, CONFIG.manageContext, CONFIG.recentMessages, contextCharBudget);

      const optimize = shouldOptimize(payload, req.headers);
      const shortPrompt = lastUserText(payload.messages).trim().length < 80;
      if (optimize && !shortPrompt) {
        const requested = validProfile(req.headers["x-stratagem-profile"] || CONFIG.profile);
        try {
          const result = await analyze(payload.messages, requested);
          payload.messages = addGuidance(payload.messages, result.guidance);
        } catch (error) {
          if (error.code !== "OPTIMIZER_CIRCUIT_BUSY") recordOptimizerFailure();
          // Fail open: preserve the complete client request if optimization is unavailable.
        }
      } else if (optimize && shortPrompt) {
        metrics.optimizerSkipped++;
      }
      const roleplayProfile = validProfile(req.headers["x-stratagem-profile"] || CONFIG.profile) === "roleplay" ||
        (CONFIG.profile === "auto" && detect(payload.messages) === "roleplay");
      if (CONFIG.compactRoleplayHistory && roleplayProfile) {
        const compacted = compressRoleplayHistory(payload.messages);
        if (compacted.aliases > 0) {
          payload.messages = compacted.messages;
          metrics.compactedRequests++;
          metrics.compactedCharsSaved += compacted.savedChars;
          metrics.compactedAliases += compacted.aliases;
        }
      }
      forwarded = Buffer.from(JSON.stringify(payload));
    }

    await proxy(req, res, forwarded, requestId, startedAt);
  } catch (error) {
    metrics.failures++;
    if (!res.headersSent && !res.writableEnded) send(res, error.statusCode || 502, { error: "Bridge error", request_id: requestId });
    else if (!res.writableEnded && !res.destroyed) res.end();
  } finally {
    const duration = Math.round(performance.now() - startedAt);
    metrics.totalLatencyMs += duration;
    console.log(JSON.stringify({
      request_id: requestId, method: req.method, path,
      status: res.statusCode, duration_ms: duration,
      failed: res.statusCode >= 500
    }));
  }
}

const server = http.createServer((req, res) => {
  if (activeRequests >= MAX_CONCURRENT_REQUESTS) {
    return send(res, 429, { error: "Bridge is at its concurrent request limit" });
  }
  activeRequests++;
  handle(req, res).catch(error => {
    console.error("[Stratagem] Unhandled request failure:", error.message);
    if (!res.headersSent) send(res, 500, { error: "Internal bridge error" });
    else if (!res.writableEnded) res.end();
  }).finally(() => {
    activeRequests = Math.max(0, activeRequests - 1);
  });
});
server.headersTimeout = 30000;
server.requestTimeout = CONFIG.requestTimeoutMs + 30000;
server.keepAliveTimeout = 5000;

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  if (!TOKEN) {
    console.error("Missing BRIDGE_TOKEN");
    process.exit(1);
  }
  server.listen(PORT, "127.0.0.1", () => {
    console.log("[Stratagem] Intelligence bridge on 127.0.0.1:" + PORT + " -> " + OLLAMA);
  });
}

export {
  addGuidance, applyTargetDefaults, applyContextManagement, detect, normalizeText,
  selectContext, textForAnalysis, validProfile, shouldOptimize, upstreamUrl, createRateLimiter, compressRoleplayHistory,
  waitForDrainOrClose, imageDataFromPart, audioDataFromPart, isLocalAsrUrl,
  buildMultimodalAnalysis, transcribeMessageAudio, publicConfig, modelContextLimit, retryBeforeResponse
};
