import test from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import {
  addGuidance, applyTargetDefaults, applyContextManagement, detect, normalizeText,
  selectContext, textForAnalysis, upstreamUrl, createRateLimiter, waitForDrainOrClose,
  imageDataFromPart, audioDataFromPart, isLocalAsrUrl, buildMultimodalAnalysis, transcribeMessageAudio,
  publicConfig, modelContextLimit, retryBeforeResponse, compressRoleplayHistory
} from "./bridge.mjs";

test("compact roleplay tokenizer replaces repeated phrases but preserves instructions and latest user turn", () => {
  const phrase = "Captain Eleanor Vance";
  const messages = [
    { role: "system", content: "Persistent character card and scenario." },
    { role: "user", content: phrase + " enters the observatory. " + "The silver observatory is quiet. ".repeat(3) },
    { role: "assistant", content: phrase + " examines the star charts. " + "The silver observatory is quiet. ".repeat(3) },
    { role: "user", content: phrase + " discovers a hidden letter. " + "The silver observatory is quiet. ".repeat(3) },
    { role: "assistant", content: phrase + " reads the letter aloud. " + "The silver observatory is quiet. ".repeat(3) },
    { role: "user", content: "What does " + phrase + " do next?" }
  ];
  const result = compressRoleplayHistory(messages, 20);
  assert.ok(result.aliases > 0);
  assert.ok(result.savedChars >= 20);
  assert.equal(result.messages[0].content, messages[0].content);
  assert.equal(result.messages.at(-1).content, messages.at(-1).content);
  assert.ok(result.messages.some(message => message.role !== "system" &&
    typeof message.content === "string" && /⟦S[0-9A-Z]+⟧/.test(message.content)
  ));
  assert.ok(result.messages.some(message =>
    message.role === "system" && message.content.includes("[STRATAGEM COMPACT VOCABULARY]")
  ));
  assert.ok(!result.messages.filter(message =>
    message.role !== "system" || !message.content.includes("[STRATAGEM COMPACT VOCABULARY]")
  ).some(message => typeof message.content === "string" &&
    message.content.includes(phrase) && message.role !== "system"
  ));
});

test("compact roleplay tokenizer leaves short or low-repetition histories untouched", () => {
  const messages = [
    { role: "system", content: "Character card" },
    { role: "user", content: "A short old turn." },
    { role: "assistant", content: "A different short response." },
    { role: "user", content: "Continue." }
  ];
  const result = compressRoleplayHistory(messages);
  assert.equal(result.aliases, 0);
  assert.equal(result.messages, messages);
});

test("context selection preserves system instructions and first user turn", () => {
  const messages = [
    { role: "system", content: "Character card and scenario" },
    { role: "user", content: "First user message" },
    ...Array.from({ length: 10 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: "Turn " + i }))
  ];
  const selected = selectContext(messages, 4, 10000);
  assert.equal(selected[0].content, "Character card and scenario");
  assert.ok(selected.some(m => m.content === "First user message"));
  assert.ok(selected.some(m => m.content === "Turn 9"));
  assert.ok(!selected.some(m => m.content === "Turn 2"));
});

test("context selection removes whole middle messages rather than truncating them", () => {
  const messages = [
    { role: "system", content: "system" },
    { role: "user", content: "first" },
    { role: "assistant", content: "middle".repeat(100) },
    { role: "user", content: "recent" }
  ];
  const selected = selectContext(messages, 4, 80);
  assert.deepEqual(selected.map(m => m.content), ["system", "first", "recent"]);
});

test("profile detection uses the latest user request instead of stale conversation topics", () => {
  assert.equal(detect([
    { role: "user", content: "Help debug this Rust stack trace" },
    { role: "assistant", content: "We can fix the Rust issue." },
    { role: "user", content: "Write a poem about a lighthouse" }
  ]), "creative");
  assert.equal(detect([
    { role: "user", content: "Let's roleplay a fantasy scene" },
    { role: "assistant", content: "The scene begins." },
    { role: "user", content: "Help debug this TypeScript error" }
  ]), "coding");
});

test("automatic profile keywords do not match incidental substrings", () => {
  assert.equal(detect([{ role: "user", content: "I'm frustrated with this setup" }]), "general");
  assert.equal(detect([{ role: "user", content: "Decoding this audio is taking too long" }]), "general");
  assert.equal(detect([{ role: "user", content: "The thrust of the argument is unclear" }]), "general");
  assert.equal(detect([{ role: "user", content: "Help me debug this Rust code" }]), "coding");
});

test("persistent character-card instructions keep the roleplay profile", () => {
  assert.equal(detect([
    { role: "system", content: "Character card for roleplay {{char}}" },
    { role: "user", content: "Continue the scene" }
  ]), "roleplay");
});

test("profile detection safely handles malformed and empty message arrays", () => {
  assert.equal(detect(null), "general");
  assert.equal(detect([null, "invalid", { role: "assistant", content: "Rust and Python" }]), "general");
});
test("HTML adapter removes tags but retains text and line breaks", () => {
  assert.equal(normalizeText("<p>Hello <b>world</b></p><script>bad()</script>", "html"), "Hello world");
  assert.equal(normalizeText("**markdown**", "none"), "**markdown**");
});

test("text-only analysis marks multimodal inputs without exposing payloads", () => {
  const text = textForAnalysis([
    { type: "text", text: "Describe this" },
    { type: "image_url", image_url: { url: "data:image/png;base64,secret" } }
  ]);
  assert.match(text, /Describe this/);
  assert.match(text, /\[image attached or unavailable\]/);
  assert.doesNotMatch(text, /base64/);
});

test("guidance is inserted after system/developer instructions", () => {
  const messages = [
    { role: "system", content: "system" },
    { role: "developer", content: "developer" },
    { role: "user", content: "hello" }
  ];
  const result = addGuidance(messages, "Stay in character");
  assert.equal(result[2].role, "system");
  assert.match(result[2].content, /Stay in character/);
  assert.equal(result[3].content, "hello");
});

test("target defaults use supported OpenAI fields and preserve client values", () => {
  const payload = { model: "local-model", temperature: 0.4, top_p: 0.7, stream: false };
  applyTargetDefaults(payload);
  assert.equal(payload.stream, false);
  assert.equal(payload.temperature, 0.4);
  assert.equal(payload.top_p, 0.7);
  assert.equal(payload.keep_alive, undefined);
  assert.equal(payload.options, undefined);

  const defaults = { model: "local-model" };
  applyTargetDefaults(defaults);
  assert.equal(defaults.stream, true);
  assert.equal(defaults.temperature, 0.8);
  assert.equal(defaults.top_p, 0.9);
  assert.equal(defaults.options, undefined);
});


test("history selection retains tool messages in the recent window", () => {
  const messages = [
    { role: "system", content: "system" },
    { role: "user", content: "initial" },
    { role: "assistant", content: "calling tool", tool_calls: [{ id: "call-1" }] },
    { role: "tool", tool_call_id: "call-1", content: "tool result" },
    { role: "assistant", content: "final answer" }
  ];
  const selected = selectContext(messages, 3, 10000);
  assert.ok(selected.some(m => m.role === "tool" && m.content === "tool result"));
  assert.ok(selected.some(m => m.tool_calls));
});


test("target context management keeps instructions, first user turn, and recent history", () => {
  const messages = [
    { role: "system", content: "Character card" },
    { role: "user", content: "Opening scene" },
    ...Array.from({ length: 40 }, (_, index) => ({
      role: index % 2 ? "assistant" : "user",
      content: "Turn " + index
    }))
  ];
  const payload = { model: "local-model", messages };
  applyContextManagement(payload, true, 4, 10000);
  assert.equal(payload.messages[0].content, "Character card");
  assert.ok(payload.messages.some(message => message.content === "Opening scene"));
  assert.ok(payload.messages.some(message => message.content === "Turn 39"));
  assert.ok(!payload.messages.some(message => message.content === "Turn 0"));
  assert.ok(!payload.messages.some(message => message.content === "Turn 20"));
});

test("target context management can be disabled without changing the request", () => {
  const messages = [
    { role: "system", content: "Instructions" },
    { role: "user", content: "First" },
    ...Array.from({ length: 10 }, (_, index) => ({ role: "assistant", content: "Turn " + index }))
  ];
  const payload = { messages };
  applyContextManagement(payload, false, 2, 10000);
  assert.equal(payload.messages, messages);
  assert.equal(payload.messages.length, 12);
});

test("target defaults do not inject unsupported Ollama native options", () => {
  const payload = { model: "local-model" };
  applyTargetDefaults(payload);
  assert.equal("options" in payload, false);
  assert.equal("num_ctx" in payload, false);
  assert.equal("keep_alive" in payload, false);
});

test("absolute-form request URLs cannot redirect the bridge away from Ollama", () => {
  const target = upstreamUrl(
    "https://attacker.example/v1/chat/completions?stream=true",
    "http://127.0.0.1:11434"
  );
  assert.equal(target.origin, "http://127.0.0.1:11434");
  assert.equal(target.pathname, "/v1/chat/completions");
  assert.equal(target.search, "?stream=true");
});

test("network-path request URLs cannot replace the configured Ollama host", () => {
  const target = upstreamUrl("//attacker.example/api/tags", "http://127.0.0.1:11434");
  assert.equal(target.origin, "http://127.0.0.1:11434");
  assert.equal(target.pathname, "/api/tags");
});


test("optimizer context selection ignores malformed entries without mutating caller history", () => {
  const messages = [
    { role: "system", content: "System instructions" },
    null,
    "not a message",
    { role: "user", content: "Valid user message" }
  ];
  const original = structuredClone(messages);
  const selected = selectContext(messages, 4, 10000);
  assert.deepEqual(selected.map(message => message.content), [
    "System instructions",
    "Valid user message"
  ]);
  assert.deepEqual(messages, original);
});


test("authenticated request rate limiter resets after its window", () => {
  let now = 1000;
  const allow = createRateLimiter(2, 60000, () => now);
  assert.equal(allow(), true);
  assert.equal(allow(), true);
  assert.equal(allow(), false);
  now += 60000;
  assert.equal(allow(), true);
});


test("context selection retains a tool call when its result falls inside the recent window", () => {
  const messages = [
    { role: "system", content: "system" },
    { role: "user", content: "initial" },
    { role: "assistant", content: "calling tool", tool_calls: [{ id: "call-1" }] },
    { role: "tool", tool_call_id: "call-1", content: "tool result" },
    { role: "assistant", content: "final answer" }
  ];
  const selected = selectContext(messages, 2, 10000);
  assert.ok(selected.some(message => message.tool_calls?.some(call => call.id === "call-1")));
  assert.ok(selected.some(message => message.role === "tool" && message.tool_call_id === "call-1"));
});


test("context selection keeps all results for a retained multi-tool call", () => {
  const messages = [
    { role: "system", content: "system" },
    { role: "user", content: "initial" },
    {
      role: "assistant",
      content: "calling tools",
      tool_calls: [{ id: "call-a" }, { id: "call-b" }]
    },
    { role: "tool", tool_call_id: "call-a", content: "result a" },
    { role: "tool", tool_call_id: "call-b", content: "result b" },
    { role: "assistant", content: "final answer" }
  ];
  const selected = selectContext(messages, 2, 10000);
  assert.ok(selected.some(message => message.tool_call_id === "call-a"));
  assert.ok(selected.some(message => message.tool_call_id === "call-b"));
  assert.ok(selected.some(message => message.tool_calls?.length === 2));
});


test("context selection preserves the original order of late system and developer messages", () => {
  const messages = [
    { role: "system", content: "initial system" },
    { role: "user", content: "first user" },
    { role: "assistant", content: "old middle turn" },
    { role: "developer", content: "later developer instruction" },
    { role: "assistant", content: "recent turn" },
    { role: "user", content: "latest user turn" }
  ];
  const selected = selectContext(messages, 1, 10000);
  assert.deepEqual(selected.map(message => message.content), [
    "initial system",
    "first user",
    "later developer instruction",
    "latest user turn"
  ]);
});


test("stream backpressure wait resolves when the client disconnects", async () => {
  const response = new EventEmitter();
  response.destroyed = false;
  response.writableEnded = false;
  const waiting = waitForDrainOrClose(response);
  response.emit("close");
  assert.equal(await waiting, false);
});

test("stream backpressure wait resolves when the response drains", async () => {
  const response = new EventEmitter();
  response.destroyed = false;
  response.writableEnded = false;
  const waiting = waitForDrainOrClose(response);
  response.emit("drain");
  assert.equal(await waiting, true);
});


test("optimizer extracts base64 image data without fetching remote image URLs", () => {
  const base64 = Buffer.from("small-image").toString("base64");
  const image = imageDataFromPart({
    type: "image_url",
    image_url: { url: "data:image/png;base64," + base64 }
  });
  assert.equal(image.mime, "image/png");
  assert.equal(image.data, base64);
  assert.equal(imageDataFromPart({
    type: "image_url",
    image_url: { url: "https://example.com/image.png" }
  }), null);
});

test("optimizer rejects malformed, unsupported, and oversized image data", () => {
  assert.equal(imageDataFromPart({ type: "input_image", image_url: "data:text/plain;base64,SGk=" }), null);
  assert.equal(imageDataFromPart({ type: "input_image", image_url: "data:image/png;base64,not base64!" }), null);
  const huge = Buffer.alloc(5 * 1024 * 1024 + 1).toString("base64");
  assert.equal(imageDataFromPart({
    type: "image_url",
    image_url: { url: "data:image/png;base64," + huge }
  }), null);
});

test("audio input is accepted only as bounded base64 data", () => {
  const data = Buffer.from("audio").toString("base64");
  assert.equal(audioDataFromPart({ type: "input_audio", input_audio: { data, format: "wav" } }).format, "wav");
  assert.equal(audioDataFromPart({ type: "input_audio", input_audio: { data: "https://example.com/audio.wav", format: "wav" } }), null);
  assert.equal(isLocalAsrUrl("http://127.0.0.1:9000"), true);
  assert.equal(isLocalAsrUrl("https://asr.example.com"), false);
});

test("multimodal optimizer payload attaches images and labels audio as unavailable without local ASR", async () => {
  const base64 = Buffer.from("small-image").toString("base64");
  const result = await buildMultimodalAnalysis([{
    role: "user",
    content: [
      { type: "text", text: "Describe this." },
      { type: "image_url", image_url: { url: "data:image/png;base64," + base64 } },
      { type: "input_audio", input_audio: { data: Buffer.from("audio").toString("base64"), format: "wav" } }
    ]
  }]);
  assert.equal(result.image_count, 1);
  assert.deepEqual(result.images, [base64]);
  assert.match(result.conversation[0].content, /image 1 attached/);
  assert.match(result.conversation[0].content, /configure a local OpenAI-compatible ASR endpoint/);
});


test("target audio is transcribed to text before forwarding to Ollama", async () => {
  const original = [{
    role: "user",
    content: [{
      type: "input_audio",
      input_audio: { data: Buffer.from("audio").toString("base64"), format: "wav" }
    }]
  }];
  const result = await transcribeMessageAudio(original, async () => "Turn left at the next street.", true);
  assert.deepEqual(result[0].content, [{
    type: "text",
    text: "[Transcribed audio]\nTurn left at the next street."
  }]);
  assert.equal(original[0].content[0].type, "input_audio");
});

test("audio requests fail clearly when no local ASR endpoint is configured", async () => {
  const messages = [{
    role: "user",
    content: [{
      type: "input_audio",
      input_audio: { data: Buffer.from("audio").toString("base64"), format: "wav" }
    }]
  }];
  await assert.rejects(
    () => transcribeMessageAudio(messages, async () => "never called", false),
    error => error.statusCode === 400 && /STRATAGEM_ASR_URL/.test(error.message)
  );
});


test("audio requests report a service error when configured local ASR is unavailable", async () => {
  const messages = [{
    role: "user",
    content: [{
      type: "input_audio",
      input_audio: { data: Buffer.from("audio").toString("base64"), format: "wav" }
    }]
  }];
  await assert.rejects(
    () => transcribeMessageAudio(messages, async () => { throw new Error("connection refused"); }, true),
    error => error.statusCode === 503 && /transcription service is unavailable/.test(error.message)
  );
});


test("request deadline remains active while consuming a stalled JSON response body", async () => {
  const server = (await import("node:http")).createServer((_request, response) => {
    response.writeHead(200, { "content-type": "application/json" });
    response.flushHeaders();
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  try {
    const address = server.address();
    const response = await retryBeforeResponse(
      `http://127.0.0.1:${address.port}/stalled-json`,
      { externalSignal: AbortSignal.timeout(1500) },
      5000,
      1
    );
    await assert.rejects(() => response.json(), error =>
      error.name === "TimeoutError" || error.name === "AbortError"
    );
  } finally {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("model context limit prefers the model architecture over unrelated encoder metadata", () => {
  assert.equal(modelContextLimit({
    "general.architecture": "llama",
    "llama.context_length": 8192,
    "clip.vision.context_length": 131072
  }), 8192);
});

test("model context limit falls back to available positive metadata", () => {
  assert.equal(modelContextLimit({
    "clip.vision.context_length": 4096,
    "encoder.context_length": 8192
  }), 8192);
  assert.equal(modelContextLimit({ "llama.context_length": 0 }), null);
  assert.equal(modelContextLimit(null), null);
});

test("public Intelligence configuration never exposes local ASR credentials or endpoint details", () => {
  const config = {
    optimize: true,
    optimizerModel: "qwen3.5:9b",
    profile: "auto",
    fastMode: false,
    manageContext: true,
    targetContextBudget: 8192,
    optimizerNumCtx: 8192,
    keepAlive: "10m",
    recentMessages: 24,
    maxContextChars: 24000,
    adapter: "none",
    thinking: "default",
    visionAnalysis: true,
    asrUrl: "http://127.0.0.1:9000",
    asrToken: "must-never-be-returned"
  };
  const result = publicConfig(config);
  assert.equal(result.audio_transcription, true);
  assert.equal("asrToken" in result, false);
  assert.equal("asrUrl" in result, false);
  assert.equal(JSON.stringify(result).includes("must-never-be-returned"), false);
});
