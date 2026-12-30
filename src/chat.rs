//! Chat data, local chat history, streaming requests and a small Markdown
//! reader for the desktop chat window.
//!
//! Everything here stays on this computer: chats are JSON files in the app's
//! data folder and requests only go to the configured local Stratagem server.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The native server's model id (see model/stratagem_model/serve.py).
pub const MODEL_ID: &str = "stratagem-native";
/// Matches MAX_IMAGES_PER_REQUEST and MAX_FILES_PER_REQUEST in serve.py.
pub const MAX_IMAGES: usize = 6;
pub const MAX_FILES: usize = 16;
/// Per-file limit; the server refuses request bodies over 24 MiB.
pub const MAX_ATTACHMENT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Attachment {
    pub name: String,
    pub mime: String,
    /// Base64 file contents (no `data:` prefix).
    pub data: String,
    pub is_image: bool,
}

impl Attachment {
    pub fn from_bytes(name: &str, bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err(format!("{name} is empty"));
        }
        if bytes.len() > MAX_ATTACHMENT_BYTES {
            return Err(format!("{name} is larger than 8 MB"));
        }
        let mime = mime_for(name).to_owned();
        let is_image = mime.starts_with("image/");
        Ok(Self { name: name.to_owned(), mime, data: base64_encode(bytes), is_image })
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "file".to_owned());
        let bytes = fs::read(path).map_err(|error| format!("Could not read {name}: {error}"))?;
        Self::from_bytes(&name, &bytes)
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.data)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub text: String,
    #[serde(default)]
    pub attachments: Vec<Attachment>,
    /// Set on assistant messages that hold an error instead of an answer.
    /// These are shown in the chat but never sent back to the model.
    #[serde(default)]
    pub error: bool,
    /// On an assistant message: the tools Stratagem asked to use.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// On a `tool` message: which call this is the result of.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub call_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tool_name: String,
    /// On an assistant message: where the app looked things up before it
    /// answered (files, chats, notes), shown under the answer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub looked_up: Vec<String>,
}

/// One tool Stratagem asked to use.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

impl ChatMessage {
    fn plain(role: &str, text: String) -> Self {
        Self {
            role: role.to_owned(),
            text,
            attachments: Vec::new(),
            error: false,
            tool_calls: Vec::new(),
            call_id: String::new(),
            tool_name: String::new(),
            looked_up: Vec::new(),
        }
    }

    pub fn user(text: impl Into<String>, attachments: Vec<Attachment>) -> Self {
        Self { attachments, ..Self::plain("user", text.into()) }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self::plain("assistant", text.into())
    }

    /// The result of one tool call, sent back to the model.
    pub fn tool_result(call: &ToolCall, text: impl Into<String>) -> Self {
        Self { call_id: call.id.clone(), tool_name: call.name.clone(), ..Self::plain("tool", text.into()) }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub messages: Vec<ChatMessage>,
    /// Notes Stratagem saved with `remember` (or the user typed) for this chat.
    #[serde(default)]
    pub memory: Vec<String>,
}

impl Conversation {
    pub fn new() -> Self {
        let now = now_secs();
        Self {
            id: uuid::Uuid::new_v4().simple().to_string(),
            title: "New chat".to_owned(),
            created: now,
            updated: now,
            messages: Vec::new(),
            memory: Vec::new(),
        }
    }

    /// The name the app gives a chat on its own: the first thing the user asked.
    pub fn auto_title(&self) -> Option<String> {
        let first = self.messages.iter().find(|message| message.role == "user")?;
        let source = if first.text.trim().is_empty() {
            first.attachments.first().map(|file| file.name.as_str()).unwrap_or("")
        } else {
            first.text.as_str()
        };
        let title = make_title(source);
        (!title.is_empty()).then_some(title)
    }

    /// Names the chat after the first thing the user asked.
    pub fn refresh_title(&mut self) {
        if self.title != "New chat" {
            return;
        }
        if let Some(title) = self.auto_title() {
            self.title = title;
        }
    }
}

impl Default for Conversation {
    fn default() -> Self {
        Self::new()
    }
}

pub fn make_title(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut title: String = flat.chars().take(42).collect();
    if flat.chars().count() > 42 {
        title = title.trim_end().to_owned() + "…";
    }
    title
}

/// Where the last answer starts: just after the user's last message, so
/// "Try again" can drop that answer (with any tool steps in it) and ask anew.
/// None when there is no answer after the user's last message to redo.
pub fn last_answer_start(messages: &[ChatMessage]) -> Option<usize> {
    let user = messages.iter().rposition(|message| message.role == "user")?;
    (user + 1 < messages.len()).then_some(user + 1)
}

/// The user's last message, for "Edit": its position, so it and everything
/// after it can be taken back into the message box.
pub fn last_user_message(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().rposition(|message| message.role == "user")
}

pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|time| time.as_secs()).unwrap_or(0)
}

/// Chats saved as one JSON file each under the app's data folder.
pub struct ChatStore {
    dir: PathBuf,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|char| char.is_ascii_alphanumeric())
}

impl ChatStore {
    pub fn new(dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&dir);
        Self { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path_for(&self, id: &str) -> Option<PathBuf> {
        valid_id(id).then(|| self.dir.join(format!("{id}.json")))
    }

    /// All saved chats, newest first. Unreadable files are skipped.
    pub fn load_all(&self) -> Vec<Conversation> {
        let mut chats: Vec<Conversation> = fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
            .filter_map(|entry| fs::read_to_string(entry.path()).ok())
            .filter_map(|raw| serde_json::from_str::<Conversation>(&raw).ok())
            .filter(|chat| valid_id(&chat.id))
            .collect();
        chats.sort_by_key(|chat| std::cmp::Reverse(chat.updated));
        chats
    }

    pub fn save(&self, chat: &Conversation) -> Result<(), String> {
        let path = self.path_for(&chat.id).ok_or("invalid chat id")?;
        let json = serde_json::to_string(chat).map_err(|error| error.to_string())?;
        let temporary = path.with_extension("json.tmp");
        fs::write(&temporary, json).map_err(|error| error.to_string())?;
        fs::rename(&temporary, &path).map_err(|error| error.to_string())
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        let path = self.path_for(id).ok_or("invalid chat id")?;
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.to_string()),
        }
    }
}

/// Generation settings sent with each request.
#[derive(Clone, Debug, Default)]
pub struct GenerationOptions {
    pub max_tokens: u32,
    pub temperature: f32,
    pub system_prompt: String,
    /// The chat's notes, sent under "Notes for this chat:".
    pub memory: Vec<String>,
    /// OpenAI-style tools Stratagem may ask to use.
    pub tools: Vec<Value>,
    /// Auto compact: short lines standing in for older messages that no
    /// longer fit, sent under "Earlier in this chat:".
    pub summary: Vec<String>,
    /// What the app looked up before answering, sent under
    /// "Found in your files and chats:" (one line per piece found).
    pub lookup: Vec<String>,
}

/// Matches chat_format.SUMMARY_HEADER.
pub const SUMMARY_HEADER: &str = "Earlier in this chat:";
/// The model's context when the server doesn't say (the current 60M model).
pub const DEFAULT_CONTEXT: usize = 512;
/// Room kept free for the answer when deciding what fits.
pub const ANSWER_ROOM: usize = 160;
/// Longest auto-compact summary, in bytes.
pub const SUMMARY_BYTES: usize = 150;
const CLIP_CHARS: usize = 60;

/// Matches chat_format.MEMORY_HEADER.
pub const MEMORY_HEADER: &str = "Notes for this chat:";

/// The system message: the user's instructions, the chat's notes, what
/// was looked up for this answer, then the auto-compact summary.
pub fn system_text(options: &GenerationOptions) -> String {
    let mut parts = Vec::new();
    if !options.system_prompt.trim().is_empty() {
        parts.push(options.system_prompt.trim().to_owned());
    }
    for (header, lines) in [
        (MEMORY_HEADER, &options.memory),
        (crate::lookup::HEADER, &options.lookup),
        (SUMMARY_HEADER, &options.summary),
    ] {
        if !lines.is_empty() {
            let lines: Vec<String> = lines.iter().map(|line| format!("- {line}")).collect();
            parts.push(format!("{header}\n{}", lines.join("\n")));
        }
    }
    parts.join("\n")
}

fn clip(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    // The first sentence is usually the point.
    let first = flat.split_inclusive(['.', '!', '?']).next().unwrap_or(&flat).trim();
    crate::mcp::shorten(first, CLIP_CHARS)
}

/// Short lines for older messages, newest kept first, within `SUMMARY_BYTES`.
/// Tool steps are left out; the chat's notes keep anything Stratagem saved.
pub fn summarize(messages: &[ChatMessage]) -> Vec<String> {
    let mut lines = Vec::new();
    let mut used = 0;
    for message in messages.iter().rev().filter(|message| !message.error && message.tool_calls.is_empty()) {
        let who = match message.role.as_str() {
            "user" => "User said",
            "assistant" => "You said",
            _ => continue,
        };
        let text = if message.text.trim().is_empty() {
            message.attachments.first().map(|file| format!("(sent {})", file.name)).unwrap_or_default()
        } else {
            clip(&message.text)
        };
        if text.is_empty() {
            continue;
        }
        let line = format!("{who}: {text}");
        if used + line.len() + 3 > SUMMARY_BYTES {
            break;
        }
        used += line.len() + 3;
        lines.push(line);
    }
    lines.reverse();
    lines
}

/// About how many tokens (bytes, for the byte tokenizer) the server's prompt takes.
pub fn prompt_cost(messages: &[ChatMessage], options: &GenerationOptions) -> usize {
    let tool_list: usize = if options.tools.is_empty() {
        0
    } else {
        "Tools you can call:".len()
            + options.tools.iter().map(|tool| crate::tools::line_for_json(tool).len() + 1).sum::<usize>()
    };
    let system = system_text(options);
    let mut cost = 1 + "\n<assistant>\n".len();
    if !system.is_empty() || tool_list > 0 {
        cost += "\n<system>\n".len() + system.len() + tool_list + 2;
    }
    for message in messages.iter().filter(|message| !message.error) {
        cost += message.role.len() + 5;
        cost += message.text.len();
        cost += message.tool_calls.iter().map(|call| call.name.len() + call.arguments.to_string().len() + 50).sum::<usize>();
        cost += message.attachments.iter().map(|file| if file.is_image { 64 } else { 200 }).sum::<usize>();
    }
    cost
}

/// Auto compact: which messages to send, and the summary that stands in for
/// the rest. Keeps everything that fits in `context` minus room for the
/// answer, always keeps the newest user message and whatever follows it,
/// and never starts in the middle of a tool step.
pub fn compact(messages: &[ChatMessage], options: &GenerationOptions, context: usize) -> (usize, Vec<String>) {
    let budget = context.saturating_sub(ANSWER_ROOM);
    let last_user = messages.iter().rposition(|message| message.role == "user").unwrap_or(0);
    let mut start = 0;
    let mut summary = Vec::new();
    loop {
        let trial = GenerationOptions { summary: summary.clone(), ..options.clone() };
        if prompt_cost(&messages[start..], &trial) <= budget {
            return (start, summary);
        }
        if start >= last_user {
            // Only the newest question is left: keep as much summary as fits.
            if summary.is_empty() {
                return (start, summary);
            }
            summary.remove(0);
            continue;
        }
        start += 1;
        while start < last_user && messages[start].role != "user" {
            start += 1;
        }
        summary = summarize(&messages[..start]);
    }
}

/// Builds an OpenAI-style chat request for the native Stratagem server.
pub fn request_body(messages: &[ChatMessage], options: &GenerationOptions) -> Value {
    let mut payload = Vec::new();
    let system = system_text(options);
    if !system.is_empty() {
        payload.push(json!({"role": "system", "content": system}));
    }
    for message in messages.iter().filter(|message| !message.error) {
        if message.role == "assistant" && !message.tool_calls.is_empty() {
            let calls: Vec<Value> = message
                .tool_calls
                .iter()
                .map(|call| json!({"id": call.id, "type": "function",
                                   "function": {"name": call.name, "arguments": call.arguments.to_string()}}))
                .collect();
            payload.push(json!({"role": "assistant", "content": Value::Null, "tool_calls": calls}));
            continue;
        }
        if message.role == "tool" {
            payload.push(json!({"role": "tool", "tool_call_id": message.call_id, "content": message.text}));
            continue;
        }
        if message.role == "assistant" && message.text.trim().is_empty() {
            continue;
        }
        let content = if message.attachments.is_empty() {
            Value::String(message.text.clone())
        } else {
            let mut parts = Vec::new();
            if !message.text.trim().is_empty() {
                parts.push(json!({"type": "text", "text": message.text}));
            }
            for file in &message.attachments {
                if file.is_image {
                    parts.push(json!({"type": "image_url", "image_url": {"url": file.data_url()}}));
                } else {
                    parts.push(json!({"type": "file", "file": {"filename": file.name, "file_data": file.data_url()}}));
                }
            }
            Value::Array(parts)
        };
        payload.push(json!({"role": message.role, "content": content}));
    }
    let mut body = json!({
        "model": MODEL_ID,
        "messages": payload,
        "stream": true,
        "max_tokens": options.max_tokens.clamp(1, 512),
        "temperature": options.temperature.clamp(0.05, 2.0),
    });
    if !options.tools.is_empty() {
        body["tools"] = Value::Array(options.tools.clone());
    }
    body
}

#[derive(Debug, PartialEq)]
pub enum StreamEvent {
    Delta(String),
    /// Stratagem asked to use tools instead of (or after) writing text.
    ToolCalls(Vec<ToolCall>),
    Done,
    Error(String),
}

/// Reads a Server-Sent Events stream a piece at a time.
#[derive(Default)]
pub struct SseParser {
    buffer: Vec<u8>,
}

impl SseParser {
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<StreamEvent> {
        self.buffer.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(end) = self.buffer.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = self.buffer.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end_matches(['\r', '\n']);
            let Some(data) = line.strip_prefix("data:") else { continue };
            let data = data.trim_start();
            if data == "[DONE]" {
                events.push(StreamEvent::Done);
                continue;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(message) = chunk.pointer("/error/message").and_then(Value::as_str) {
                events.push(StreamEvent::Error(message.to_owned()));
                continue;
            }
            if let Some(text) = chunk.pointer("/choices/0/delta/content").and_then(Value::as_str)
                && !text.is_empty() {
                    events.push(StreamEvent::Delta(text.to_owned()));
                }
            if let Some(calls) = chunk.pointer("/choices/0/delta/tool_calls").and_then(Value::as_array) {
                let calls: Vec<ToolCall> = calls.iter().filter_map(parse_tool_call).collect();
                if !calls.is_empty() {
                    events.push(StreamEvent::ToolCalls(calls));
                }
            }
        }
        events
    }
}

/// One OpenAI-style tool call; arguments that aren't a JSON object become `{}`.
fn parse_tool_call(call: &Value) -> Option<ToolCall> {
    let name = call.pointer("/function/name").and_then(Value::as_str).filter(|name| !name.trim().is_empty())?;
    let arguments = match call.pointer("/function/arguments") {
        Some(Value::String(text)) => serde_json::from_str::<Value>(text).ok(),
        Some(value) => Some(value.clone()),
        None => None,
    }
    .filter(Value::is_object)
    .unwrap_or_else(|| json!({}));
    let id = call.get("id").and_then(Value::as_str).map(str::to_owned).unwrap_or_else(|| format!("call_{}", uuid::Uuid::new_v4().simple()));
    Some(ToolCall { id, name: name.trim().to_owned(), arguments })
}

/// Turns a refused request into a sentence for the chat.
pub fn error_from_response(status: u16, body: &str) -> String {
    let detail = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| value.pointer("/error/message").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| body.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(200).collect());
    if detail.is_empty() {
        format!("The model server answered with error {status}.")
    } else {
        format!("The model server answered with error {status}: {detail}")
    }
}

/// The chat completions address for a server base URL.
pub fn completions_url(base: &str) -> String {
    let base = base.trim().trim_end_matches('/');
    let base = base.strip_suffix("/v1/chat/completions").or_else(|| base.strip_suffix("/v1")).unwrap_or(base);
    format!("{}/v1/chat/completions", base.trim_end_matches('/'))
}

/// Sends the request on a background thread and returns its events.
/// Setting `cancel` stops reading and closes the connection.
pub fn start_stream(url: String, body: Value, cancel: Arc<AtomicBool>, wake: impl Fn() + Send + 'static) -> mpsc::Receiver<StreamEvent> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let send = |event: StreamEvent| {
            let _ = sender.send(event);
            wake();
        };
        let client = match reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(None::<Duration>)
            .build()
        {
            Ok(client) => client,
            Err(error) => return send(StreamEvent::Error(format!("Could not prepare the request: {error}"))),
        };
        let mut response = match client.post(&url).json(&body).send() {
            Ok(response) => response,
            Err(error) if error.is_connect() => {
                return send(StreamEvent::Error(
                    "Stratagem's model isn't running. Start it from Settings > Model, then send your message again.".to_owned(),
                ))
            }
            Err(error) => return send(StreamEvent::Error(format!("The request failed: {error}"))),
        };
        let status = response.status();
        if !status.is_success() {
            let text = response.text().unwrap_or_default();
            return send(StreamEvent::Error(error_from_response(status.as_u16(), &text)));
        }
        let mut parser = SseParser::default();
        let mut buffer = [0u8; 4096];
        loop {
            if cancel.load(Ordering::Acquire) {
                return send(StreamEvent::Done);
            }
            match response.read(&mut buffer) {
                Ok(0) => return send(StreamEvent::Done),
                Ok(read) => {
                    for event in parser.feed(&buffer[..read]) {
                        let finished = matches!(event, StreamEvent::Done | StreamEvent::Error(_));
                        send(event);
                        if finished {
                            return;
                        }
                    }
                }
                Err(error) => return send(StreamEvent::Error(format!("The answer stopped early: {error}"))),
            }
        }
    });
    receiver
}

pub fn mime_for(name: &str) -> &'static str {
    let extension = name.rsplit_once('.').map(|(_, ext)| ext.to_ascii_lowercase()).unwrap_or_default();
    match extension.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "webp" => "image/webp",
        "pdf" => "application/pdf",
        "json" => "application/json",
        "md" | "markdown" => "text/markdown",
        "csv" => "text/csv",
        "html" | "htm" => "text/html",
        _ => "text/plain",
    }
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(BASE64[(n >> 18) as usize & 63] as char);
        out.push(BASE64[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { BASE64[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { BASE64[n as usize & 63] as char } else { '=' });
    }
    out
}

pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0;
    for byte in text.bytes() {
        if byte == b'=' {
            break;
        }
        let value = BASE64.iter().position(|item| *item == byte)? as u32;
        acc = (acc << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// A piece of a reply, for drawing.
#[derive(Debug, PartialEq)]
pub enum Block {
    Heading(usize, String),
    Paragraph(String),
    Bullet(String),
    Numbered(String, String),
    Quote(String),
    Code { language: String, code: String },
    Rule,
}

/// Splits Markdown into blocks. An unfinished code block (still streaming)
/// is shown as code so far.
pub fn parse_markdown(text: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut paragraph: Vec<&str> = Vec::new();
    let mut lines = text.lines();
    let flush = |paragraph: &mut Vec<&str>, blocks: &mut Vec<Block>| {
        if !paragraph.is_empty() {
            blocks.push(Block::Paragraph(paragraph.join("\n")));
            paragraph.clear();
        }
    };
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if let Some(language) = trimmed.strip_prefix("```") {
            flush(&mut paragraph, &mut blocks);
            let mut code = Vec::new();
            for inner in lines.by_ref() {
                if inner.trim_start().starts_with("```") {
                    break;
                }
                code.push(inner);
            }
            blocks.push(Block::Code { language: language.trim().to_owned(), code: code.join("\n") });
        } else if trimmed.is_empty() {
            flush(&mut paragraph, &mut blocks);
        } else if let Some((level, rest)) = heading(trimmed) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Heading(level, rest.to_owned()));
        } else if trimmed == "---" || trimmed == "***" || trimmed == "___" {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Rule);
        } else if let Some(rest) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")).or_else(|| trimmed.strip_prefix("+ ")) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Bullet(rest.to_owned()));
        } else if let Some((number, rest)) = numbered(trimmed) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Numbered(number.to_owned(), rest.to_owned()));
        } else if let Some(rest) = trimmed.strip_prefix('>') {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Quote(rest.trim_start().to_owned()));
        } else {
            paragraph.push(line);
        }
    }
    flush(&mut paragraph, &mut blocks);
    blocks
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let level = line.chars().take_while(|char| *char == '#').count();
    if (1..=6).contains(&level) {
        line[level..].strip_prefix(' ').map(|rest| (level, rest.trim()))
    } else {
        None
    }
}

fn numbered(line: &str) -> Option<(&str, &str)> {
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || digits > 3 {
        return None;
    }
    let rest = &line[digits..];
    rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") ")).map(|rest| (&line[..digits], rest))
}

/// Inline styles inside a line: **bold**, *italic* and `code`.
#[derive(Debug, PartialEq)]
pub enum Span {
    Plain(String),
    Bold(String),
    Italic(String),
    Code(String),
}

pub fn parse_inline(text: &str) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut plain = String::new();
    let mut rest = text;
    let push_plain = |plain: &mut String, spans: &mut Vec<Span>| {
        if !plain.is_empty() {
            spans.push(Span::Plain(std::mem::take(plain)));
        }
    };
    while !rest.is_empty() {
        let (marker, make): (&str, fn(String) -> Span) = if rest.starts_with('`') {
            ("`", Span::Code)
        } else if rest.starts_with("**") {
            ("**", Span::Bold)
        } else if rest.starts_with("__") {
            ("__", Span::Bold)
        } else if rest.starts_with('*') && !rest[1..].starts_with(' ') {
            ("*", Span::Italic)
        } else {
            let char = rest.chars().next().unwrap_or_default();
            plain.push(char);
            rest = &rest[char.len_utf8()..];
            continue;
        };
        let after = &rest[marker.len()..];
        match after.find(marker) {
            Some(end) if end > 0 => {
                push_plain(&mut plain, &mut spans);
                spans.push(make(after[..end].to_owned()));
                rest = &after[end + marker.len()..];
            }
            _ => {
                plain.push_str(marker);
                rest = after;
            }
        }
    }
    push_plain(&mut plain, &mut spans);
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> GenerationOptions {
        GenerationOptions { max_tokens: 9999, temperature: 0.7, ..Default::default() }
    }

    #[test]
    fn try_again_and_edit_find_the_last_turn() {
        let call = ToolCall { id: "call_1".into(), name: "calculator".into(), arguments: json!({"expression": "6*7"}) };
        let mut asked = ChatMessage::assistant("");
        asked.tool_calls.push(call.clone());
        let messages = vec![
            ChatMessage::user("first", vec![]),
            ChatMessage::assistant("one"),
            ChatMessage::user("what is 6*7?", vec![]),
            asked,
            ChatMessage::tool_result(&call, "42"),
            ChatMessage::assistant("It is 42."),
        ];
        assert_eq!(last_answer_start(&messages), Some(3), "the tool steps go with the answer");
        assert_eq!(last_user_message(&messages), Some(2));
        assert_eq!(last_answer_start(&messages[..3]), None, "nothing to redo before an answer exists");
        assert_eq!(last_answer_start(&[]), None);
        assert_eq!(last_user_message(&[ChatMessage::assistant("hello")]), None);
    }

    #[test]
    fn request_uses_native_model_and_clamps_settings() {
        let body = request_body(&[ChatMessage::user("hi", vec![])], &options());
        assert_eq!(body["model"], "stratagem-native");
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["messages"][0], json!({"role": "user", "content": "hi"}));
    }

    #[test]
    fn request_skips_errors_and_adds_system_prompt() {
        let mut failed = ChatMessage::assistant("server offline");
        failed.error = true;
        let messages = vec![ChatMessage::user("a", vec![]), failed, ChatMessage::user("b", vec![])];
        let mut opts = options();
        opts.system_prompt = "Be brief".to_owned();
        let body = request_body(&messages, &opts);
        let sent = body["messages"].as_array().unwrap();
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[0]["role"], "system");
        assert_eq!(sent[2]["content"], "b");
    }

    #[test]
    fn request_sends_tools_memory_calls_and_results() {
        let call = ToolCall { id: "call_1".into(), name: "calculator".into(), arguments: json!({"expression": "6*7"}) };
        let mut asked = ChatMessage::assistant("");
        asked.tool_calls = vec![call.clone()];
        let messages = vec![ChatMessage::user("6*7?", vec![]), asked, ChatMessage::tool_result(&call, "42")];
        let mut opts = options();
        opts.system_prompt = "Be brief.".into();
        opts.memory = vec!["User's dog is Rex.".into()];
        opts.tools = vec![json!({"type": "function", "function": {"name": "find_tools"}})];
        let body = request_body(&messages, &opts);
        let sent = body["messages"].as_array().unwrap();
        assert_eq!(sent[0]["content"], "Be brief.\nNotes for this chat:\n- User's dog is Rex.");
        assert_eq!(sent[2]["content"], Value::Null);
        assert_eq!(sent[2]["tool_calls"][0]["function"]["arguments"], "{\"expression\":\"6*7\"}");
        assert_eq!(sent[3], json!({"role": "tool", "tool_call_id": "call_1", "content": "42"}));
        assert_eq!(body["tools"][0]["function"]["name"], "find_tools");
        assert!(request_body(&messages, &options()).get("tools").is_none());
    }

    #[test]
    fn looked_up_pieces_go_after_the_notes_and_before_the_summary() {
        let mut opts = options();
        opts.memory = vec!["User's dog is Rex.".into()];
        opts.lookup = vec!["your file Game/plan.txt (Dec 28): Level 3 needs lava.".into()];
        opts.summary = vec!["User said: hi".into()];
        let body = request_body(&[ChatMessage::user("What does level 3 need?", vec![])], &opts);
        assert_eq!(
            body["messages"][0]["content"],
            "Notes for this chat:\n- User's dog is Rex.\nFound in your files and chats:\n- your file Game/plan.txt (Dec 28): Level 3 needs lava.\nEarlier in this chat:\n- User said: hi"
        );
        // What was looked up counts towards what fits.
        let without = GenerationOptions { lookup: Vec::new(), ..opts.clone() };
        assert!(prompt_cost(&[], &opts) > prompt_cost(&[], &without));
    }

    #[test]
    fn short_chats_are_sent_whole() {
        let messages = vec![ChatMessage::user("hi", vec![]), ChatMessage::assistant("Hello!"), ChatMessage::user("how are you?", vec![])];
        assert_eq!(compact(&messages, &options(), DEFAULT_CONTEXT), (0, Vec::new()));
    }

    #[test]
    fn long_chats_are_compacted_into_a_summary_that_fits() {
        let mut messages = Vec::new();
        for turn in 0..8 {
            messages.push(ChatMessage::user(format!("Question {turn}: tell me about rivers and lakes please."), vec![]));
            messages.push(ChatMessage::assistant(format!("Answer {turn}. Rivers flow to the sea. ").repeat(3)));
        }
        messages.push(ChatMessage::user("And oceans?", vec![]));
        let mut opts = options();
        opts.tools = crate::tools::offered_tools();
        opts.memory = vec!["User's game is Ball Bearing Bash.".into()];
        let (start, summary) = compact(&messages, &opts, DEFAULT_CONTEXT);
        assert!(start > 0 && messages[start].role == "user");
        assert!(!summary.is_empty() && summary.iter().map(|line| line.len() + 3).sum::<usize>() <= SUMMARY_BYTES);
        assert!(summary.last().unwrap().starts_with("You said: Answer"));
        let fitted = GenerationOptions { summary: summary.clone(), ..opts.clone() };
        assert!(prompt_cost(&messages[start..], &fitted) <= DEFAULT_CONTEXT - ANSWER_ROOM);
        let body = request_body(&messages[start..], &fitted);
        let system = body["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("Notes for this chat:\n- User's game is Ball Bearing Bash."));
        assert!(system.contains("\nEarlier in this chat:\n- "));
    }

    #[test]
    fn compact_keeps_the_newest_question_and_its_tool_steps() {
        let call = ToolCall { id: "c".into(), name: "calculator".into(), arguments: json!({"expression": "1+1"}) };
        let mut asked = ChatMessage::assistant("");
        asked.tool_calls = vec![call.clone()];
        let messages = vec![
            ChatMessage::user("x".repeat(600), vec![]),
            ChatMessage::assistant("y".repeat(600)),
            ChatMessage::user("1+1?", vec![]),
            asked,
            ChatMessage::tool_result(&call, "2"),
        ];
        let (start, _) = compact(&messages, &options(), DEFAULT_CONTEXT);
        assert_eq!(start, 2);
        let huge = vec![ChatMessage::user("z".repeat(2000), vec![])];
        assert_eq!(compact(&huge, &options(), DEFAULT_CONTEXT).0, 0);
    }

    #[test]
    fn sse_parser_reads_tool_calls() {
        let mut parser = SseParser::default();
        let events = parser.feed(b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c9\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":\"{}\"}},{\"function\":{\"name\":\"x\",\"arguments\":\"not json\"}}]}}]}\n");
        let StreamEvent::ToolCalls(calls) = &events[0] else { panic!("{events:?}") };
        assert_eq!(calls[0], ToolCall { id: "c9".into(), name: "get_time".into(), arguments: json!({}) });
        assert_eq!(calls[1].arguments, json!({}));
        assert!(calls[1].id.starts_with("call_"));
    }

    #[test]
    fn old_saved_chats_still_load() {
        let chat: Conversation = serde_json::from_str(r#"{"id":"a1","title":"t","created":1,"updated":1,"messages":[{"role":"user","text":"hi"}]}"#).unwrap();
        assert!(chat.memory.is_empty() && chat.messages[0].tool_calls.is_empty());
        let saved = serde_json::to_string(&chat.messages[0]).unwrap();
        assert!(!saved.contains("tool_calls") && !saved.contains("call_id"));
    }

    #[test]
    fn request_sends_pictures_and_files_as_parts() {
        let picture = Attachment::from_bytes("cat.PNG", b"\x89PNG").unwrap();
        let notes = Attachment::from_bytes("notes.txt", b"hello").unwrap();
        let body = request_body(&[ChatMessage::user("look", vec![picture, notes])], &options());
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts[0], json!({"type": "text", "text": "look"}));
        assert_eq!(parts[1]["type"], "image_url");
        assert!(parts[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
        assert_eq!(parts[2]["file"]["filename"], "notes.txt");
        assert_eq!(parts[2]["file"]["file_data"], "data:text/plain;base64,aGVsbG8=");
    }

    #[test]
    fn attachments_reject_empty_and_huge_files() {
        assert!(Attachment::from_bytes("a.txt", b"").is_err());
        assert!(Attachment::from_bytes("a.txt", &vec![0; MAX_ATTACHMENT_BYTES + 1]).is_err());
    }

    #[test]
    fn sse_parser_handles_split_chunks_and_done() {
        let mut parser = SseParser::default();
        let first = parser.feed(b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"con");
        assert!(first.is_empty());
        let second = parser.feed(b"tent\":\"Hel\"}}]}\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n");
        assert_eq!(second, vec![StreamEvent::Delta("Hel".into()), StreamEvent::Delta("lo".into()), StreamEvent::Done]);
    }

    #[test]
    fn sse_parser_reports_errors() {
        let mut parser = SseParser::default();
        let events = parser.feed(b"data: {\"error\":{\"message\":\"boom\"}}\n");
        assert_eq!(events, vec![StreamEvent::Error("boom".into())]);
    }

    fn serve_once(response: &'static [u8]) -> String {
        use std::io::Write;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = [0u8; 65536];
            let _ = socket.read(&mut request);
            socket.write_all(response).unwrap();
        });
        format!("http://{address}")
    }

    fn collect(base: String) -> Vec<StreamEvent> {
        let body = request_body(&[ChatMessage::user("hi", vec![])], &options());
        let receiver = start_stream(completions_url(&base), body, Arc::new(AtomicBool::new(false)), || {});
        let mut events = Vec::new();
        while let Ok(event) = receiver.recv_timeout(Duration::from_secs(10)) {
            let end = matches!(event, StreamEvent::Done | StreamEvent::Error(_));
            events.push(event);
            if end {
                break;
            }
        }
        events
    }

    #[test]
    fn stream_reads_a_real_sse_reply() {
        let base = serve_once(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hi \"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"there\"}}]}\n\ndata: [DONE]\n\n");
        assert_eq!(collect(base), vec![StreamEvent::Delta("Hi ".into()), StreamEvent::Delta("there".into()), StreamEvent::Done]);
    }

    #[test]
    fn stream_reports_refused_requests() {
        let base = serve_once(b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 70\r\nConnection: close\r\n\r\n{\"error\":{\"message\":\"this Stratagem checkpoint can't see images yet\"}}");
        let events = collect(base);
        assert!(matches!(&events[0], StreamEvent::Error(text) if text.contains("can't see images yet")), "{events:?}");
    }

    #[test]
    fn stream_explains_when_the_model_is_off() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let events = collect(base);
        assert!(matches!(&events[0], StreamEvent::Error(text) if text.contains("isn't running")), "{events:?}");
    }

    #[test]
    fn errors_use_server_message() {
        let text = error_from_response(400, r#"{"error":{"message":"this Stratagem checkpoint can't see images yet"}}"#);
        assert!(text.ends_with("can't see images yet"));
        assert_eq!(error_from_response(500, ""), "The model server answered with error 500.");
    }

    #[test]
    fn completions_url_accepts_pasted_suffixes() {
        for base in ["http://127.0.0.1:11436", "http://127.0.0.1:11436/", "http://127.0.0.1:11436/v1", "http://127.0.0.1:11436/v1/chat/completions"] {
            assert_eq!(completions_url(base), "http://127.0.0.1:11436/v1/chat/completions");
        }
    }

    #[test]
    fn base64_round_trips() {
        for sample in [&b""[..], b"f", b"fo", b"foo", b"foob", b"\x00\xff\x10hello"] {
            assert_eq!(base64_decode(&base64_encode(sample)).unwrap(), sample);
        }
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
    }

    #[test]
    fn titles_are_short_single_lines() {
        assert_eq!(make_title("  how do\n I   make a part spin?  "), "how do I make a part spin?");
        let long = make_title(&"word ".repeat(30));
        assert!(long.ends_with('…') && long.chars().count() <= 43);
        let mut chat = Conversation::new();
        chat.messages.push(ChatMessage::user("Write a Luau script", vec![]));
        chat.refresh_title();
        assert_eq!(chat.title, "Write a Luau script");
        assert_eq!(chat.auto_title().as_deref(), Some("Write a Luau script"));
        chat.title = "My script".to_owned();
        chat.refresh_title();
        assert_eq!(chat.title, "My script", "a name given by hand stays");
        assert_eq!(Conversation::new().auto_title(), None);
    }

    #[test]
    fn store_saves_loads_and_deletes() {
        let dir = std::env::temp_dir().join(format!("stratagem-chat-test-{}", uuid::Uuid::new_v4().simple()));
        let store = ChatStore::new(dir.clone());
        let mut older = Conversation::new();
        older.updated = 10;
        let mut newer = Conversation::new();
        newer.updated = 20;
        newer.messages.push(ChatMessage::assistant("hi"));
        store.save(&older).unwrap();
        store.save(&newer).unwrap();
        fs::write(dir.join("broken.json"), "{not json").unwrap();
        let loaded = store.load_all();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0], newer);
        store.delete(&older.id).unwrap();
        assert_eq!(store.load_all().len(), 1);
        assert!(store.delete("../settings").is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn markdown_blocks() {
        let text = "# Title\nSome **bold** text\nmore\n\n- one\n2. two\n> quote\n---\n```lua\nprint(1)\n```\nafter";
        assert_eq!(
            parse_markdown(text),
            vec![
                Block::Heading(1, "Title".into()),
                Block::Paragraph("Some **bold** text\nmore".into()),
                Block::Bullet("one".into()),
                Block::Numbered("2".into(), "two".into()),
                Block::Quote("quote".into()),
                Block::Rule,
                Block::Code { language: "lua".into(), code: "print(1)".into() },
                Block::Paragraph("after".into()),
            ]
        );
    }

    #[test]
    fn unfinished_code_block_still_shows_as_code() {
        assert_eq!(parse_markdown("```py\nx = 1"), vec![Block::Code { language: "py".into(), code: "x = 1".into() }]);
    }

    #[test]
    fn inline_styles() {
        assert_eq!(
            parse_inline("use `wait()` and **never** *spam* 2 * 3"),
            vec![
                Span::Plain("use ".into()),
                Span::Code("wait()".into()),
                Span::Plain(" and ".into()),
                Span::Bold("never".into()),
                Span::Plain(" ".into()),
                Span::Italic("spam".into()),
                Span::Plain(" 2 * 3".into()),
            ]
        );
        assert_eq!(parse_inline("a ** b"), vec![Span::Plain("a ** b".into())]);
    }
}
