//! MCP tool servers in Settings: the list the user trusts, their permission
//! choices, and a one-off check that starts a server and lists its tools.
//!
//! The choices are written in the formats the Python agent runtime already
//! reads: `mcp_permissions.json` matches `PermissionStore` (version 1) and
//! `mcp_servers.json` holds the command for each server ID.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Permission {
    /// Ask in the app before each use.
    #[default]
    Ask,
    Allow,
    Deny,
}

impl Permission {
    pub const ALL: [Permission; 3] = [Permission::Ask, Permission::Allow, Permission::Deny];

    pub fn label(self) -> &'static str {
        match self {
            Permission::Ask => "Ask me each time",
            Permission::Allow => "Always allow",
            Permission::Deny => "Never allow",
        }
    }

    fn decision(self) -> Option<&'static str> {
        match self {
            Permission::Ask => None,
            Permission::Allow => Some("allow"),
            Permission::Deny => Some("deny"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// `None` follows the server's setting.
    #[serde(default)]
    pub permission: Option<Permission>,
    /// Argument names from the tool's input schema, shown to the model.
    #[serde(default)]
    pub arguments: Vec<String>,
}

/// A tool as a server lists it.
#[derive(Clone, Debug, PartialEq)]
pub struct FoundTool {
    pub name: String,
    pub description: String,
    pub arguments: Vec<String>,
    /// The short name the server gives the tool ("Build many parts at once"), if any.
    pub title: String,
}

impl McpServer {
    /// The permission that applies to one of this server's tools.
    pub fn permission_for(&self, tool: &McpTool) -> Permission {
        let permission = tool.permission.unwrap_or(self.permission);
        // Saving a Guts & Bolts game can write over a file: it always asks.
        if permission == Permission::Allow && crate::gnb_studio::always_asks(self, &tool.name) {
            return Permission::Ask;
        }
        permission
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpServer {
    pub id: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    #[serde(default)]
    pub permission: Permission,
    /// Tools found by the last check.
    #[serde(default)]
    pub tools: Vec<McpTool>,
}

fn enabled_by_default() -> bool {
    true
}

/// Same rule as the Python manager: letters, digits, `_` and `-`, 1-64 long.
pub fn valid_server_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|char| char.is_ascii_alphanumeric() || char == '_' || char == '-')
}

/// Splits an arguments line like a shell would for plain cases:
/// spaces separate, double quotes keep spaces together.
pub fn split_args(line: &str) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut has_arg = false;
    for char in line.chars() {
        match char {
            '"' => {
                quoted = !quoted;
                has_arg = true;
            }
            char if char.is_whitespace() && !quoted => {
                if has_arg {
                    args.push(std::mem::take(&mut current));
                    has_arg = false;
                }
            }
            char => {
                current.push(char);
                has_arg = true;
            }
        }
    }
    if quoted {
        return Err("A double quote is not closed.".to_owned());
    }
    if has_arg {
        args.push(current);
    }
    Ok(args)
}

pub fn join_args(args: &[String]) -> String {
    args.iter()
        .map(|arg| if arg.is_empty() || arg.contains(char::is_whitespace) { format!("\"{arg}\"") } else { arg.clone() })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Checks a new server before it's added to the list.
pub fn validate_new(servers: &[McpServer], id: &str, command: &str) -> Result<(), String> {
    if id.trim().is_empty() {
        return Err("The Name box is empty. Type a short name for the server, for example files.".to_owned());
    }
    if !valid_server_id(id) {
        return Err("Use a short name with letters, numbers, - or _ (no spaces).".to_owned());
    }
    if servers.iter().any(|server| server.id.eq_ignore_ascii_case(id)) {
        return Err(format!("There's already a server called {id}."));
    }
    if command.trim().is_empty() {
        return Err("The Program box is empty. Type the program that starts the server, for example npx.".to_owned());
    }
    Ok(())
}

/// The permission file, in `PermissionStore` version 1 format.
pub fn permission_file(servers: &[McpServer]) -> Value {
    let mut records = Vec::new();
    for server in servers.iter().filter(|server| valid_server_id(&server.id)) {
        // A switched-off server is never allowed to run tools.
        let server_permission = if server.enabled { server.permission } else { Permission::Deny };
        if let Some(decision) = server_permission.decision() {
            records.push(json!({"scope": "server", "name": server.id, "decision": decision, "expires_at": null}));
        }
        if !server.enabled {
            continue;
        }
        for tool in &server.tools {
            let name = format!("{}.{}", server.id, tool.name);
            if name.len() > 256 || name.chars().any(|char| (char as u32) < 32) || name.trim() != name {
                continue;
            }
            if let Some(decision) = tool.permission.and_then(Permission::decision) {
                records.push(json!({"scope": "tool", "name": name, "decision": decision, "expires_at": null}));
            }
        }
    }
    records.sort_by(|a, b| (a["scope"].as_str(), a["name"].as_str()).cmp(&(b["scope"].as_str(), b["name"].as_str())));
    json!({"version": 1, "records": records})
}

/// The list of servers and how to start them.
pub fn servers_file(servers: &[McpServer]) -> Value {
    let mut map = serde_json::Map::new();
    for server in servers.iter().filter(|server| valid_server_id(&server.id)) {
        map.insert(server.id.clone(), json!({"command": server.command, "args": server.args, "enabled": server.enabled}));
    }
    json!({"version": 1, "servers": map})
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|error| error.to_string())? + "\n";
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, text).map_err(|error| error.to_string())?;
    fs::rename(&temporary, path).map_err(|error| error.to_string())
}

pub fn save_files(dir: &Path, servers: &[McpServer]) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|error| error.to_string())?;
    write_json(&dir.join("mcp_servers.json"), &servers_file(servers))?;
    write_json(&dir.join("mcp_permissions.json"), &permission_file(servers))
}

#[derive(Debug, PartialEq)]
pub struct CheckResult {
    pub server_name: String,
    pub tools: Vec<FoundTool>,
}

/// Reads `tools` from one tools/list page, returning the next cursor.
pub fn parse_tools_page(result: &Value, tools: &mut Vec<FoundTool>) -> Result<Option<String>, String> {
    let list = result.get("tools").and_then(Value::as_array).ok_or("The server's tool list was not in the expected format.")?;
    for tool in list {
        let name = tool.get("name").and_then(Value::as_str).filter(|name| !name.trim().is_empty());
        let Some(name) = name else { return Err("The server listed a tool without a name.".to_owned()) };
        let description = tool.get("description").and_then(Value::as_str).unwrap_or("").trim().to_owned();
        let title = tool
            .get("title")
            .or_else(|| tool.pointer("/annotations/title"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let arguments = tool
            .pointer("/inputSchema/properties")
            .and_then(Value::as_object)
            .map(|properties| properties.keys().cloned().collect())
            .unwrap_or_default();
        tools.push(FoundTool { name: name.to_owned(), description, arguments, title });
    }
    Ok(result.get("nextCursor").and_then(Value::as_str).map(str::to_owned))
}

/// Programs that download a server the first time they run it, so the
/// first start can take a minute or two.
const DOWNLOADERS: [&str; 6] = ["npx", "uvx", "pipx", "bunx", "pnpm", "yarn"];
/// Programs that come with Node.js.
const NODE_PROGRAMS: [&str; 3] = ["npx", "npm", "node"];

/// "npx" from "npx", "npx.cmd" or "C:\\Program Files\\nodejs\\npx.cmd" (on any system).
fn program_stem(command: &str) -> String {
    let name = command.trim().rsplit(['/', '\\']).next().unwrap_or("").to_lowercase();
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_owned(),
        _ => name,
    }
}

/// How long to wait for a server to answer when checking it. A program that
/// downloads the server first gets much longer.
pub fn check_timeout(command: &str) -> Duration {
    if DOWNLOADERS.contains(&program_stem(command).as_str()) { Duration::from_secs(180) } else { Duration::from_secs(30) }
}

/// True for programs like npx that download the server the first time.
pub fn downloads_first(command: &str) -> bool {
    DOWNLOADERS.contains(&program_stem(command).as_str())
}

/// Looks for `name` in `dirs`, trying each of `extensions` (Windows runs
/// `npx` as `npx.cmd`). Returns the first file found.
pub fn find_program(name: &str, dirs: &[PathBuf], extensions: &[&str]) -> Option<PathBuf> {
    let path = Path::new(name);
    if path.components().count() > 1 || path.is_absolute() {
        return None; // a path the user typed: used as it is
    }
    for dir in dirs {
        if path.extension().is_some() {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        for extension in extensions {
            let candidate = dir.join(format!("{name}{extension}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// The program to start. On Windows, `npx` becomes the `npx.cmd` that Node.js
/// installs, found on PATH or in Node's usual folders (so it also works when
/// Node.js was installed after this app started).
pub fn resolve_program(command: &str) -> String {
    let command = command.trim();
    if !cfg!(windows) {
        return command.to_owned();
    }
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|path| std::env::split_paths(&path).collect()).unwrap_or_default();
    for key in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(base) = std::env::var_os(key) {
            dirs.push(PathBuf::from(base).join("nodejs"));
        }
    }
    if let Some(appdata) = std::env::var_os("APPDATA") {
        dirs.push(PathBuf::from(appdata).join("npm"));
    }
    find_program(command, &dirs, &[".exe", ".cmd", ".bat"])
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_else(|| command.to_owned())
}

/// What to tell the user when a program couldn't be started.
pub fn start_error(command: &str, error: &std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        if NODE_PROGRAMS.contains(&program_stem(command).as_str()) {
            return format!("Couldn't find {command}. It comes with Node.js: install the LTS version from nodejs.org, then close and reopen Stratagem.");
        }
        return format!("Couldn't find the program {command}. Check that it's installed and spelled right.");
    }
    format!("Couldn't start {command}: {error}")
}

/// One short conversation with an MCP server over stdio. The server is
/// stopped when this is dropped.
struct Session {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    lines: mpsc::Receiver<String>,
    deadline: Instant,
}

impl Session {
    fn start(command: &str, args: &[String], timeout: Duration) -> Result<Self, String> {
        let mut process = Command::new(resolve_program(command));
        process.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            process.creation_flags(0x08000000);
        }
        let mut child = process.spawn().map_err(|error| start_error(command, &error))?;
        let stdin = child.stdin.take().ok_or("Couldn't talk to the server.")?;
        let stdout = child.stdout.take().ok_or("Couldn't read from the server.")?;
        let (lines_tx, lines) = mpsc::channel::<String>();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if lines_tx.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Self { child, stdin: Some(stdin), lines, deadline: Instant::now() + timeout })
    }

    fn send(&mut self, message: Value) -> Result<(), String> {
        let mut text = message.to_string();
        text.push('\n');
        let stdin = self.stdin.as_mut().ok_or("The server closed before answering.")?;
        stdin.write_all(text.as_bytes()).and_then(|_| stdin.flush()).map_err(|_| "The server closed before answering.".to_owned())
    }

    fn wait_for(&self, id: u64) -> Result<Value, String> {
        loop {
            let left = self.deadline.saturating_duration_since(Instant::now());
            let line = self.lines.recv_timeout(left).map_err(|error| match error {
                mpsc::RecvTimeoutError::Timeout => "The server didn't answer in time.".to_owned(),
                mpsc::RecvTimeoutError::Disconnected => "The server stopped before answering.".to_owned(),
            })?;
            let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
            if message.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = message.get("error") {
                let text = error.get("message").and_then(Value::as_str).unwrap_or("unknown error");
                return Err(format!("The server refused: {text}"));
            }
            return message.get("result").cloned().ok_or_else(|| "The server's answer had no result.".to_owned());
        }
    }

    fn call(&mut self, id: u64, tool: &str, arguments: &Value) -> Result<Value, String> {
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": "tools/call",
                         "params": {"name": tool, "arguments": arguments}}))?;
        self.wait_for(id)
    }

    /// Says hello as MCP asks. Returns the server's name.
    fn hello(&mut self) -> Result<String, String> {
        self.send(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "project-stratagem-desktop", "version": env!("CARGO_PKG_VERSION")},
        }}))?;
        let hello = self.wait_for(1)?;
        if hello.get("protocolVersion").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err("The server didn't say which MCP version it speaks.".to_owned());
        }
        let server_name = hello.pointer("/serverInfo/name").and_then(Value::as_str).unwrap_or("").to_owned();
        self.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        Ok(server_name)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Starts the server, says hello, lists its tools and closes it again.
/// Nothing is called on the server. Gives up after `timeout`.
pub fn check_server(command: &str, args: &[String], timeout: Duration) -> Result<CheckResult, String> {
    let mut session = Session::start(command, args, timeout)?;
    let server_name = session.hello()?;
    let mut tools = Vec::new();
    let mut cursor: Option<String> = None;
    for page in 0..20u64 {
        let params = cursor.as_ref().map(|cursor| json!({"cursor": cursor})).unwrap_or_else(|| json!({}));
        session.send(json!({"jsonrpc": "2.0", "id": 2 + page, "method": "tools/list", "params": params}))?;
        let next = parse_tools_page(&session.wait_for(2 + page)?, &mut tools)?;
        match next {
            Some(next) if Some(&next) != cursor.as_ref() => cursor = Some(next),
            _ => break,
        }
    }
    Ok(CheckResult { server_name, tools })
}

/// Longest tool result passed back to the model, which reads only 512 bytes at a time.
pub const MAX_RESULT_CHARS: usize = 300;

/// The text of a `tools/call` result, shortened for the model.
pub fn result_text(result: &Value) -> String {
    let mut text = result
        .get("content")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| match part.get("type").and_then(Value::as_str) {
                    Some("text") => part.get("text").and_then(Value::as_str).map(str::to_owned),
                    Some(other) => Some(format!("[{other}]")),
                    None => None,
                })
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    if text.trim().is_empty() {
        text = "(no output)".to_owned();
    }
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        text = format!("Error: {text}");
    }
    shorten(text.trim(), MAX_RESULT_CHARS)
}

pub fn shorten(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    let mut short: String = text.chars().take(limit.saturating_sub(1)).collect();
    short = short.trim_end().to_owned();
    short.push('…');
    short
}

/// Starts the server, calls one tool and closes it again. `studio`: the
/// server is Guts & Bolts Studio, whose answers are shortened from its
/// structured result (gnb_studio::answer).
pub fn call_tool(command: &str, args: &[String], tool: &str, arguments: &Value, timeout: Duration, studio: bool) -> Result<String, String> {
    let mut session = Session::start(command, args, timeout)?;
    session.hello()?;
    let result = session.call(2, tool, arguments)?;
    Ok(studio_or_plain(tool, &result, studio))
}

fn studio_or_plain(tool: &str, result: &Value, studio: bool) -> String {
    if studio {
        if let Some(answer) = result.get("structuredContent").and_then(|data| crate::gnb_studio::answer(tool, data)) {
            return answer;
        }
    }
    result_text(result)
}

/// `test_game`: plays the game open in Guts & Bolts Studio for `seconds`,
/// reads the errors from that playtest, and stops it again (stopping puts
/// the game back exactly as it was). One server start for all three steps.
pub fn test_game(command: &str, args: &[String], seconds: u64, timeout: Duration) -> Result<String, String> {
    let mut session = Session::start(command, args, timeout + Duration::from_secs(seconds))?;
    session.hello()?;
    let started = session.call(2, "playtest", &json!({"action": "start"}))?;
    let started = started.get("structuredContent").cloned().unwrap_or(Value::Null);
    if started.get("success").and_then(Value::as_bool) == Some(false) {
        return Ok(crate::gnb_studio::answer("playtest", &started).unwrap_or_else(|| "Error: the playtest didn't start.".to_owned()));
    }
    thread::sleep(Duration::from_secs(seconds));
    let errors = session.call(3, "get_errors", &json!({"run": "latest"}));
    // Always stop, even if reading the errors failed.
    let _ = session.call(4, "playtest", &json!({"action": "stop"}));
    let errors = errors?;
    let data = errors.get("structuredContent").cloned().unwrap_or(Value::Null);
    Ok(crate::gnb_studio::test_answer(seconds, &data))
}

/// Keeps the permission picked for tools that are still there after a new check.
pub fn merge_tools(old: &[McpTool], found: Vec<FoundTool>) -> Vec<McpTool> {
    found
        .into_iter()
        .map(|FoundTool { name, description, arguments, .. }| {
            let permission = old.iter().find(|tool| tool.name == name).and_then(|tool| tool.permission);
            McpTool { name, description, permission, arguments }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(name: &str, description: &str) -> FoundTool {
        FoundTool { name: name.into(), description: description.into(), arguments: Vec::new(), title: String::new() }
    }

    fn server(id: &str) -> McpServer {
        McpServer { id: id.into(), command: "npx".into(), args: vec![], enabled: true, permission: Permission::Ask, tools: vec![] }
    }

    #[test]
    fn server_ids_follow_the_python_rule() {
        assert!(valid_server_id("docs_1-a"));
        for bad in ["", "has space", "dot.name", &"x".repeat(65)] {
            assert!(!valid_server_id(bad), "{bad}");
        }
    }

    #[test]
    fn new_servers_are_checked() {
        let list = vec![server("docs")];
        assert!(validate_new(&list, "Docs", "npx").is_err());
        assert!(validate_new(&list, "code", " ").is_err());
        assert!(validate_new(&list, "code", "python").is_ok());
    }

    #[test]
    fn args_split_with_quotes() {
        assert_eq!(split_args(r#"-y  @scope/server "C:\My Files" """#).unwrap(), vec!["-y", "@scope/server", r"C:\My Files", ""]);
        assert!(split_args("\"open").is_err());
        let args = vec!["-y".to_owned(), "C:\\My Files".to_owned()];
        assert_eq!(split_args(&join_args(&args)).unwrap(), args);
    }

    #[test]
    fn permission_file_matches_permission_store_format() {
        let mut docs = server("docs");
        docs.permission = Permission::Allow;
        docs.tools = vec![
            McpTool { name: "search".into(), description: String::new(), permission: None, arguments: Vec::new() },
            McpTool { name: "delete".into(), description: String::new(), permission: Some(Permission::Deny), arguments: Vec::new() },
            McpTool { name: "read".into(), description: String::new(), permission: Some(Permission::Ask), arguments: Vec::new() },
        ];
        let mut off = server("off");
        off.enabled = false;
        off.permission = Permission::Allow;
        off.tools = vec![McpTool { name: "x".into(), description: String::new(), permission: Some(Permission::Allow), arguments: Vec::new() }];
        let file = permission_file(&[docs, server("plain"), off]);
        assert_eq!(file["version"], 1);
        assert_eq!(
            file["records"],
            json!([
                {"scope": "server", "name": "docs", "decision": "allow", "expires_at": null},
                {"scope": "server", "name": "off", "decision": "deny", "expires_at": null},
                {"scope": "tool", "name": "docs.delete", "decision": "deny", "expires_at": null},
            ])
        );
    }

    #[test]
    fn servers_file_lists_commands() {
        let mut docs = server("docs");
        docs.args = vec!["-y".into(), "docs-server".into()];
        assert_eq!(servers_file(&[docs])["servers"]["docs"], json!({"command": "npx", "args": ["-y", "docs-server"], "enabled": true}));
    }

    #[test]
    fn tools_pages_parse_and_bad_ones_fail() {
        let mut tools = Vec::new();
        let next = parse_tools_page(&json!({"tools": [{"name": "a", "description": " Finds "}], "nextCursor": "p2"}), &mut tools).unwrap();
        assert_eq!(next.as_deref(), Some("p2"));
        assert_eq!(tools, vec![found("a", "Finds")]);
        parse_tools_page(&json!({"tools": [{"name": "w", "inputSchema": {"properties": {"city": {}, "days": {}}}}]}), &mut tools).unwrap();
        assert_eq!(tools[1].arguments, vec!["city".to_owned(), "days".to_owned()]);
        assert!(parse_tools_page(&json!({"tools": [{"description": "x"}]}), &mut tools).is_err());
        assert!(parse_tools_page(&json!({}), &mut tools).is_err());
    }

    #[test]
    fn merge_keeps_choices_for_tools_still_there() {
        let old = vec![McpTool { name: "a".into(), description: String::new(), permission: Some(Permission::Deny), arguments: Vec::new() }];
        let merged = merge_tools(&old, vec![found("a", "new"), found("b", "")]);
        assert_eq!(merged[0].permission, Some(Permission::Deny));
        assert_eq!(merged[0].description, "new");
        assert_eq!(merged[1].permission, None);
    }

    #[test]
    fn saved_settings_without_new_fields_still_load() {
        let loaded: McpServer = serde_json::from_str(r#"{"id":"docs","command":"npx"}"#).unwrap();
        assert!(loaded.enabled);
        assert_eq!(loaded.permission, Permission::Ask);
    }

    #[test]
    fn check_talks_to_a_real_stdio_server() {
        // A tiny MCP server written in Python, which is on the CI machines.
        let script = r#"
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        out = {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "fake"}}
    elif msg.get("method") == "tools/list":
        if msg.get("params", {}).get("cursor") == "p2":
            out = {"tools": [{"name": "write", "inputSchema": {}}]}
        else:
            out = {"tools": [{"name": "read", "description": "Read a file", "inputSchema": {}}], "nextCursor": "p2"}
    else:
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": out}), flush=True)
"#;
        let python = if cfg!(windows) { "python" } else { "python3" };
        if Command::new(python).arg("--version").output().is_err() {
            eprintln!("python not found; skipping");
            return;
        }
        let result = check_server(python, &["-c".into(), script.into()], Duration::from_secs(20)).unwrap();
        assert_eq!(result.server_name, "fake");
        assert_eq!(result.tools, vec![found("read", "Read a file"), found("write", "")]);
    }

    #[test]
    fn call_runs_one_tool_on_a_real_stdio_server() {
        let script = r#"
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        out = {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "fake"}}
    elif msg.get("method") == "tools/call":
        p = msg["params"]
        out = {"content": [{"type": "text", "text": p["name"] + ":" + p["arguments"]["city"]}]}
    else:
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": out}), flush=True)
"#;
        let python = if cfg!(windows) { "python" } else { "python3" };
        if Command::new(python).arg("--version").output().is_err() {
            eprintln!("python not found; skipping");
            return;
        }
        let text = call_tool(python, &["-c".into(), script.into()], "weather", &json!({"city": "Oslo"}), Duration::from_secs(20), false).unwrap();
        assert_eq!(text, "weather:Oslo");
    }

    /// Runs only where a Guts & Bolts Studio is open with its tool server on:
    /// STRATAGEM_GNB_STUDIO=/path/to/GutsAndBolts cargo test test_game_on_a_real_studio
    #[test]
    fn test_game_on_a_real_studio() {
        let Ok(program) = std::env::var("STRATAGEM_GNB_STUDIO") else { return };
        let args = vec![crate::gnb_studio::BRIDGE_ARG.to_owned()];
        let answer = test_game(&program, &args, 2, Duration::from_secs(60)).unwrap();
        assert!(answer.starts_with("Played the game for 2 seconds."), "{answer}");
        let tree = call_tool(&program, &args, "get_game_tree", &json!({"depth": 1}), Duration::from_secs(60), true).unwrap();
        assert!(tree.starts_with("Workspace") || tree.contains("Workspace"), "{tree}");
    }

    #[test]
    fn results_are_flattened_marked_and_shortened() {
        assert_eq!(result_text(&json!({"content": [{"type": "text", "text": "a"}, {"type": "image"}]})), "a\n[image]");
        assert_eq!(result_text(&json!({"content": [{"type": "text", "text": "nope"}], "isError": true})), "Error: nope");
        assert_eq!(result_text(&json!({})), "(no output)");
        let long = result_text(&json!({"content": [{"type": "text", "text": "x".repeat(1000)}]}));
        assert_eq!(long.chars().count(), MAX_RESULT_CHARS);
    }

    #[test]
    fn check_reports_a_missing_program() {
        let error = check_server("stratagem-no-such-program", &[], Duration::from_secs(5)).unwrap_err();
        assert!(error.starts_with("Couldn't find the program stratagem-no-such-program"), "{error}");
    }

    #[test]
    fn missing_npx_points_to_nodejs() {
        let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
        assert!(start_error("npx", &missing).contains("It comes with Node.js"));
        assert!(start_error("C:\\tools\\NPX.cmd", &missing).contains("Node.js"));
        assert!(start_error("python", &missing).contains("Check that it's installed"));
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert!(start_error("npx", &denied).starts_with("Couldn't start npx:"));
    }

    #[test]
    fn programs_are_found_with_windows_extensions() {
        let root = std::env::temp_dir().join(format!("stratagem-mcp-find-{}", uuid::Uuid::new_v4().simple()));
        let (first, node) = (root.join("first"), root.join("nodejs"));
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&node).unwrap();
        fs::write(node.join("npx.cmd"), "").unwrap();
        fs::write(node.join("node.exe"), "").unwrap();
        let dirs = [first.clone(), node.clone()];
        let exts = [".exe", ".cmd", ".bat"];
        assert_eq!(find_program("npx", &dirs, &exts), Some(node.join("npx.cmd")));
        assert_eq!(find_program("node", &dirs, &exts), Some(node.join("node.exe")));
        assert_eq!(find_program("npx.cmd", &dirs, &exts), Some(node.join("npx.cmd")));
        assert_eq!(find_program("uvx", &dirs, &exts), None);
        assert_eq!(find_program("C:\\x\\npx", &dirs, &exts).filter(|_| cfg!(windows)), None);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn downloaders_get_a_long_first_check() {
        assert_eq!(check_timeout("npx"), Duration::from_secs(180));
        assert_eq!(check_timeout("C:\\Program Files\\nodejs\\npx.cmd"), Duration::from_secs(180));
        assert_eq!(check_timeout("python"), Duration::from_secs(30));
        assert!(downloads_first("uvx") && !downloads_first("node"));
    }

    #[test]
    fn empty_boxes_are_named() {
        assert!(validate_new(&[], "", "npx").unwrap_err().starts_with("The Name box is empty"));
        assert!(validate_new(&[], "files", " ").unwrap_err().starts_with("The Program box is empty"));
        assert!(validate_new(&[], "my files", "npx").unwrap_err().starts_with("Use a short name"));
        assert!(validate_new(&[], "files", "npx").is_ok());
    }
}
