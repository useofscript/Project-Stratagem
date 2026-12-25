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
    path::Path,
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
    if !valid_server_id(id) {
        return Err("Use a short name with letters, numbers, - or _ (no spaces).".to_owned());
    }
    if servers.iter().any(|server| server.id.eq_ignore_ascii_case(id)) {
        return Err(format!("There's already a server called {id}."));
    }
    if command.trim().is_empty() {
        return Err("Enter the program that starts the server, for example npx or python.".to_owned());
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
    pub tools: Vec<(String, String)>,
}

/// Reads `tools` from one tools/list page, returning the next cursor.
pub fn parse_tools_page(result: &Value, tools: &mut Vec<(String, String)>) -> Result<Option<String>, String> {
    let list = result.get("tools").and_then(Value::as_array).ok_or("The server's tool list was not in the expected format.")?;
    for tool in list {
        let name = tool.get("name").and_then(Value::as_str).filter(|name| !name.trim().is_empty());
        let Some(name) = name else { return Err("The server listed a tool without a name.".to_owned()) };
        let description = tool.get("description").and_then(Value::as_str).unwrap_or("").trim().to_owned();
        tools.push((name.to_owned(), description));
    }
    Ok(result.get("nextCursor").and_then(Value::as_str).map(str::to_owned))
}

/// Starts the server, says hello, lists its tools and closes it again.
/// Nothing is called on the server. Gives up after `timeout`.
pub fn check_server(command: &str, args: &[String], timeout: Duration) -> Result<CheckResult, String> {
    let mut process = Command::new(command);
    process.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        process.creation_flags(0x08000000);
    }
    let mut child = process.spawn().map_err(|error| format!("Couldn't start {command}: {error}"))?;
    let mut stdin = child.stdin.take().ok_or("Couldn't talk to the server.")?;
    let stdout = child.stdout.take().ok_or("Couldn't read from the server.")?;
    let (lines_tx, lines) = mpsc::channel::<String>();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if lines_tx.send(line).is_err() {
                break;
            }
        }
    });
    let deadline = Instant::now() + timeout;
    let result = (|| {
        let mut send = |message: Value| -> Result<(), String> {
            let mut text = message.to_string();
            text.push('\n');
            stdin.write_all(text.as_bytes()).and_then(|_| stdin.flush()).map_err(|_| "The server closed before answering.".to_owned())
        };
        let wait_for = |id: u64| -> Result<Value, String> {
            loop {
                let left = deadline.saturating_duration_since(Instant::now());
                let line = lines.recv_timeout(left).map_err(|error| match error {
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
        };
        send(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "project-stratagem-desktop", "version": env!("CARGO_PKG_VERSION")},
        }}))?;
        let hello = wait_for(1)?;
        if hello.get("protocolVersion").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err("The server didn't say which MCP version it speaks.".to_owned());
        }
        let server_name = hello.pointer("/serverInfo/name").and_then(Value::as_str).unwrap_or("").to_owned();
        send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for page in 0..20u64 {
            let params = cursor.as_ref().map(|cursor| json!({"cursor": cursor})).unwrap_or_else(|| json!({}));
            send(json!({"jsonrpc": "2.0", "id": 2 + page, "method": "tools/list", "params": params}))?;
            let next = parse_tools_page(&wait_for(2 + page)?, &mut tools)?;
            match next {
                Some(next) if Some(&next) != cursor.as_ref() => cursor = Some(next),
                _ => break,
            }
        }
        Ok(CheckResult { server_name, tools })
    })();
    drop(stdin);
    let _ = child.kill();
    let _ = child.wait();
    result
}

/// Keeps the permission picked for tools that are still there after a new check.
pub fn merge_tools(old: &[McpTool], found: Vec<(String, String)>) -> Vec<McpTool> {
    found
        .into_iter()
        .map(|(name, description)| {
            let permission = old.iter().find(|tool| tool.name == name).and_then(|tool| tool.permission);
            McpTool { name, description, permission }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
            McpTool { name: "search".into(), description: String::new(), permission: None },
            McpTool { name: "delete".into(), description: String::new(), permission: Some(Permission::Deny) },
            McpTool { name: "read".into(), description: String::new(), permission: Some(Permission::Ask) },
        ];
        let mut off = server("off");
        off.enabled = false;
        off.permission = Permission::Allow;
        off.tools = vec![McpTool { name: "x".into(), description: String::new(), permission: Some(Permission::Allow) }];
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
        assert_eq!(tools, vec![("a".to_owned(), "Finds".to_owned())]);
        assert!(parse_tools_page(&json!({"tools": [{"description": "x"}]}), &mut tools).is_err());
        assert!(parse_tools_page(&json!({}), &mut tools).is_err());
    }

    #[test]
    fn merge_keeps_choices_for_tools_still_there() {
        let old = vec![McpTool { name: "a".into(), description: String::new(), permission: Some(Permission::Deny) }];
        let merged = merge_tools(&old, vec![("a".into(), "new".into()), ("b".into(), String::new())]);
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
        assert_eq!(result.tools, vec![("read".into(), "Read a file".into()), ("write".into(), String::new())]);
    }

    #[test]
    fn check_reports_a_missing_program() {
        let error = check_server("stratagem-no-such-program", &[], Duration::from_secs(5)).unwrap_err();
        assert!(error.starts_with("Couldn't start"), "{error}");
    }
}
