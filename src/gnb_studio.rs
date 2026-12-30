//! Guts & Bolts Studio as a tool server.
//!
//! Studio has its own MCP server (Assistant tab > "Connect AI apps to Studio
//! (MCP)"). The app reaches it by starting `GutsAndBolts --mcp`, which passes
//! each message on to the Studio that's open. This file holds what is special
//! about that server: how to fill it in, which tools only look (allowed by
//! default), which ones are never allowed by default (publishing, managing the
//! online game), and which always ask, whatever the setting (saving, which can
//! write over a game file on this PC). See docs/GAME_BUILDING.md.

use crate::mcp::{McpServer, Permission};
use serde_json::Value;

/// The name the "Fill in Guts & Bolts Studio" button gives the server.
pub const SERVER_ID: &str = "guts-and-bolts";
/// The name Studio's MCP server says it has.
pub const SERVER_NAME: &str = "guts-and-bolts-studio";
/// The argument that makes Studio's program pass messages to the open Studio.
pub const BRIDGE_ARG: &str = "--mcp";

/// Tools that only look at the game (Studio marks them read-only). Allowed
/// without asking unless the user picks something else.
pub const LOOK_ONLY: &[&str] = &[
    "get_engine_info",
    "get_game_tree",
    "find_objects",
    "get_object",
    "read_script",
    "get_output",
    "get_errors",
    "diagnose_object",
    "validate_scene",
    "analyze_scene_performance",
    "analyze_script_dependencies",
    "phone_check",
    "stress_test",
    "find_path",
    "get_runtime_state",
    "screenshot",
];

/// Tools that put things online or change the published game: "Never allow"
/// until the user changes it themselves.
pub const NEVER_BY_DEFAULT: &[&str] = &["publish_game", "manage_game"];

/// Tools that always ask, even when set to "Always allow". `save_game` can
/// write over a game file on this computer.
pub const ALWAYS_ASK: &[&str] = &["save_game"];

/// Extra words `find_tools` matches for the Studio tools a game build uses
/// most. The Python practice chats use the same list (`studio_practice.KEYWORDS`).
pub const KEYWORDS: &[(&str, &str)] = &[
    (
        "build",
        "build make map level house castle obby course platform platforms stairs wall walls parts guts bolts studio",
    ),
    (
        "create_script",
        "script scripts code lua write make add new guts bolts studio",
    ),
    ("edit_script", "fix script code change edit error bug lua"),
    ("read_script", "read script code show lua"),
    ("playtest", "playtest test play run start stop try game"),
    (
        "get_errors",
        "errors error bug bugs broken wrong check script",
    ),
    (
        "get_game_tree",
        "game tree objects scene what look see list guts bolts studio",
    ),
    (
        "insert_object",
        "insert add object part spawn spawnlocation",
    ),
    ("save_game", "save file keep"),
    ("validate_scene", "check problems validate whole game"),
    ("get_output", "output print printed log"),
];

/// The extra find_tools words for one Studio tool ("" for the rest).
pub fn keywords(tool: &str) -> &'static str {
    KEYWORDS
        .iter()
        .find(|(name, _)| *name == tool)
        .map(|(_, words)| *words)
        .unwrap_or("")
}

/// Studio describes each tool in hundreds of words, which would drown the
/// model's short window and make every search match every tool. Its short
/// title says the same thing in one line, so that is what the model sees.
pub fn short_descriptions(found: Vec<crate::mcp::FoundTool>) -> Vec<crate::mcp::FoundTool> {
    found
        .into_iter()
        .map(|mut tool| {
            if !tool.title.is_empty() {
                tool.description = tool.title.clone();
            }
            tool
        })
        .collect()
}

/// Is this server Guts & Bolts Studio?
pub fn is_studio(server: &McpServer) -> bool {
    if server.id == SERVER_ID {
        return true;
    }
    // Split on both kinds of slash, so a Windows path reads the same everywhere.
    let name = server
        .command
        .trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    let program = name.strip_suffix(".exe").unwrap_or(&name);
    program == "gutsandbolts" && server.args.iter().any(|arg| arg == BRIDGE_ARG)
}

/// The permission a newly found Studio tool starts with (`None`: same as the server).
pub fn starting_permission(tool: &str) -> Option<Permission> {
    if NEVER_BY_DEFAULT.contains(&tool) {
        Some(Permission::Deny)
    } else if LOOK_ONLY.contains(&tool) {
        Some(Permission::Allow)
    } else {
        None
    }
}

/// Does this tool always ask, whatever its setting says?
pub fn always_asks(server: &McpServer, tool: &str) -> bool {
    ALWAYS_ASK.contains(&tool) && is_studio(server)
}

/// Gives Studio tools that have no choice yet their starting permission.
pub fn apply_starting_permissions(server: &mut McpServer) {
    if !is_studio(server) {
        return;
    }
    for tool in &mut server.tools {
        if tool.permission.is_none() {
            tool.permission = starting_permission(&tool.name);
        }
    }
}

/// Where Studio's program might be: next to this app, or on the PATH.
pub fn find_program() -> Option<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    crate::mcp::find_program("GutsAndBolts", &dirs, &["exe"])
}

/// How to find Studio's program when the app couldn't.
pub const WHERE_IS_IT: &str = "Open Guts & Bolts Studio, go to the Assistant tab, open \"Connect AI apps to Studio (MCP)\" and \
switch on \"Let AI apps use Studio (MCP)\". The Claude Desktop box there shows the full path of the program: paste it into Program.";

// ---------------------------------------------------------------------------
// test_game: the self-check
// ---------------------------------------------------------------------------

/// The app's own tool that plays the game in Studio and reads its errors.
pub const TEST_TOOL: &str = "test_game";
pub const DEFAULT_SECONDS: u64 = 5;
pub const MAX_SECONDS: u64 = 20;

/// The tool as the model sees it (`find_tools` finds it when Studio is set up).
pub fn test_spec(server: &str, permission: Permission) -> crate::tools::ToolSpec {
    crate::tools::ToolSpec {
        name: TEST_TOOL.to_owned(),
        description: "Play the game in Guts & Bolts Studio and read its errors.".to_owned(),
        arguments: vec!["seconds".to_owned()],
        source: crate::tools::Source::Mcp { server: server.to_owned() },
        keywords: "test play playtest run try game check errors error bug broken work works guts bolts studio".to_owned(),
        permission,
    }
}

/// How long to play: the model's `seconds`, kept between 2 and 20.
pub fn test_seconds(arguments: &Value) -> u64 {
    arguments
        .get("seconds")
        .and_then(Value::as_f64)
        .map(|s| s.round().clamp(2.0, MAX_SECONDS as f64) as u64)
        .unwrap_or(DEFAULT_SECONDS)
}

/// What test_game answers, from the playtest's get_errors result.
pub fn test_answer(seconds: u64, errors: &Value) -> String {
    let played = format!("Played the game for {}.", plural(seconds, "second"));
    match answer("get_errors", errors) {
        Some(found) if found.starts_with("Error:") => {
            format!("{played} Couldn't read the errors. {found}")
        }
        Some(found) => crate::mcp::shorten(&format!("{played} {found}"), MAX_ANSWER_CHARS),
        None => format!("{played} Couldn't read the errors."),
    }
}

/// Studio's server and the permission `test_game` follows (the same as the
/// `playtest` tool), if Studio is set up and switched on.
pub fn test_server(servers: &[McpServer]) -> Option<(String, Permission)> {
    servers
        .iter()
        .filter(|server| server.enabled && is_studio(server))
        .find_map(|server| {
            let tool = server.tools.iter().find(|tool| tool.name == "playtest")?;
            let permission = server.permission_for(tool);
            (permission != Permission::Deny).then(|| (server.id.clone(), permission))
        })
}

// ---------------------------------------------------------------------------
// Short answers
// ---------------------------------------------------------------------------

/// Longest Studio answer passed back to the model (it reads 2,048 word pieces).
pub const MAX_ANSWER_CHARS: usize = 800;
/// Most errors, problems or output lines listed in one answer.
const MAX_LISTED: usize = 3;

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

fn count(value: &Value, key: &str) -> u64 {
    value.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn plural(n: u64, word: &str) -> String {
    if n == 1 {
        format!("1 {word}")
    } else {
        format!("{n} {word}s")
    }
}

/// "ServerScriptService.Coins" -> "ServerScriptService".
fn parent_of(path: &str) -> &str {
    path.rsplit_once('.')
        .map(|(parent, _)| parent)
        .unwrap_or(path)
}

fn syntax(data: &Value) -> String {
    match data.get("syntax") {
        Some(found) if found.get("ok").and_then(Value::as_bool) == Some(false) => {
            format!(" Syntax error: {}", text(found, "error"))
        }
        Some(_) => " No syntax errors.".to_owned(),
        None => String::new(),
    }
}

fn listed(items: &[Value], key: &str) -> String {
    let mut lines: Vec<String> = items
        .iter()
        .take(MAX_LISTED)
        .map(|item| format!("- {}", text(item, key)))
        .collect();
    if items.len() > MAX_LISTED {
        lines.push(format!("- and {} more", items.len() - MAX_LISTED));
    }
    lines.join("\n")
}

/// A short, plain answer for one Studio tool call, made from the structured
/// result Studio sends with it. `None` when there is no structured result.
/// The Python practice chats write the same answers (`studio_practice.answer`);
/// model/tests/fixtures/gnb_studio_golden.json checks both.
pub fn answer(tool: &str, data: &Value) -> Option<String> {
    if !data.is_object() {
        return None;
    }
    if data.get("success").and_then(Value::as_bool) == Some(false) {
        let error = data.get("error").cloned().unwrap_or(Value::Null);
        let mut line = format!("Error: {}", text(&error, "message"));
        let next = text(&error, "suggested_action");
        if !next.is_empty() {
            line.push(' ');
            line.push_str(next);
        }
        if let Some(choices) = error.get("valid_choices").and_then(Value::as_array) {
            let names: Vec<&str> = choices.iter().filter_map(Value::as_str).take(8).collect();
            line.push_str(&format!(" Choices: {}.", names.join(", ")));
        }
        return Some(line);
    }
    let answer = match tool {
        "build" => {
            let mut line = format!(
                "Built {} in {} ({}).",
                plural(count(data, "count"), "part"),
                text(data, "path"),
                text(data, "object_id")
            );
            if let Some(first) = data
                .get("warnings")
                .and_then(Value::as_array)
                .and_then(|w| w.first())
                .and_then(Value::as_str)
            {
                line.push_str(&format!(" Warning: {first}"));
            }
            line
        }
        "create_script" | "insert_object" => {
            let path = text(data, "path");
            let mut line = format!(
                "Made {} {} ({}) in {}.",
                text(data, "class"),
                text(data, "name"),
                text(data, "object_id"),
                parent_of(path)
            );
            line.push_str(&syntax(data));
            line
        }
        "edit_script" => {
            let path = data
                .pointer("/resulting_state/path")
                .and_then(Value::as_str)
                .unwrap_or("");
            format!(
                "Changed {} ({}).{}",
                if path.is_empty() { "the script" } else { path },
                text(data, "object_id"),
                syntax(data)
            )
        }
        "read_script" => format!(
            "{} ({}):\n{}",
            text(data, "object_id"),
            plural(count(data, "lines"), "line"),
            text(data, "source").trim_end()
        ),
        "playtest" => {
            if data.get("playing").and_then(Value::as_bool) == Some(true) {
                "Playtest running.".to_owned()
            } else {
                "Playtest stopped. The game is back how it was before Play.".to_owned()
            }
        }
        "get_errors" => {
            let errors = data
                .get("errors")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let warnings = count(data, "warning_count");
            let mut line = if errors.is_empty() {
                "No errors.".to_owned()
            } else {
                format!(
                    "{}:\n{}",
                    plural(errors.len() as u64, "error"),
                    listed(&errors, "text")
                )
            };
            if warnings > 0 {
                line.push_str(&format!("\n{}.", plural(warnings, "warning")));
            }
            line
        }
        "validate_scene" => {
            let findings = data
                .get("findings")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if findings.is_empty() {
                "No problems found.".to_owned()
            } else {
                format!(
                    "{}:\n{}",
                    plural(findings.len() as u64, "problem"),
                    listed(&findings, "message")
                )
            }
        }
        "save_game" => {
            let file = text(data, "file");
            if data.get("saved").and_then(Value::as_bool) == Some(true) && !file.is_empty() {
                format!("Saved to {file}.")
            } else if file.is_empty() {
                "Not saved to a file yet.".to_owned()
            } else if data.get("unsaved_changes").and_then(Value::as_bool) == Some(true) {
                format!("{file} has unsaved changes.")
            } else {
                format!("{file} is up to date.")
            }
        }
        "get_game_tree" => text(data, "tree").trim_end().to_owned(),
        "get_output" => {
            let lines = data
                .get("lines")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let start = lines.len().saturating_sub(8);
            let texts: Vec<&str> = lines[start..]
                .iter()
                .map(|line| text(line, "text"))
                .collect();
            if texts.is_empty() {
                "The Output is empty.".to_owned()
            } else {
                texts.join("\n")
            }
        }
        _ => return None,
    };
    Some(crate::mcp::shorten(answer.trim(), MAX_ANSWER_CHARS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::McpTool;

    fn studio(id: &str, command: &str, args: &[&str]) -> McpServer {
        McpServer {
            id: id.into(),
            command: command.into(),
            args: args.iter().map(|arg| arg.to_string()).collect(),
            enabled: true,
            permission: Permission::Ask,
            tools: Vec::new(),
        }
    }

    fn tool(name: &str) -> McpTool {
        McpTool {
            name: name.into(),
            description: String::new(),
            permission: None,
            arguments: Vec::new(),
        }
    }

    #[test]
    fn studio_is_known_by_its_name_or_its_program() {
        assert!(is_studio(&studio(SERVER_ID, "anything", &[])));
        assert!(is_studio(&studio(
            "gb",
            r"C:\Games\Guts-and-Bolts\build\GutsAndBolts.exe",
            &["--mcp"]
        )));
        assert!(is_studio(&studio(
            "gb",
            "/home/me/gb/build/GutsAndBolts",
            &["--mcp"]
        )));
        assert!(!is_studio(&studio(
            "gb",
            "/home/me/gb/build/GutsAndBolts",
            &[]
        )));
        assert!(!is_studio(&studio(
            "files",
            "npx",
            &["-y", "server-filesystem"]
        )));
    }

    #[test]
    fn new_tools_start_safe() {
        let mut server = studio(SERVER_ID, "GutsAndBolts", &["--mcp"]);
        server.tools = [
            "get_errors",
            "build",
            "publish_game",
            "save_game",
            "manage_game",
        ]
        .iter()
        .map(|name| tool(name))
        .collect();
        server.tools[1].permission = Some(Permission::Deny); // the user's own choice stays
        apply_starting_permissions(&mut server);
        let permissions: Vec<_> = server
            .tools
            .iter()
            .map(|tool| server.permission_for(tool))
            .collect();
        assert_eq!(
            permissions,
            [
                Permission::Allow,
                Permission::Deny,
                Permission::Deny,
                Permission::Ask,
                Permission::Deny
            ]
        );
    }

    #[test]
    fn saving_always_asks_even_when_allowed() {
        let mut server = studio(SERVER_ID, "GutsAndBolts", &["--mcp"]);
        let mut save = tool("save_game");
        save.permission = Some(Permission::Allow);
        server.tools = vec![save];
        assert_eq!(server.permission_for(&server.tools[0]), Permission::Ask);
        assert!(always_asks(&server, "save_game"));
        // Another server's save_game is up to its own setting.
        let mut other = studio("notes", "npx", &[]);
        other.permission = Permission::Allow;
        other.tools = vec![tool("save_game")];
        assert_eq!(other.permission_for(&other.tools[0]), Permission::Allow);
    }

    #[test]
    fn studio_tools_use_their_short_titles() {
        let found = vec![crate::mcp::FoundTool {
            name: "build".into(),
            description: "Makes up to 500 parts in ONE call...\n\nWHEN TO USE: ...".into(),
            arguments: vec!["parts".into()],
            title: "Build many parts at once (a map, a house, a bridge)".into(),
        }];
        let tidy = short_descriptions(found);
        assert_eq!(
            tidy[0].description,
            "Build many parts at once (a map, a house, a bridge)"
        );
        assert!(keywords("build").contains("obby"));
        assert_eq!(keywords("undo"), "");
    }

    #[test]
    fn answers_match_the_golden_file() {
        let golden: Value = serde_json::from_str(include_str!(
            "../model/tests/fixtures/gnb_studio_golden.json"
        ))
        .unwrap();
        let cases = golden["cases"].as_array().unwrap();
        assert!(cases.len() >= 15);
        for case in cases {
            let tool = case["tool"].as_str().unwrap();
            let expected = case["answer"].as_str().map(str::to_owned);
            assert_eq!(
                answer(tool, &case["structured"]),
                expected,
                "{}",
                case["name"]
            );
        }
        for case in golden["test_game"].as_array().unwrap() {
            assert_eq!(
                test_answer(case["seconds"].as_u64().unwrap(), &case["errors"]),
                case["answer"].as_str().unwrap()
            );
        }
    }

    #[test]
    fn test_game_seconds_stay_in_range() {
        assert_eq!(test_seconds(&serde_json::json!({})), DEFAULT_SECONDS);
        assert_eq!(
            test_seconds(&serde_json::json!({"seconds": 60})),
            MAX_SECONDS
        );
        assert_eq!(test_seconds(&serde_json::json!({"seconds": 0.4})), 2);
        assert_eq!(test_seconds(&serde_json::json!({"seconds": 7})), 7);
    }

    #[test]
    fn test_game_follows_the_playtest_permission() {
        let mut server = studio(SERVER_ID, "GutsAndBolts", &["--mcp"]);
        assert_eq!(test_server(std::slice::from_ref(&server)), None); // not checked yet: no tools
        server.tools = vec![tool("playtest")];
        assert_eq!(
            test_server(std::slice::from_ref(&server)),
            Some((SERVER_ID.to_owned(), Permission::Ask))
        );
        server.tools[0].permission = Some(Permission::Deny);
        assert_eq!(test_server(std::slice::from_ref(&server)), None);
        server.tools[0].permission = Some(Permission::Allow);
        server.enabled = false;
        assert_eq!(test_server(std::slice::from_ref(&server)), None);
    }

    #[test]
    fn other_servers_are_left_alone() {
        let mut server = studio("files", "npx", &[]);
        server.tools = vec![tool("get_errors")];
        apply_starting_permissions(&mut server);
        assert_eq!(server.tools[0].permission, None);
    }
}
