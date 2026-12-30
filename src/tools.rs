//! Tools in the chat: the built-in ones, the user's MCP tools, and the
//! search that lets Stratagem find a tool without the whole list in its
//! short context.
//!
//! The model is offered only `find_tools` and `remember` up front (see
//! `model/stratagem_model/builtin_tools.json`, the same file training uses).
//! `find_tools` searches the built-in `calculator` and `get_time` and every
//! MCP tool the user hasn't set to "Never allow", and answers with lines in
//! the same `- name(args): description` shape the model was trained on.

use crate::mcp::{McpServer, Permission};
use serde_json::{json, Value};

/// The tool list training and the app share.
pub const BUILTIN_JSON: &str = include_str!("../model/stratagem_model/builtin_tools.json");
/// Offered to the model in every request; everything else is found with `find_tools`.
pub const OFFERED: [&str; 2] = ["find_tools", "remember"];
/// Matches chat_format.MAX_TOOL_DESCRIPTION.
const MAX_DESCRIPTION: usize = 60;
const MAX_FOUND: usize = 3;
/// Most notes kept in one chat's memory, and the longest note.
pub const MAX_NOTES: usize = 8;
pub const MAX_NOTE_CHARS: usize = 160;

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Builtin,
    Mcp { server: String },
    /// `run_python`, in the app's sandbox (see sandbox.rs).
    Sandbox,
    /// `server_stats`, read off the UI thread (see server.rs).
    Server,
    /// `server_job`, which always asks first (see server_jobs.rs).
    ServerJob,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub arguments: Vec<String>,
    pub source: Source,
    /// Extra words `find_tools` matches on (built-in tools only).
    pub keywords: String,
    pub permission: Permission,
}

fn builtin_json() -> Vec<Value> {
    serde_json::from_str(BUILTIN_JSON).unwrap_or_default()
}

fn spec_from_json(tool: &Value) -> Option<ToolSpec> {
    let name = tool.get("name")?.as_str()?.to_owned();
    let arguments = tool
        .pointer("/parameters/properties")
        .and_then(Value::as_object)
        .map(|properties| properties.keys().cloned().collect())
        .unwrap_or_default();
    let keywords = match name.as_str() {
        "calculator" => "calculator calculate maths math sum add plus minus multiply divide number",
        "get_time" => "time date clock day today now hour",
        _ => "",
    };
    Some(ToolSpec {
        description: tool.get("description").and_then(Value::as_str).unwrap_or("").to_owned(),
        name,
        arguments,
        source: Source::Builtin,
        keywords: keywords.to_owned(),
        permission: Permission::Allow,
    })
}

/// The line the model sees for one OpenAI-style tool.
pub fn line_for_json(tool: &Value) -> String {
    let function = tool.get("function").unwrap_or(tool);
    spec_from_json(function).map(|spec| tool_line(&spec)).unwrap_or_default()
}

/// The OpenAI-style `tools` array sent with each chat request.
pub fn offered_tools() -> Vec<Value> {
    builtin_json()
        .into_iter()
        .filter(|tool| tool.get("name").and_then(Value::as_str).is_some_and(|name| OFFERED.contains(&name)))
        .map(|tool| json!({"type": "function", "function": tool}))
        .collect()
}

/// Every tool `find_tools` can find: built-in ones not offered up front,
/// then MCP tools on enabled servers that aren't set to "Never allow".
pub fn catalog(servers: &[McpServer]) -> Vec<ToolSpec> {
    let mut tools: Vec<ToolSpec> = builtin_json()
        .iter()
        .filter_map(spec_from_json)
        .filter(|tool| !OFFERED.contains(&tool.name.as_str()))
        .collect();
    for server in servers.iter().filter(|server| server.enabled) {
        for tool in &server.tools {
            let permission = server.permission_for(tool);
            if permission == Permission::Deny || tools.iter().any(|known| known.name == tool.name) {
                continue;
            }
            tools.push(ToolSpec {
                name: tool.name.clone(),
                description: tool.description.clone(),
                arguments: tool.arguments.clone(),
                source: Source::Mcp { server: server.id.clone() },
                keywords: if crate::gnb_studio::is_studio(server) { crate::gnb_studio::keywords(&tool.name).to_owned() } else { String::new() },
                permission,
            });
        }
    }
    tools
}

/// `- name(arg1, arg2): description`, exactly as chat_format.tool_line writes it.
pub fn tool_line(tool: &ToolSpec) -> String {
    let mut description = tool.description.split_whitespace().collect::<Vec<_>>().join(" ");
    if description.chars().count() > MAX_DESCRIPTION {
        description = description.chars().take(MAX_DESCRIPTION - 3).collect::<String>().trim_end().to_owned() + "...";
    }
    let line = format!("- {}({})", tool.name, tool.arguments.join(", "));
    if description.is_empty() {
        line
    } else {
        format!("{line}: {description}")
    }
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|char: char| !char.is_alphanumeric())
        .filter(|word| word.len() > 1)
        .map(|word| word.strip_suffix('s').filter(|stem| stem.len() > 2).unwrap_or(word).to_owned())
        .collect()
}

/// The best few tools for a search, as the lines the model reads.
pub fn find_tools(query: &str, catalog: &[ToolSpec]) -> String {
    let wanted = words(query);
    let mut scored: Vec<(usize, &ToolSpec)> = catalog
        .iter()
        .map(|tool| {
            let have = words(&format!("{} {} {}", tool.name.replace('_', " "), tool.description, tool.keywords));
            (wanted.iter().filter(|word| have.contains(word)).count(), tool)
        })
        .filter(|(score, _)| *score > 0)
        .collect();
    scored.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    if scored.is_empty() {
        return "No matching tools.".to_owned();
    }
    scored.iter().take(MAX_FOUND).map(|(_, tool)| tool_line(tool)).collect::<Vec<_>>().join("\n")
}

/// Works out `+ - * / %` and brackets on decimal numbers.
pub fn calculate(expression: &str) -> Result<String, String> {
    struct Parser<'a> {
        chars: std::iter::Peekable<std::str::Chars<'a>>,
    }
    impl Parser<'_> {
        fn skip(&mut self) {
            while self.chars.peek().is_some_and(|char| char.is_whitespace()) {
                self.chars.next();
            }
        }
        fn expression(&mut self) -> Result<f64, String> {
            let mut value = self.term()?;
            loop {
                self.skip();
                match self.chars.peek() {
                    Some('+') => { self.chars.next(); value += self.term()?; }
                    Some('-') => { self.chars.next(); value -= self.term()?; }
                    _ => return Ok(value),
                }
            }
        }
        fn term(&mut self) -> Result<f64, String> {
            let mut value = self.factor()?;
            loop {
                self.skip();
                match self.chars.peek() {
                    Some('*') | Some('x') | Some('×') => { self.chars.next(); value *= self.factor()?; }
                    Some('/') | Some('÷') => {
                        self.chars.next();
                        let divisor = self.factor()?;
                        if divisor == 0.0 {
                            return Err("can't divide by zero".to_owned());
                        }
                        value /= divisor;
                    }
                    Some('%') => { self.chars.next(); value %= self.factor()?; }
                    _ => return Ok(value),
                }
            }
        }
        fn factor(&mut self) -> Result<f64, String> {
            self.skip();
            match self.chars.peek() {
                Some('-') => { self.chars.next(); Ok(-self.factor()?) }
                Some('(') => {
                    self.chars.next();
                    let value = self.expression()?;
                    self.skip();
                    if self.chars.next() != Some(')') {
                        return Err("a bracket isn't closed".to_owned());
                    }
                    Ok(value)
                }
                Some(char) if char.is_ascii_digit() || *char == '.' => {
                    let mut number = String::new();
                    while let Some(char) = self.chars.peek().copied().filter(|char| char.is_ascii_digit() || *char == '.' || *char == ',') {
                        if char != ',' {
                            number.push(char);
                        }
                        self.chars.next();
                    }
                    number.parse::<f64>().map_err(|_| format!("{number} isn't a number"))
                }
                _ => Err("that isn't a sum I can work out".to_owned()),
            }
        }
    }
    if expression.chars().count() > 200 {
        return Err("that sum is too long".to_owned());
    }
    let mut parser = Parser { chars: expression.chars().peekable() };
    let value = parser.expression()?;
    parser.skip();
    if parser.chars.next().is_some() {
        return Err("that isn't a sum I can work out".to_owned());
    }
    if !value.is_finite() {
        return Err("the answer is too big".to_owned());
    }
    if value.fract() == 0.0 && value.abs() < 1e15 {
        Ok(format!("{}", value as i64))
    } else {
        Ok(format!("{}", (value * 1e6).round() / 1e6))
    }
}

/// Like "Monday 3 Jan 2027, 14:05", in the computer's own time zone.
pub fn now_text() -> String {
    chrono::Local::now().format("%A %-d %b %Y, %H:%M").to_string()
}

/// A note for the chat's memory, cleaned and shortened.
pub fn clean_note(note: &str) -> Option<String> {
    let note = note.split_whitespace().collect::<Vec<_>>().join(" ");
    (!note.is_empty()).then(|| crate::mcp::shorten(&note, MAX_NOTE_CHARS))
}

/// What one built-in tool answers, or `None` for a tool that isn't built in.
/// `remember` is handled by the caller, which owns the chat's memory.
pub fn run_builtin(name: &str, arguments: &Value, catalog: &[ToolSpec]) -> Option<String> {
    let text = |key: &str| arguments.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
    Some(match name {
        "find_tools" => find_tools(&text("query"), catalog),
        "calculator" => calculate(&text("expression")).unwrap_or_else(|error| format!("Error: {error}")),
        "get_time" => now_text(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::McpTool;

    fn server(permission: Permission, tools: &[(&str, &str, Option<Permission>)]) -> McpServer {
        McpServer {
            id: "files".into(),
            command: "x".into(),
            args: Vec::new(),
            enabled: true,
            permission,
            tools: tools
                .iter()
                .map(|(name, description, permission)| McpTool {
                    name: (*name).into(),
                    description: (*description).into(),
                    permission: *permission,
                    arguments: vec!["path".into()],
                })
                .collect(),
        }
    }

    #[test]
    fn only_find_tools_and_remember_are_offered() {
        let names: Vec<String> = offered_tools().iter().map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect();
        assert_eq!(names, ["find_tools", "remember"]);
        assert_eq!(offered_tools()[0]["type"], "function");
    }

    #[test]
    fn lines_match_the_training_format() {
        let tools = catalog(&[]);
        let calculator = tools.iter().find(|tool| tool.name == "calculator").unwrap();
        assert_eq!(tool_line(calculator), "- calculator(expression): Work out a sum, like 12*(3+4).");
        let long = ToolSpec { description: "word ".repeat(30), ..calculator.clone() };
        let line = tool_line(&long);
        assert!(line.ends_with("...") && line.len() <= "- calculator(expression): ".len() + MAX_DESCRIPTION);
    }

    #[test]
    fn search_finds_builtin_and_mcp_tools_but_never_denied_ones() {
        let servers = [server(Permission::Ask, &[("read_file", "Read a text file.", None), ("delete_file", "Delete a file.", Some(Permission::Deny))])];
        let tools = catalog(&servers);
        assert!(find_tools("maths", &tools).starts_with("- calculator("));
        let found = find_tools("time", &tools);
        assert!(found.starts_with("- get_time("), "{found}");
        assert_eq!(find_tools("read files", &tools), "- read_file(path): Read a text file.");
        assert!(!find_tools("delete file", &tools).contains("delete_file"));
        assert_eq!(find_tools("order pizza", &tools), "No matching tools.");
        let off = McpServer { enabled: false, ..server(Permission::Allow, &[("weather", "Weather now.", None)]) };
        assert!(catalog(&[off]).iter().all(|tool| tool.name != "weather"));
    }

    #[test]
    fn search_finds_the_sandbox_when_it_is_listed() {
        let mut tools = catalog(&[]);
        assert_eq!(find_tools("run python code", &tools), "No matching tools.");
        tools.push(crate::sandbox::spec(Permission::Ask));
        assert_eq!(find_tools("run python code", &tools), "- run_python(code): Run a short Python program and see what it prints.");
    }

    #[test]
    fn calculator_handles_order_brackets_and_errors() {
        assert_eq!(calculate("12*(3+4)").unwrap(), "84");
        assert_eq!(calculate("2 + 3 * 4").unwrap(), "14");
        assert_eq!(calculate("-5 + 1,000").unwrap(), "995");
        assert_eq!(calculate("7/2").unwrap(), "3.5");
        assert_eq!(calculate("10 % 4").unwrap(), "2");
        assert!(calculate("1/0").is_err());
        assert!(calculate("(1+2").is_err());
        assert!(calculate("rm -rf").is_err());
    }

    #[test]
    fn builtins_answer_and_notes_are_cleaned() {
        let tools = catalog(&[]);
        assert_eq!(run_builtin("calculator", &json!({"expression": "6*7"}), &tools).unwrap(), "42");
        assert!(run_builtin("get_time", &json!({}), &tools).unwrap().contains(','));
        assert!(run_builtin("read_file", &json!({}), &tools).is_none());
        assert_eq!(clean_note("  my  dog is Rex \n"), Some("my dog is Rex".into()));
        assert_eq!(clean_note("   "), None);
        assert_eq!(clean_note(&"x".repeat(500)).unwrap().chars().count(), MAX_NOTE_CHARS);
    }
}
