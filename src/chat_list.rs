//! Tools for the chat list: search, rename and save a chat as a file.
//!
//! All of this is plain text work on chats already saved on this PC. Nothing
//! leaves the computer.

use crate::chat::{ChatMessage, Conversation};

/// Longest name a chat may be given by hand.
pub const MAX_TITLE_CHARS: usize = 80;
/// How much text a search result shows around the match.
const SNIPPET_CHARS: usize = 70;

/// The search box's words, lower case. Empty when there is nothing to search for.
pub fn query_words(query: &str) -> Vec<String> {
    query.split_whitespace().map(str::to_lowercase).collect()
}

/// Everything in a chat that search looks at, lower case: its name, the
/// messages, the names of attached files and the chat's notes.
fn searchable(chat: &Conversation) -> String {
    let mut text = chat.title.to_lowercase();
    for message in &chat.messages {
        text.push('\n');
        text.push_str(&message.text.to_lowercase());
        for file in &message.attachments {
            text.push('\n');
            text.push_str(&file.name.to_lowercase());
        }
    }
    for note in &chat.memory {
        text.push('\n');
        text.push_str(&note.to_lowercase());
    }
    text
}

/// True when every word of the search is somewhere in the chat.
pub fn matches(chat: &Conversation, words: &[String]) -> bool {
    if words.is_empty() {
        return true;
    }
    let text = searchable(chat);
    words.iter().all(|word| text.contains(word.as_str()))
}

/// A short piece of the first message that holds a search word, so the list
/// can show why a chat matched. None when the name already shows it.
pub fn snippet(chat: &Conversation, words: &[String]) -> Option<String> {
    let title = chat.title.to_lowercase();
    if words.is_empty() || words.iter().all(|word| title.contains(word.as_str())) {
        return None;
    }
    for message in &chat.messages {
        let flat = message
            .text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let lower = flat.to_lowercase();
        // Lower-casing can change byte lengths, so work in characters.
        let Some(found) = words
            .iter()
            .filter_map(|word| lower.find(word.as_str()))
            .min()
        else {
            continue;
        };
        let at = lower[..found].chars().count();
        let chars: Vec<char> = flat.chars().collect();
        let start = at.saturating_sub(SNIPPET_CHARS / 3);
        let end = (start + SNIPPET_CHARS).min(chars.len());
        let mut piece: String = chars[start..end].iter().collect();
        if start > 0 {
            // Start on a whole word when there is a space before the match.
            if let Some(space) = piece
                .find(' ')
                .filter(|space| piece[..*space].chars().count() < at - start)
            {
                piece = piece[space + 1..].to_owned();
            }
        }
        piece = piece.trim().to_owned();
        if start > 0 {
            piece = format!("…{piece}");
        }
        if end < chars.len() {
            piece.push('…');
        }
        return Some(piece);
    }
    None
}

/// A name typed for a chat, tidied: one line, no extra spaces, not too long.
/// None when nothing is left, so the old name stays.
pub fn clean_title(text: &str) -> Option<String> {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let title: String = flat.chars().take(MAX_TITLE_CHARS).collect();
    let title = title.trim().to_owned();
    (!title.is_empty()).then_some(title)
}

/// The kinds of file a chat can be saved as.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FileKind {
    Markdown,
    Text,
}

impl FileKind {
    /// Picks the kind from the file name chosen in the save window.
    pub fn from_path(path: &std::path::Path) -> Self {
        match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("txt") => Self::Text,
            _ => Self::Markdown,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Text => "txt",
        }
    }
}

/// A file name made from the chat's name that Windows, macOS and Linux all accept.
pub fn file_name(title: &str, kind: FileKind) -> String {
    let mut name: String = title
        .chars()
        .map(|char| {
            if char.is_control() || "<>:\"/\\|?*".contains(char) {
                ' '
            } else {
                char
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    name = name
        .chars()
        .take(60)
        .collect::<String>()
        .trim_end_matches(['.', ' '])
        .trim()
        .to_owned();
    let reserved = [
        "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "lpt1", "lpt2", "lpt3",
    ];
    if name.is_empty() || reserved.contains(&name.to_ascii_lowercase().as_str()) {
        name = "Stratagem chat".to_owned();
    }
    format!("{name}.{}", kind.extension())
}

fn when(seconds: u64) -> String {
    chrono::DateTime::from_timestamp(seconds as i64, 0)
        .map(|time| {
            time.with_timezone(&chrono::Local)
                .format("%-d %b %Y, %H:%M")
                .to_string()
        })
        .unwrap_or_default()
}

/// Who wrote a message, as the saved file names them.
fn speaker(message: &ChatMessage) -> String {
    match message.role.as_str() {
        "user" => "You".to_owned(),
        "assistant" => "Stratagem".to_owned(),
        "tool" if !message.tool_name.is_empty() => format!("Tool result: {}", message.tool_name),
        "tool" => "Tool result".to_owned(),
        other => other.to_owned(),
    }
}

/// What a message adds besides its text: files, tools it asked for, errors.
fn extras(message: &ChatMessage) -> Vec<String> {
    let mut lines = Vec::new();
    if !message.attachments.is_empty() {
        let names: Vec<&str> = message
            .attachments
            .iter()
            .map(|file| file.name.as_str())
            .collect();
        lines.push(format!("Attached: {}", names.join(", ")));
    }
    for call in &message.tool_calls {
        let arguments = if call.arguments.is_null() {
            String::new()
        } else {
            format!(" {}", call.arguments)
        };
        lines.push(format!("Used tool: {}{arguments}", call.name));
    }
    if message.error {
        lines.push("(This was an error message, not an answer.)".to_owned());
    }
    lines
}

/// The whole chat as a file: Markdown keeps headings and code blocks,
/// Text is plain for any editor.
pub fn export(chat: &Conversation, kind: FileKind) -> String {
    let mut out = String::new();
    let started = when(chat.created);
    match kind {
        FileKind::Markdown => {
            out.push_str(&format!("# {}\n\n", chat.title));
            if !started.is_empty() {
                out.push_str(&format!(
                    "_Saved from Stratagem. Chat started {started}._\n"
                ));
            }
        }
        FileKind::Text => {
            out.push_str(&format!(
                "{}\n{}\n",
                chat.title,
                "=".repeat(chat.title.chars().count().clamp(3, 80))
            ));
            if !started.is_empty() {
                out.push_str(&format!("Saved from Stratagem. Chat started {started}.\n"));
            }
        }
    }
    for message in &chat.messages {
        let text = message.text.trim();
        let extras = extras(message);
        if text.is_empty() && extras.is_empty() {
            continue;
        }
        let who = speaker(message);
        match kind {
            FileKind::Markdown => {
                out.push_str(&format!("\n## {who}\n\n"));
                if !text.is_empty() {
                    if message.role == "tool" {
                        out.push_str(&format!("```\n{text}\n```\n"));
                    } else {
                        out.push_str(text);
                        out.push('\n');
                    }
                }
                for line in extras {
                    out.push_str(&format!("\n_{line}_\n"));
                }
            }
            FileKind::Text => {
                out.push_str(&format!("\n{who}:\n"));
                if !text.is_empty() {
                    out.push_str(text);
                    out.push('\n');
                }
                for line in extras {
                    out.push_str(&format!("[{line}]\n"));
                }
            }
        }
    }
    if !chat.memory.is_empty() {
        match kind {
            FileKind::Markdown => out.push_str("\n## Notes for this chat\n\n"),
            FileKind::Text => out.push_str("\nNotes for this chat:\n"),
        }
        for note in &chat.memory {
            out.push_str(&format!("- {note}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Attachment, ToolCall};
    use serde_json::json;

    fn sample() -> Conversation {
        let mut chat = Conversation::new();
        chat.title = "Make a part spin".to_owned();
        let call = ToolCall {
            id: "call_1".into(),
            name: "calculator".into(),
            arguments: json!({"expression": "360/4"}),
        };
        let mut asked = ChatMessage::assistant("Let me work out the angle.");
        asked.tool_calls.push(call.clone());
        chat.messages = vec![
            ChatMessage::user(
                "How do I rotate a Part in Luau?",
                vec![Attachment::from_bytes("notes.txt", b"spin it").unwrap()],
            ),
            asked,
            ChatMessage::tool_result(&call, "90"),
            ChatMessage::assistant(
                "Use **CFrame.Angles**:\n```lua\npart.CFrame *= CFrame.Angles(0, math.rad(90), 0)\n```",
            ),
        ];
        chat.memory.push("Script likes short answers".to_owned());
        chat
    }

    #[test]
    fn search_needs_every_word_anywhere_in_the_chat() {
        let chat = sample();
        assert!(matches(&chat, &query_words("")));
        assert!(
            matches(&chat, &query_words("SPIN")),
            "the name counts, any case"
        );
        assert!(
            matches(&chat, &query_words("cframe luau")),
            "words can be in different messages"
        );
        assert!(
            matches(&chat, &query_words("notes.txt")),
            "attached file names count"
        );
        assert!(
            matches(&chat, &query_words("short answers")),
            "the chat's notes count"
        );
        assert!(!matches(&chat, &query_words("cframe python")));
    }

    #[test]
    fn snippet_shows_where_a_message_matched() {
        let chat = sample();
        assert_eq!(
            snippet(&chat, &query_words("spin")),
            None,
            "the name already shows it"
        );
        assert_eq!(snippet(&chat, &[]), None);
        let piece = snippet(&chat, &query_words("angles")).unwrap();
        assert!(piece.to_lowercase().contains("angles"), "{piece}");
        assert!(piece.chars().count() <= SNIPPET_CHARS + 2);
        let mut long = Conversation::new();
        long.messages.push(ChatMessage::assistant(format!(
            "{} the Ünïcode needle here {}",
            "word ".repeat(40),
            "tail ".repeat(40)
        )));
        let piece = snippet(&long, &query_words("needle")).unwrap();
        assert!(
            piece.starts_with('…') && piece.ends_with('…') && piece.contains("needle"),
            "{piece}"
        );
    }

    #[test]
    fn typed_names_are_tidied() {
        assert_eq!(
            clean_title("  My   build\nplan "),
            Some("My build plan".to_owned())
        );
        assert_eq!(clean_title("   \n "), None);
        assert_eq!(
            clean_title(&"x".repeat(200)).unwrap().chars().count(),
            MAX_TITLE_CHARS
        );
    }

    #[test]
    fn file_names_are_safe_everywhere() {
        assert_eq!(
            file_name("Make a part spin", FileKind::Markdown),
            "Make a part spin.md"
        );
        assert_eq!(
            file_name("What is 2/3? <test>: \"x\"", FileKind::Text),
            "What is 2 3 test x.txt"
        );
        assert_eq!(
            file_name("ends with dots...", FileKind::Markdown),
            "ends with dots.md"
        );
        assert_eq!(file_name("CON", FileKind::Text), "Stratagem chat.txt");
        assert_eq!(file_name("???", FileKind::Markdown), "Stratagem chat.md");
        assert!(
            file_name(&"long ".repeat(40), FileKind::Markdown)
                .chars()
                .count()
                <= 63
        );
        assert_eq!(
            FileKind::from_path(std::path::Path::new("chat.TXT")),
            FileKind::Text
        );
        assert_eq!(
            FileKind::from_path(std::path::Path::new("chat.md")),
            FileKind::Markdown
        );
        assert_eq!(
            FileKind::from_path(std::path::Path::new("chat")),
            FileKind::Markdown
        );
    }

    #[test]
    fn markdown_file_keeps_the_whole_chat() {
        let file = export(&sample(), FileKind::Markdown);
        assert!(file.starts_with("# Make a part spin\n"), "{file}");
        assert!(
            file.contains("\n## You\n\nHow do I rotate a Part in Luau?\n"),
            "{file}"
        );
        assert!(file.contains("_Attached: notes.txt_"), "{file}");
        assert!(
            file.contains("_Used tool: calculator {\"expression\":\"360/4\"}_"),
            "{file}"
        );
        assert!(
            file.contains("## Tool result: calculator\n\n```\n90\n```"),
            "{file}"
        );
        assert!(
            file.contains("```lua\npart.CFrame *= CFrame.Angles(0, math.rad(90), 0)\n```"),
            "{file}"
        );
        assert!(
            file.contains("## Notes for this chat\n\n- Script likes short answers\n"),
            "{file}"
        );
        assert!(!file.contains("c3BpbiBpdA"), "attached file data stays out");
    }

    #[test]
    fn text_file_is_plain() {
        let mut chat = sample();
        let mut failed = ChatMessage::assistant("Model offline");
        failed.error = true;
        chat.messages.push(failed);
        let file = export(&chat, FileKind::Text);
        assert!(
            file.starts_with("Make a part spin\n================\n"),
            "{file}"
        );
        assert!(
            file.contains("\nYou:\nHow do I rotate a Part in Luau?\n[Attached: notes.txt]\n"),
            "{file}"
        );
        assert!(
            file.contains(
                "\nStratagem:\nModel offline\n[(This was an error message, not an answer.)]\n"
            ),
            "{file}"
        );
        assert!(!file.contains("## "), "{file}");
    }
}
