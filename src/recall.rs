//! `search_memory`: Stratagem looks back at old chats and the files attached
//! to them.
//!
//! Everything stays on this PC. The saved chats are split into short
//! passages and scored with BM25, a plain word-matching formula, so no other
//! AI model (and no embedding service) is involved. The model gets back the
//! best few passages, each with the chat it came from and when.

use crate::chat::{Attachment, Conversation};
use std::collections::HashMap;

pub const TOOL_NAME: &str = "search_memory";
/// Passages the model gets back, and how long each may be.
const RESULTS: usize = 3;
const SNIPPET_CHARS: usize = 220;
/// Passages are cut at about this many characters.
const PASSAGE_CHARS: usize = 600;
/// Text files bigger than this are only searched in their first part.
const MAX_FILE_CHARS: usize = 200_000;

/// The tool as `find_tools` lists it.
pub fn spec() -> crate::tools::ToolSpec {
    crate::tools::ToolSpec {
        name: TOOL_NAME.to_owned(),
        description: "Search old chats and their files for something said before.".to_owned(),
        arguments: vec!["query".to_owned()],
        source: crate::tools::Source::Builtin,
        keywords: "memory remember recall earlier before previous past history chat chats file files look back".to_owned(),
        permission: crate::mcp::Permission::Allow,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Passage {
    pub chat: String,
    pub when: u64,
    /// "you", "Stratagem" or "file notes.txt".
    pub from: String,
    pub text: String,
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|char: char| !char.is_alphanumeric())
        .filter(|word| word.chars().count() > 1)
        .map(|word| word.strip_suffix('s').filter(|stem| stem.chars().count() > 2).unwrap_or(word).to_owned())
        .collect()
}

/// Splits text at blank lines, then at sentence ends, into passages of about `PASSAGE_CHARS`.
fn split(text: &str) -> Vec<String> {
    let mut passages = Vec::new();
    let mut current = String::new();
    for paragraph in text.split("\n\n").map(str::trim).filter(|paragraph| !paragraph.is_empty()) {
        if !current.is_empty() && current.chars().count() + 1 + paragraph.chars().count() > PASSAGE_CHARS {
            passages.push(std::mem::take(&mut current));
        }
        if paragraph.chars().count() <= PASSAGE_CHARS {
            if !current.is_empty() {
                current.push('\n');
            }
            current.push_str(paragraph);
            continue;
        }
        // A long paragraph: cut it into pieces at spaces.
        let mut piece = String::new();
        for word in paragraph.split_whitespace() {
            if !piece.is_empty() && piece.chars().count() + 1 + word.chars().count() > PASSAGE_CHARS {
                passages.push(std::mem::take(&mut piece));
            }
            if !piece.is_empty() {
                piece.push(' ');
            }
            piece.push_str(word);
        }
        if !piece.is_empty() {
            passages.push(piece);
        }
    }
    if !current.is_empty() {
        passages.push(current);
    }
    passages
}

/// The text of an attached file, when it is text (pictures and PDFs are left out).
fn file_text(file: &Attachment) -> Option<String> {
    if file.is_image || file.mime == "application/pdf" {
        return None;
    }
    let bytes = crate::chat::base64_decode(&file.data)?;
    let text = String::from_utf8(bytes).ok()?;
    let text: String = text.chars().take(MAX_FILE_CHARS).collect();
    let printable = text.chars().filter(|char| !char.is_control() || char.is_whitespace()).count();
    (printable * 10 >= text.chars().count() * 9).then_some(text)
}

/// Every passage Stratagem may look back at: the other chats, and the part
/// of this chat that auto compact has already cut from what it sees.
pub fn passages(chats: &[Conversation], current: Option<&str>, current_hidden_before: usize) -> Vec<Passage> {
    let mut found = Vec::new();
    for chat in chats {
        let limit = if Some(chat.id.as_str()) == current { current_hidden_before } else { chat.messages.len() };
        for message in chat.messages.iter().take(limit) {
            if message.error || !matches!(message.role.as_str(), "user" | "assistant") {
                continue;
            }
            let from = if message.role == "user" { "you" } else { "Stratagem" };
            for text in split(&message.text) {
                found.push(Passage { chat: chat.title.clone(), when: chat.updated, from: from.to_owned(), text });
            }
            for file in &message.attachments {
                if let Some(content) = file_text(file) {
                    for text in split(&content) {
                        found.push(Passage { chat: chat.title.clone(), when: chat.updated, from: format!("file {}", file.name), text });
                    }
                }
            }
        }
    }
    found
}

/// The best passages for a query, best first, scored with BM25.
pub fn search<'a>(query: &str, passages: &'a [Passage], limit: usize) -> Vec<&'a Passage> {
    let wanted: Vec<String> = {
        let mut seen = Vec::new();
        for word in words(query) {
            if !seen.contains(&word) {
                seen.push(word);
            }
        }
        seen
    };
    if wanted.is_empty() || passages.is_empty() {
        return Vec::new();
    }
    let docs: Vec<Vec<String>> = passages.iter().map(|passage| words(&passage.text)).collect();
    let average = docs.iter().map(Vec::len).sum::<usize>() as f64 / docs.len() as f64;
    let mut containing: HashMap<&str, usize> = HashMap::new();
    for word in &wanted {
        containing.insert(word, docs.iter().filter(|doc| doc.contains(word)).count());
    }
    let total = docs.len() as f64;
    let (k1, b) = (1.2, 0.75);
    let mut scored: Vec<(f64, usize)> = docs
        .iter()
        .enumerate()
        .map(|(index, doc)| {
            let length = doc.len() as f64;
            let score: f64 = wanted
                .iter()
                .map(|word| {
                    let frequency = doc.iter().filter(|have| *have == word).count() as f64;
                    if frequency == 0.0 {
                        return 0.0;
                    }
                    let with = containing[word.as_str()] as f64;
                    let idf = ((total - with + 0.5) / (with + 0.5) + 1.0).ln();
                    idf * frequency * (k1 + 1.0) / (frequency + k1 * (1.0 - b + b * length / average.max(1.0)))
                })
                .sum();
            (score, index)
        })
        .filter(|(score, _)| *score > 0.0)
        .collect();
    // Best score first; on a tie, the newer chat.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(passages[b.1].when.cmp(&passages[a.1].when)));
    scored.into_iter().take(limit).map(|(_, index)| &passages[index]).collect()
}

fn snippet(text: &str, query: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= SNIPPET_CHARS {
        return flat;
    }
    // Start a little before the first word of the query that appears.
    let lower = flat.to_lowercase();
    let start = words(query)
        .iter()
        .filter_map(|word| lower.find(word.as_str()))
        .min()
        .map(|byte| lower[..byte].chars().count().saturating_sub(40))
        .unwrap_or(0);
    let piece: String = flat.chars().skip(start).take(SNIPPET_CHARS).collect();
    format!("{}{}...", if start > 0 { "..." } else { "" }, piece.trim())
}

fn date(seconds: u64) -> String {
    chrono::DateTime::from_timestamp(seconds as i64, 0)
        .map(|when| when.with_timezone(&chrono::Local).format("%b %-d").to_string())
        .unwrap_or_else(|| "-".to_owned())
}

/// What the model reads back: a line per passage found.
pub fn answer(query: &str, passages: &[Passage]) -> String {
    if words(query).is_empty() {
        return "Error: say what to look for.".to_owned();
    }
    let found = search(query, passages, RESULTS);
    if found.is_empty() {
        return "Nothing about that in old chats.".to_owned();
    }
    found
        .iter()
        .map(|passage| format!("- {} in \"{}\" ({}): {}", passage.from, passage.chat, date(passage.when), snippet(&passage.text, query)))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatMessage;

    fn chat(id: &str, title: &str, updated: u64, messages: Vec<ChatMessage>) -> Conversation {
        Conversation { id: id.into(), title: title.into(), created: updated, updated, messages, memory: Vec::new() }
    }

    fn chats() -> Vec<Conversation> {
        let notes = Attachment::from_bytes("plan.txt", "Level 3 needs a lava floor and two checkpoints.".as_bytes()).unwrap();
        let picture = Attachment::from_bytes("cat.png", &[137, 80, 78, 71, 0, 0]).unwrap();
        vec![
            chat("a", "Game ideas", 100, vec![
                ChatMessage::user("My game is called Ball Bearing Bash.", vec![notes, picture]),
                ChatMessage::assistant("Ball Bearing Bash is a great name for a marble racing game."),
            ]),
            chat("b", "Dinner", 200, vec![
                ChatMessage::user("What goes well with salmon?", vec![]),
                ChatMessage::assistant("Lemon, dill and new potatoes go well with salmon."),
            ]),
            chat("c", "Now", 300, vec![
                ChatMessage::user("The secret word is pineapple.", vec![]),
                ChatMessage::assistant("Got it."),
                ChatMessage::user("What did I call my game?", vec![]),
            ]),
        ]
    }

    #[test]
    fn finds_old_chats_and_text_files_but_not_pictures() {
        let chats = chats();
        let all = passages(&chats, Some("c"), 0);
        assert!(all.iter().all(|passage| passage.chat != "Now"), "what this chat still sees isn't searched");
        assert!(all.iter().any(|passage| passage.from == "file plan.txt"));
        assert!(all.iter().all(|passage| !passage.from.contains("cat.png")));
        let found = search("what is my game called", &all, 3);
        assert_eq!(found[0].text, "My game is called Ball Bearing Bash.");
        assert_eq!(search("lava checkpoints", &all, 3)[0].from, "file plan.txt");
        assert!(search("spaceship", &all, 3).is_empty());
    }

    #[test]
    fn messages_auto_compact_cut_from_this_chat_are_searched() {
        let chats = chats();
        let hidden = passages(&chats, Some("c"), 2);
        assert_eq!(search("secret word", &hidden, 1)[0].text, "The secret word is pineapple.");
    }

    #[test]
    fn answer_is_short_and_says_where_it_came_from() {
        let chats = chats();
        let all = passages(&chats, Some("c"), 0);
        let text = answer("salmon", &all);
        assert!(text.starts_with("- Stratagem in \"Dinner\" (") || text.starts_with("- you in \"Dinner\" ("), "{text}");
        assert_eq!(text.lines().count(), 2);
        assert_eq!(answer("zebra", &all), "Nothing about that in old chats.");
        assert_eq!(answer("  ", &all), "Error: say what to look for.");
    }

    #[test]
    fn long_text_is_split_and_snippets_show_the_match() {
        let long = format!("{} The password hint is orange. {}", "filler words here. ".repeat(60), "more filler. ".repeat(60));
        let pieces = split(&long);
        assert!(pieces.len() > 1 && pieces.iter().all(|piece| piece.chars().count() <= PASSAGE_CHARS));
        let shown = snippet(&long, "orange hint");
        assert!(shown.starts_with("...") && shown.contains("hint is orange") && shown.chars().count() <= SNIPPET_CHARS + 6);
    }
}
