//! `search_memory`: Stratagem looks back at old chats and the files attached
//! to them.
//!
//! Everything stays on this PC. The saved chats are split into short
//! passages and scored with BM25, a plain word-matching formula, so no other
//! AI model (and no embedding service) is involved. The model gets back the
//! best few passages, each with the chat it came from and when.

use crate::chat::{Attachment, Conversation};
use std::{collections::HashMap, fs, path::Path};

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

pub(crate) fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|char: char| !char.is_alphanumeric())
        .filter(|word| word.chars().count() > 1)
        .map(|word| word.strip_suffix('s').filter(|stem| stem.chars().count() > 2).unwrap_or(word).to_owned())
        .collect()
}

/// Splits text at blank lines, then at sentence ends, into passages of about `PASSAGE_CHARS`.
pub(crate) fn split(text: &str) -> Vec<String> {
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

fn is_pdf(file: &Attachment) -> bool {
    file.mime == "application/pdf" || file.name.to_lowercase().ends_with(".pdf")
}

/// A name for a file's saved text: from its contents, so the same PDF in two
/// chats is read once.
pub fn cache_key(file: &Attachment) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    file.data.hash(&mut hasher);
    format!("{:016x}-{}", hasher.finish(), file.data.len())
}

/// The text read from a PDF earlier, if there is one.
fn cached_text(file: &Attachment, cache: Option<&Path>) -> Option<String> {
    let text = fs::read_to_string(cache?.join(format!("{}.txt", cache_key(file)))).ok()?;
    (!text.trim().is_empty()).then_some(text)
}

/// PDFs in the chats whose text hasn't been read yet (each one once).
pub fn unread_pdfs(chats: &[Conversation], cache: &Path) -> Vec<Attachment> {
    let mut found: Vec<Attachment> = Vec::new();
    for file in chats.iter().flat_map(|chat| chat.messages.iter()).flat_map(|message| message.attachments.iter()) {
        let key = cache_key(file);
        if is_pdf(file) && !cache.join(format!("{key}.txt")).exists() && !found.iter().any(|seen| cache_key(seen) == key) {
            found.push(file.clone());
        }
    }
    found
}

/// The text inside `stratagem-read-file`'s `<file ...>` wrapper.
fn unwrap_file_text(output: &str) -> String {
    let lines: Vec<&str> = output.lines().collect();
    let start = usize::from(lines.first().is_some_and(|line| line.trim_start().starts_with("<file")));
    let end = if lines.last().is_some_and(|line| line.trim() == "</file>") { lines.len() - 1 } else { lines.len() };
    lines.get(start..end.max(start)).unwrap_or(&[]).join("\n").trim().to_owned()
}

/// Reads a PDF's text with Stratagem's own PDF reader (`stratagem_model.file_input`,
/// the one the chat server uses) and saves it. A PDF it can't read is saved
/// empty, so it isn't tried again.
pub fn read_pdf(python: &str, model_dir: &Path, file: &Attachment, cache: &Path) -> Result<(), String> {
    let bytes = crate::chat::base64_decode(&file.data).ok_or("the file couldn't be decoded")?;
    let work = cache.join(".reading");
    fs::create_dir_all(&work).map_err(|error| error.to_string())?;
    let key = cache_key(file);
    let temporary = work.join(format!("{key}.pdf"));
    fs::write(&temporary, bytes).map_err(|error| error.to_string())?;
    let mut command = std::process::Command::new(python);
    command
        // The reader uses only Python's standard library, so it runs as a plain
        // script: no PyTorch to load, and nothing else of the user's on the path.
        .arg("-I")
        .arg(model_dir.join("stratagem_model").join("file_input.py"))
        .args(["--max-chars", &MAX_FILE_CHARS.to_string()])
        .arg(&temporary)
        .current_dir(model_dir)
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command.output();
    let _ = fs::remove_file(&temporary);
    let output = output.map_err(|error| format!("couldn't start Python: {error}"))?;
    let text = if output.status.success() { unwrap_file_text(&String::from_utf8_lossy(&output.stdout)) } else { String::new() };
    let text = if text.starts_with(&temporary.to_string_lossy().to_string()) { String::new() } else { text };
    fs::write(cache.join(format!("{key}.txt")), text).map_err(|error| error.to_string())
}

/// The text of an attached file, when it is text, or a PDF already read (pictures are left out).
fn file_text(file: &Attachment, cache: Option<&Path>) -> Option<String> {
    if file.is_image {
        return None;
    }
    if is_pdf(file) {
        return cached_text(file, cache);
    }
    let bytes = crate::chat::base64_decode(&file.data)?;
    let text = String::from_utf8(bytes).ok()?;
    let text: String = text.chars().take(MAX_FILE_CHARS).collect();
    let printable = text.chars().filter(|char| !char.is_control() || char.is_whitespace()).count();
    (printable * 10 >= text.chars().count() * 9).then_some(text)
}

/// Every passage Stratagem may look back at: the other chats, and the part
/// of this chat that auto compact has already cut from what it sees.
pub fn passages(chats: &[Conversation], current: Option<&str>, current_hidden_before: usize, pdf_text: Option<&Path>) -> Vec<Passage> {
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
                if let Some(content) = file_text(file, pdf_text) {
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

pub(crate) fn snippet(text: &str, query: &str) -> String {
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

pub(crate) fn date(seconds: u64) -> String {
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
        let all = passages(&chats, Some("c"), 0, None);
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
        let hidden = passages(&chats, Some("c"), 2, None);
        assert_eq!(search("secret word", &hidden, 1)[0].text, "The secret word is pineapple.");
    }

    #[test]
    fn answer_is_short_and_says_where_it_came_from() {
        let chats = chats();
        let all = passages(&chats, Some("c"), 0, None);
        let text = answer("salmon", &all);
        assert!(text.starts_with("- Stratagem in \"Dinner\" (") || text.starts_with("- you in \"Dinner\" ("), "{text}");
        assert_eq!(text.lines().count(), 2);
        assert_eq!(answer("zebra", &all), "Nothing about that in old chats.");
        assert_eq!(answer("  ", &all), "Error: say what to look for.");
    }

    #[test]
    fn pdfs_are_searched_once_their_text_is_read() {
        let pdf = Attachment::from_bytes("report.pdf", b"%PDF-1.4 fake").unwrap();
        let chats = vec![chat("p", "Reports", 50, vec![ChatMessage::user("Here's the report.", vec![pdf.clone(), pdf.clone()])])];
        let cache = std::env::temp_dir().join(format!("stratagem-pdf-text-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&cache).unwrap();
        assert_eq!(unread_pdfs(&chats, &cache).len(), 1, "the same PDF twice is read once");
        assert!(search("quarterly budget", &passages(&chats, None, 0, Some(&cache)), 3).is_empty());
        fs::write(cache.join(format!("{}.txt", cache_key(&pdf))), "The quarterly budget is 400 coins.").unwrap();
        assert!(unread_pdfs(&chats, &cache).is_empty());
        let all = passages(&chats, None, 0, Some(&cache));
        let found = search("quarterly budget", &all, 3);
        assert_eq!((found[0].from.as_str(), found[0].text.as_str()), ("file report.pdf", "The quarterly budget is 400 coins."));
        fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn read_file_output_is_unwrapped() {
        assert_eq!(unwrap_file_text("<file name=\"a.pdf\" type=\"pdf\">\nHello\nthere\n</file>\n"), "Hello\nthere");
        assert_eq!(unwrap_file_text("plain"), "plain");
        assert_eq!(unwrap_file_text(""), "");
    }

    /// Reads a real PDF with the repository's own reader, where Python can run it.
    #[test]
    fn real_pdf_is_read_with_stratagems_reader() {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("model");
        let python = ["python3", "python"].into_iter().find(|name| {
            std::process::Command::new(name).arg("--version").output().is_ok_and(|output| output.status.success())
        });
        let Some(python) = python else { return };
        let stream = "BT /F1 12 Tf 72 712 Td (Stratagem keeps a lighthouse in level four) Tj ET";
        let mut body = String::from("%PDF-1.4\n");
        let mut offsets = Vec::new();
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_owned(),
            format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
        ];
        for (index, object) in objects.iter().enumerate() {
            offsets.push(body.len());
            body.push_str(&format!("{} 0 obj\n{object}\nendobj\n", index + 1));
        }
        let xref = body.len();
        body.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
        for offset in &offsets {
            body.push_str(&format!("{offset:010} 00000 n \n"));
        }
        body.push_str(&format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objects.len() + 1));
        let pdf = Attachment::from_bytes("level.pdf", body.as_bytes()).unwrap();
        let cache = std::env::temp_dir().join(format!("stratagem-pdf-real-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&cache).unwrap();
        read_pdf(python, &model_dir, &pdf, &cache).unwrap();
        let text = fs::read_to_string(cache.join(format!("{}.txt", cache_key(&pdf)))).unwrap();
        assert!(text.contains("lighthouse in level four"), "{text:?}");
        fs::remove_dir_all(&cache).unwrap();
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
