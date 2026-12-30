//! Look things up before answering.
//!
//! Before each answer the app searches what the user allowed: the folders
//! they picked in Settings, their saved chats (when "Let Stratagem search old
//! chats" is on) and the notes in their other chats. The best few pieces go at
//! the end of the system message under `HEADER`, each with where it came
//! from, so a small model can answer from the user's own things instead of
//! guessing. Stratagem was trained on chats in this shape
//! (`model/stratagem_model/lookup_practice.py`).
//!
//! It's the same plain word search as `search_memory` (BM25 in `recall.rs`):
//! all on this PC, no other AI model and nothing sent anywhere. A folder that
//! isn't in the list is never read.

use crate::chat::Conversation;
use crate::recall::{self, Passage};
use std::{
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

/// Matches chat_format.LOOKUP_HEADER.
pub const HEADER: &str = "Found in your files and chats:";
/// Most files read from the chosen folders, and the biggest file read.
const MAX_FILES: usize = 3000;
const MAX_FILE_BYTES: u64 = 1_000_000;
const MAX_DEPTH: usize = 8;
const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "markdown", "rs", "py", "lua", "luau", "js", "ts", "json", "csv", "toml", "yaml",
    "yml", "html", "css", "ps1", "ini", "cfg", "log", "xml", "c", "cpp", "h", "hpp", "cs", "java",
    "go", "sh", "bat", "sql",
];
/// Folders that hold build output or downloads rather than the user's own writing.
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    "target",
    "__pycache__",
    "venv",
    "dist",
    "build",
    "bin",
    "obj",
];
/// Common words that say nothing about what to look for.
const STOP_WORDS: &[&str] = &[
    "what", "which", "who", "whom", "where", "when", "why", "how", "is", "are", "was", "were",
    "the", "an", "my", "me", "you", "your", "do", "does", "did", "it", "its", "of", "to", "in",
    "on", "for", "and", "or", "can", "could", "would", "should", "will", "tell", "remind",
    "please", "about", "that", "this", "with", "be", "have", "has", "had", "again", "know", "need",
    "want", "there", "from", "at", "by", "so", "if", "we", "our", "us", "am", "any", "some", "get",
    "give", "say", "said", "called", "name", "named",
];

/// What was read from the chosen folders.
#[derive(Clone, Debug, Default)]
pub struct FolderIndex {
    pub folders: Vec<String>,
    pub passages: Vec<Passage>,
    pub files: usize,
    /// Files left out: too big, not text, or past the file limit.
    pub skipped: usize,
}

fn modified(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|time| time.as_secs())
        .unwrap_or(0)
}

fn is_text_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| TEXT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// Reads the text files in the chosen folders (and their subfolders) and
/// splits them into passages. Hidden folders and build folders are skipped.
pub fn index_folders(folders: &[String]) -> FolderIndex {
    let mut index = FolderIndex {
        folders: folders.to_vec(),
        ..FolderIndex::default()
    };
    for folder in folders {
        let root = PathBuf::from(folder);
        let name = root
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| folder.clone());
        let mut stack = vec![(root.clone(), 0usize)];
        while let Some((dir, depth)) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            let mut entries: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
            entries.sort();
            for path in entries {
                let file_name = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if file_name.starts_with('.') {
                    continue;
                }
                // Don't follow links out of the chosen folder.
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.is_dir() {
                    if depth < MAX_DEPTH
                        && !SKIP_DIRS.contains(&file_name.to_ascii_lowercase().as_str())
                    {
                        stack.push((path, depth + 1));
                    }
                    continue;
                }
                if !meta.is_file() || !is_text_file(&path) {
                    continue;
                }
                if index.files >= MAX_FILES || meta.len() > MAX_FILE_BYTES {
                    index.skipped += 1;
                    continue;
                }
                let Ok(text) = fs::read_to_string(&path) else {
                    index.skipped += 1;
                    continue;
                };
                index.files += 1;
                let relative = path.strip_prefix(&root).unwrap_or(&path);
                let shown = relative
                    .components()
                    .map(|part| part.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                let from = format!("your file {name}/{shown}");
                let when = modified(&path);
                for piece in recall::split(&text) {
                    index.passages.push(Passage {
                        chat: String::new(),
                        when,
                        from: from.clone(),
                        text: piece,
                    });
                }
            }
        }
    }
    index
}

/// Where a passage came from, as the model reads it.
fn label(passage: &Passage) -> String {
    if passage.chat.is_empty() {
        return passage.from.clone();
    }
    match passage.from.as_str() {
        "you" => format!("you in \"{}\"", passage.chat),
        "Stratagem" => format!("Stratagem in \"{}\"", passage.chat),
        "note" => format!("your note in \"{}\"", passage.chat),
        file => format!("your {file} in \"{}\"", passage.chat),
    }
}

/// The notes saved in the other chats.
pub fn note_passages(chats: &[Conversation], current: Option<&str>) -> Vec<Passage> {
    chats
        .iter()
        .filter(|chat| Some(chat.id.as_str()) != current)
        .flat_map(|chat| {
            chat.memory.iter().map(|note| Passage {
                chat: chat.title.clone(),
                when: chat.updated,
                from: "note".to_owned(),
                text: note.clone(),
            })
        })
        .collect()
}

/// The words of the question that say what to look for.
fn wanted_words(query: &str) -> Vec<String> {
    let stop: Vec<String> = STOP_WORDS
        .iter()
        .flat_map(|word| recall::words(word))
        .collect();
    let mut wanted = Vec::new();
    for word in recall::words(query) {
        if !stop.contains(&word) && !wanted.contains(&word) {
            wanted.push(word);
        }
    }
    wanted
}

/// One piece as the model reads it (matches lookup_practice.found_line,
/// without the "- " that `chat::system_text` adds).
pub fn found_line(label: &str, date: &str, text: &str) -> String {
    format!("{label} ({date}): {text}")
}

/// The best pieces for the question: the lines for the system message, and
/// where each came from (for "Looked in" under the answer). A piece must
/// share at least two of the question's words (or its only one), so a
/// question about something else finds nothing.
pub fn find(
    query: &str,
    passages: &[Passage],
    limit: usize,
    snippet_chars: usize,
) -> (Vec<String>, Vec<String>) {
    let wanted = wanted_words(query);
    if wanted.is_empty() || limit == 0 {
        return (Vec::new(), Vec::new());
    }
    let needed = wanted.len().min(2);
    let search = wanted.join(" ");
    let mut lines = Vec::new();
    let mut labels = Vec::new();
    for passage in recall::search(&search, passages, limit * 8) {
        let have = recall::words(&passage.text);
        if wanted.iter().filter(|word| have.contains(word)).count() < needed {
            continue;
        }
        let snippet = recall::snippet(&passage.text, &search);
        let snippet: String = if snippet.chars().count() > snippet_chars {
            format!(
                "{}...",
                snippet
                    .chars()
                    .take(snippet_chars)
                    .collect::<String>()
                    .trim_end()
            )
        } else {
            snippet
        };
        let line = found_line(&label(passage), &recall::date(passage.when), &snippet);
        if lines.contains(&line) {
            continue;
        }
        lines.push(line);
        let where_from = label(passage);
        if !labels.contains(&where_from) {
            labels.push(where_from);
        }
        if lines.len() >= limit {
            break;
        }
    }
    (lines, labels)
}

/// How many pieces fit: a small context gets one short piece, a bigger one three.
pub fn budget(context: usize) -> (usize, usize) {
    if context >= 1500 {
        (3, 220)
    } else if context >= 900 {
        (2, 180)
    } else {
        (1, 140)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatMessage;

    fn folder() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "stratagem-lookup-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(dir.join("Game/levels")).unwrap();
        fs::create_dir_all(dir.join("Game/.git")).unwrap();
        fs::create_dir_all(dir.join("Game/node_modules")).unwrap();
        fs::write(
            dir.join("Game/plan.txt"),
            "Level 3 needs a lava floor and two checkpoints.",
        )
        .unwrap();
        fs::write(
            dir.join("Game/levels/boss.md"),
            "The boss fight happens on a frozen lake.",
        )
        .unwrap();
        fs::write(dir.join("Game/.git/config"), "lava lava lava").unwrap();
        fs::write(
            dir.join("Game/node_modules/lava.js"),
            "lava floor checkpoints",
        )
        .unwrap();
        fs::write(dir.join("Game/picture.png"), [137u8, 80, 78, 71]).unwrap();
        dir
    }

    #[test]
    fn found_line_matches_training() {
        // The same line model/tests/test_lookup_practice.py expects (with the "- " system_text adds).
        let line = found_line(
            "your file Game/plan.txt",
            "Dec 28",
            "Level 3 needs a lava floor and two checkpoints.",
        );
        assert_eq!(
            format!("- {line}"),
            "- your file Game/plan.txt (Dec 28): Level 3 needs a lava floor and two checkpoints."
        );
    }

    #[test]
    fn only_text_files_in_chosen_folders_are_read() {
        let dir = folder();
        let index = index_folders(&[dir.join("Game").to_string_lossy().into_owned()]);
        assert_eq!(index.files, 2);
        let sources: Vec<&str> = index
            .passages
            .iter()
            .map(|passage| passage.from.as_str())
            .collect();
        assert!(sources.contains(&"your file Game/plan.txt"));
        assert!(sources.contains(&"your file Game/levels/boss.md"));
        assert!(!sources.iter().any(|from| from.contains(".git")
            || from.contains("node_modules")
            || from.contains(".png")));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn finds_the_answer_and_says_where_it_came_from() {
        let dir = folder();
        let index = index_folders(&[dir.join("Game").to_string_lossy().into_owned()]);
        let (lines, labels) = find("What does level 3 need?", &index.passages, 3, 220);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with("your file Game/plan.txt ("));
        assert!(lines[0].ends_with("Level 3 needs a lava floor and two checkpoints."));
        assert_eq!(labels, ["your file Game/plan.txt"]);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn questions_about_other_things_find_nothing() {
        let dir = folder();
        let index = index_folders(&[dir.join("Game").to_string_lossy().into_owned()]);
        assert!(
            find("What is the capital of France?", &index.passages, 3, 220)
                .0
                .is_empty()
        );
        assert!(find("What is it?", &index.passages, 3, 220).0.is_empty());
        // Sharing one word with a long question isn't enough.
        assert!(
            find(
                "Which level has the best music and sound effects?",
                &index.passages,
                3,
                220
            )
            .0
            .is_empty()
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn notes_and_old_chats_are_labelled() {
        let mut game = Conversation::new();
        game.title = "Game ideas".to_owned();
        game.memory = vec!["My game is called Ball Bearing Bash".to_owned()];
        game.messages = vec![ChatMessage::user(
            "The racing map has a giant loop.",
            Vec::new(),
        )];
        let mut current = Conversation::new();
        current.memory = vec!["Ball Bearing Bash note in this chat".to_owned()];
        let chats = vec![game.clone(), current.clone()];
        let mut passages = note_passages(&chats, Some(&current.id));
        passages.extend(recall::passages(&chats, Some(&current.id), 0, None));
        let (lines, _) = find(
            "What's my game called? Ball Bearing Bash?",
            &passages,
            3,
            220,
        );
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with("your note in \"Game ideas\" ("));
        let (lines, labels) = find("racing map loop", &passages, 3, 220);
        assert!(lines[0].starts_with("you in \"Game ideas\""));
        assert_eq!(labels, ["you in \"Game ideas\""]);
    }

    #[test]
    fn long_pieces_are_cut_and_small_models_get_fewer() {
        let passage = Passage {
            chat: String::new(),
            when: 0,
            from: "your file a.txt".into(),
            text: format!("lava floor {}", "word ".repeat(200)),
        };
        let (lines, _) = find("lava floor", &[passage], 3, 50);
        assert!(lines[0].ends_with("..."));
        assert!(lines[0].len() < 120);
        assert_eq!(budget(512), (1, 140));
        assert_eq!(budget(2048).0, 3);
    }
}
