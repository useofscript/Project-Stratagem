//! Likes and dislikes on Stratagem's answers.
//!
//! Each rating is saved on this PC only, in `ratings.json` in the app's data
//! folder (next to `chats\`). Nothing is sent anywhere. A chat training
//! session on the same PC reads the file (`stratagem_model/preferences.py`)
//! and, once there are enough likes, practises on the answers you liked and
//! learns to prefer them over the ones you disliked.
//!
//! A rating keeps its own copy of the question and answer, so a disliked
//! answer is still there after "Try again" replaces it in the chat. That is
//! what gives training a pair to learn from: the answer you disliked and the
//! one you liked for the same question.

use crate::chat::{ChatMessage, Conversation};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const FILE_NAME: &str = "ratings.json";
/// Matches preferences.MIN_LIKES: training waits for this many likes.
pub const MIN_LIKES: usize = 10;
/// Matches preferences.FORMAT.
pub const FORMAT: u32 = 1;
/// Messages before the answer kept with a rating, and their total length.
const HISTORY_MESSAGES: usize = 8;
const HISTORY_CHARS: usize = 6000;
pub const NOTE_CHARS: usize = 300;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rating {
    /// The same answer in the same chat always gets the same id.
    pub id: String,
    pub chat: String,
    pub liked: bool,
    /// What was wrong, typed after a dislike (optional).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// The chat before the answer, in the server's message format.
    pub messages: Vec<Value>,
    pub answer: String,
    pub when: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RatingsFile {
    format: u32,
    /// The "Learn from my likes and dislikes" switch. Training reads it too.
    use_for_training: bool,
    ratings: Vec<Rating>,
}

pub struct RatingStore {
    path: PathBuf,
    pub use_for_training: bool,
    pub ratings: Vec<Rating>,
}

/// A short id from the chat, the answer's place in it and its text.
pub fn rating_id(chat: &str, position: usize, answer: &str) -> String {
    // FNV-1a: stable between app versions (unlike Rust's default hasher).
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in format!("{chat}\u{0}{position}\u{0}{answer}").bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

/// One message as the training data writes it, or None for messages that
/// aren't part of the conversation (errors, empty answers).
fn training_message(message: &ChatMessage) -> Option<Value> {
    if message.error {
        return None;
    }
    match message.role.as_str() {
        "user" => {
            let mut text = message.text.trim().to_owned();
            for file in &message.attachments {
                // Pictures and files aren't kept; their names are, so the question still makes sense.
                text.push_str(&format!("\n(attached {})", file.name));
            }
            let text = text.trim().to_owned();
            (!text.is_empty()).then(|| json!({"role": "user", "content": text}))
        }
        "assistant" if !message.tool_calls.is_empty() => {
            let calls: Vec<Value> = message
                .tool_calls
                .iter()
                .map(|call| json!({"id": call.id, "name": call.name, "arguments": call.arguments}))
                .collect();
            Some(json!({"role": "assistant", "tool_calls": calls}))
        }
        "assistant" => {
            let text = message.text.trim();
            (!text.is_empty()).then(|| json!({"role": "assistant", "content": text}))
        }
        "tool" => {
            let text = message.text.trim();
            (!text.is_empty()).then(|| json!({"role": "tool", "content": text}))
        }
        _ => None,
    }
}

/// Whether the message at `position` is an answer that can be rated: a
/// finished written answer (not an error, and not only a tool request).
pub fn can_rate(messages: &[ChatMessage], position: usize) -> bool {
    messages.get(position).is_some_and(|message| {
        message.role == "assistant"
            && !message.error
            && message.tool_calls.is_empty()
            && !message.text.trim().is_empty()
    })
}

/// A rating for the answer at `position`: the newest messages before it
/// (starting at a question, within the size limits) and the answer itself.
pub fn rating_for(
    chat: &Conversation,
    position: usize,
    liked: bool,
    note: &str,
    when: u64,
) -> Option<Rating> {
    if !can_rate(&chat.messages, position) {
        return None;
    }
    let answer = chat.messages[position].text.trim().to_owned();
    let before: Vec<Value> = chat.messages[..position]
        .iter()
        .filter_map(training_message)
        .collect();
    let mut start = before.len().saturating_sub(HISTORY_MESSAGES);
    while start < before.len()
        && (before[start]["role"] != "user"
            || before[start..]
                .iter()
                .map(|message| message.to_string().len())
                .sum::<usize>()
                > HISTORY_CHARS)
    {
        start += 1;
    }
    let messages = before[start..].to_vec();
    if messages.is_empty() {
        return None;
    }
    let note: String = note
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(NOTE_CHARS)
        .collect();
    Some(Rating {
        id: rating_id(&chat.id, position, &answer),
        chat: chat.id.clone(),
        liked,
        note: if liked { String::new() } else { note },
        messages,
        answer,
        when,
    })
}

impl RatingStore {
    /// Reads the saved ratings; a missing or unreadable file starts empty.
    pub fn load(path: PathBuf) -> Self {
        let saved = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<RatingsFile>(&raw).ok());
        match saved {
            Some(file) => Self {
                path,
                use_for_training: file.use_for_training,
                ratings: file.ratings,
            },
            None => Self {
                path,
                use_for_training: true,
                ratings: Vec::new(),
            },
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn save(&self) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let file = RatingsFile {
            format: FORMAT,
            use_for_training: self.use_for_training,
            ratings: self.ratings.clone(),
        };
        let text = serde_json::to_string_pretty(&file).map_err(|error| error.to_string())?;
        let temporary = self.path.with_extension("json.tmp");
        fs::write(&temporary, text).map_err(|error| error.to_string())?;
        fs::rename(&temporary, &self.path).map_err(|error| error.to_string())
    }

    /// Adds a rating, or replaces the one for the same answer.
    pub fn set(&mut self, rating: Rating) {
        self.ratings.retain(|old| old.id != rating.id);
        self.ratings.push(rating);
    }

    pub fn remove(&mut self, id: &str) {
        self.ratings.retain(|old| old.id != id);
    }

    /// Forgets every rating from a chat (when the chat is deleted).
    pub fn remove_chat(&mut self, chat: &str) -> bool {
        let before = self.ratings.len();
        self.ratings.retain(|old| old.chat != chat);
        self.ratings.len() != before
    }

    pub fn clear(&mut self) {
        self.ratings.clear();
    }

    pub fn likes(&self) -> usize {
        self.ratings.iter().filter(|rating| rating.liked).count()
    }

    pub fn dislikes(&self) -> usize {
        self.ratings.len() - self.likes()
    }

    /// The rating saved for this answer, if there is one.
    pub fn find(&self, chat: &Conversation, position: usize) -> Option<&Rating> {
        let message = chat.messages.get(position)?;
        let id = rating_id(&chat.id, position, message.text.trim());
        self.ratings.iter().find(|rating| rating.id == id)
    }
}

/// One line for Settings: how many ratings there are and what training does with them.
pub fn summary(store: &RatingStore) -> String {
    let (likes, dislikes) = (store.likes(), store.dislikes());
    let counts = format!(
        "{likes} {} and {dislikes} {} saved.",
        if likes == 1 { "like" } else { "likes" },
        if dislikes == 1 { "dislike" } else { "dislikes" }
    );
    if !store.use_for_training {
        return format!("{counts} Training leaves them alone while this is off.");
    }
    if likes < MIN_LIKES {
        return format!("{counts} Training starts using them once there are {MIN_LIKES} likes.");
    }
    format!("{counts} The next chat training session practises on them.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Attachment, ToolCall};

    fn chat() -> Conversation {
        let mut chat = Conversation::new();
        chat.messages = vec![
            ChatMessage::user("Name a colour", Vec::new()),
            ChatMessage::assistant("Blue."),
            ChatMessage::user(
                "Another one?",
                vec![Attachment::from_bytes("notes.txt", b"hi").unwrap()],
            ),
            ChatMessage::assistant("Green."),
        ];
        chat
    }

    #[test]
    fn rating_keeps_the_question_before_the_answer() {
        let chat = chat();
        let rating = rating_for(&chat, 3, false, "  too   short ", 7).unwrap();
        assert!(!rating.liked);
        assert_eq!(rating.note, "too short");
        assert_eq!(rating.answer, "Green.");
        assert_eq!(rating.messages.len(), 3);
        assert_eq!(
            rating.messages[0],
            json!({"role": "user", "content": "Name a colour"})
        );
        assert_eq!(
            rating.messages[2]["content"],
            "Another one?\n(attached notes.txt)"
        );
        // A like keeps no note.
        assert_eq!(rating_for(&chat, 3, true, "ignored", 7).unwrap().note, "");
    }

    #[test]
    fn only_written_answers_can_be_rated() {
        let mut chat = chat();
        assert!(rating_for(&chat, 0, true, "", 0).is_none());
        chat.messages[1].error = true;
        assert!(rating_for(&chat, 1, true, "", 0).is_none());
        let mut asks = ChatMessage::assistant("");
        asks.tool_calls = vec![ToolCall {
            id: "c1".into(),
            name: "calculator".into(),
            arguments: json!({"expression": "2+2"}),
        }];
        chat.messages.push(ChatMessage::user("2+2?", Vec::new()));
        chat.messages.push(asks.clone());
        assert!(!can_rate(&chat.messages, 5));
        chat.messages
            .push(ChatMessage::tool_result(&asks.tool_calls[0], "4"));
        chat.messages.push(ChatMessage::assistant("It's 4."));
        let rating = rating_for(&chat, 7, true, "", 0).unwrap();
        // The tool step stays with the answer that used it; the error is left out.
        let roles: Vec<&str> = rating
            .messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles,
            ["user", "user", "assistant", "user", "assistant", "tool"]
        );
        assert_eq!(rating.messages[4]["tool_calls"][0]["name"], "calculator");
    }

    #[test]
    fn long_chats_keep_only_the_newest_messages_and_start_with_a_question() {
        let mut chat = Conversation::new();
        for index in 0..20 {
            chat.messages
                .push(ChatMessage::user(format!("question {index}"), Vec::new()));
            chat.messages.push(ChatMessage::assistant("x".repeat(900)));
        }
        let rating = rating_for(&chat, 39, true, "", 0).unwrap();
        assert!(rating.messages.len() <= HISTORY_MESSAGES);
        assert_eq!(rating.messages[0]["role"], "user");
        assert_eq!(rating.messages.last().unwrap()["content"], "question 19");
    }

    #[test]
    fn store_saves_replaces_and_forgets() {
        let dir = std::env::temp_dir().join(format!(
            "stratagem-ratings-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let path = dir.join(FILE_NAME);
        let chat = chat();
        let mut store = RatingStore::load(path.clone());
        assert!(store.use_for_training);
        store.set(rating_for(&chat, 1, true, "", 1).unwrap());
        store.set(rating_for(&chat, 3, true, "", 1).unwrap());
        // Changing your mind replaces the rating instead of adding one.
        store.set(rating_for(&chat, 3, false, "wrong colour", 2).unwrap());
        assert_eq!((store.likes(), store.dislikes()), (1, 1));
        assert!(!store.find(&chat, 3).unwrap().liked);
        store.use_for_training = false;
        store.save().unwrap();

        let mut again = RatingStore::load(path.clone());
        assert!(!again.use_for_training);
        assert_eq!(again.ratings, store.ratings);
        let raw: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["format"], FORMAT);
        assert!(again.remove_chat(&chat.id));
        assert!(again.ratings.is_empty());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn ids_are_stable_and_differ_per_answer() {
        assert_eq!(rating_id("a", 1, "Blue."), rating_id("a", 1, "Blue."));
        assert_ne!(rating_id("a", 1, "Blue."), rating_id("a", 1, "Green."));
        assert_ne!(rating_id("a", 1, "Blue."), rating_id("b", 1, "Blue."));
        assert_eq!(rating_id("a", 1, "Blue.").len(), 16);
    }

    #[test]
    fn summary_says_when_training_starts() {
        let mut store = RatingStore {
            path: PathBuf::from("x"),
            use_for_training: true,
            ratings: Vec::new(),
        };
        assert!(summary(&store).contains("once there are 10 likes"));
        let chat = chat();
        for when in 0..MIN_LIKES as u64 {
            let mut rating = rating_for(&chat, 1, true, "", when).unwrap();
            rating.id = format!("{when}");
            store.set(rating);
        }
        assert!(summary(&store).contains("next chat training session"));
        store.use_for_training = false;
        assert!(summary(&store).contains("leaves them alone"));
    }
}
