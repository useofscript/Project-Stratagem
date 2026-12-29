//! Which of Stratagem's models the chat is using, and whether training has
//! saved a newer one since it started.
//!
//! Training saves checkpoints in `StratagemTraining\checkpoints`: the chat
//! model (`stratagem-chat`) when chat training has made one, otherwise the
//! book-and-code model (`stratagem-bpe`, or the older letter model
//! `stratagem-60m`). Every file is replaced in one step when it's saved, so
//! the time `model.pt` was written says when that model was last updated.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

/// How often the app looks for a newer model.
pub const SCAN_EVERY: Duration = Duration::from_secs(30);

/// When the checkpoint's weights were last saved.
pub fn saved_at(checkpoint: &Path) -> Option<SystemTime> {
    fs::metadata(checkpoint.join("model.pt")).and_then(|meta| meta.modified()).ok()
}

/// A plain name for a checkpoint folder.
pub fn label(checkpoint: &Path) -> &'static str {
    match checkpoint.file_name().and_then(|name| name.to_str()) {
        Some("stratagem-chat") => "chat model",
        Some("stratagem-bpe") => "book-and-code model",
        Some("stratagem-60m") => "older letter-by-letter model",
        _ => "model",
    }
}

/// A model saved again in the same folder is offered once it is at least this
/// much newer, so a model that training saves every half hour doesn't ask
/// to be switched to every half hour.
pub const RESAVE_GAP: Duration = Duration::from_secs(2 * 60 * 60);

/// Is `candidate` newer than the model the server started with? A different
/// folder counts (the app only offers the folder it would pick itself), and
/// so does the same folder saved again `RESAVE_GAP` or more later.
pub fn is_newer(started: &Path, started_at: SystemTime, candidate: &Path, candidate_at: SystemTime) -> bool {
    if candidate != started {
        return true;
    }
    candidate_at.duration_since(started_at).is_ok_and(|later| later >= RESAVE_GAP)
}

/// "just now", "12 min ago", "3 hours ago", "2 days ago".
pub fn ago(when: SystemTime, now: SystemTime) -> String {
    let minutes = now.duration_since(when).map(|age| age.as_secs() / 60).unwrap_or(0);
    match minutes {
        0 => "just now".to_owned(),
        1..=59 => format!("{minutes} min ago"),
        60..=2879 => {
            let hours = minutes / 60;
            format!("{hours} hour{} ago", if hours == 1 { "" } else { "s" })
        }
        _ => format!("{} days ago", minutes / 1440),
    }
}

/// What the app remembers about the running model.
#[derive(Default)]
pub struct ModelWatch {
    /// The folder the server was started with, and when its model was saved.
    pub started: Option<(PathBuf, SystemTime)>,
    /// A newer model found since, not yet switched to.
    pub newer: Option<(PathBuf, SystemTime)>,
    /// "Not now" was pressed for the model saved at this time.
    pub dismissed: Option<SystemTime>,
    pub last_scan: Option<std::time::Instant>,
}

impl ModelWatch {
    /// Remembers what the server was started with.
    pub fn started_with(&mut self, checkpoint: &Path) {
        self.started = saved_at(checkpoint).map(|time| (checkpoint.to_path_buf(), time));
        self.newer = None;
    }

    /// Looks again. `candidate` is the folder the app would pick now.
    pub fn scan(&mut self, candidate: Option<PathBuf>) {
        self.last_scan = Some(std::time::Instant::now());
        let (Some((started, started_at)), Some(candidate)) = (self.started.as_ref(), candidate) else {
            self.newer = None;
            return;
        };
        self.newer = saved_at(&candidate)
            .filter(|candidate_at| is_newer(started, *started_at, &candidate, *candidate_at))
            .filter(|candidate_at| self.dismissed != Some(*candidate_at))
            .map(|candidate_at| (candidate, candidate_at));
    }

    pub fn due(&self) -> bool {
        self.last_scan.is_none_or(|at| at.elapsed() >= SCAN_EVERY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(root: &Path, name: &str) -> PathBuf {
        let folder = root.join(name);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("model.pt"), name).unwrap();
        folder
    }

    fn set_time(folder: &Path, when: SystemTime) {
        fs::File::options().write(true).open(folder.join("model.pt")).unwrap().set_modified(when).unwrap();
    }

    #[test]
    fn labels_and_ages_read_plainly() {
        assert_eq!(label(Path::new("C:/x/checkpoints/stratagem-chat")), "chat model");
        assert_eq!(label(Path::new("/x/stratagem-bpe")), "book-and-code model");
        assert_eq!(label(Path::new("/x/my-own")), "model");
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        assert_eq!(ago(now - Duration::from_secs(30), now), "just now");
        assert_eq!(ago(now - Duration::from_secs(12 * 60), now), "12 min ago");
        assert_eq!(ago(now - Duration::from_secs(3600), now), "1 hour ago");
        assert_eq!(ago(now - Duration::from_secs(3 * 86400), now), "3 days ago");
        assert_eq!(ago(now + Duration::from_secs(60), now), "just now");
    }

    #[test]
    fn newer_means_another_folder_or_a_later_save() {
        let (a, b) = (Path::new("/c/stratagem-bpe"), Path::new("/c/stratagem-chat"));
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(5_000);
        assert!(is_newer(a, t, b, t));
        assert!(is_newer(a, t, a, t + RESAVE_GAP));
        assert!(!is_newer(a, t, a, t + Duration::from_secs(30 * 60)), "a half-hourly save alone doesn't ask");
        assert!(!is_newer(a, t, a, t));
        assert!(!is_newer(a, t, a, t - Duration::from_secs(120)));
    }

    #[test]
    fn watch_offers_a_newer_save_until_dismissed() {
        let root = std::env::temp_dir().join(format!("stratagem-model-watch-{}", uuid::Uuid::new_v4().simple()));
        let book = checkpoint(&root, "stratagem-bpe");
        let base = SystemTime::now() - Duration::from_secs(5 * 3600);
        set_time(&book, base);
        let mut watch = ModelWatch::default();
        watch.started_with(&book);
        watch.scan(Some(book.clone()));
        assert!(watch.newer.is_none(), "nothing new yet");

        set_time(&book, base + Duration::from_secs(600));
        watch.scan(Some(book.clone()));
        assert!(watch.newer.is_none(), "10 minutes newer isn't enough");
        set_time(&book, base + RESAVE_GAP);
        watch.scan(Some(book.clone()));
        assert_eq!(watch.newer.as_ref().map(|(path, _)| path), Some(&book), "the same model saved again");

        let chat = checkpoint(&root, "stratagem-chat");
        watch.scan(Some(chat.clone()));
        let (found, found_at) = watch.newer.clone().unwrap();
        assert_eq!(found, chat, "chat training made a chat model");

        watch.dismissed = Some(found_at);
        watch.scan(Some(chat.clone()));
        assert!(watch.newer.is_none(), "Not now hides it until the next save");

        watch.started_with(&chat);
        watch.scan(Some(chat.clone()));
        assert!(watch.newer.is_none() && watch.started.as_ref().unwrap().0 == chat);
        fs::remove_dir_all(&root).unwrap();
    }
}
