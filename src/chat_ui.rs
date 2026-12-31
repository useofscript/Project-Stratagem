//! The ChatGPT-style chat window: chat list, messages, message box.

use super::*;
use crate::chat::{
    parse_inline, parse_markdown, request_body, start_stream, Attachment, Block, ChatMessage,
    Conversation, GenerationOptions, Span, StreamEvent, ToolCall, MAX_FILES, MAX_IMAGES,
};
use crate::mcp::Permission;
use crate::tools::{self, Source};
use std::collections::VecDeque;
use std::sync::mpsc;

/// What was picked on a chat in the chat list.
enum RowAction {
    Open(String),
    Rename(String),
    FinishRename,
    CancelRename,
    SaveAsFile(String),
    Delete(String),
}

/// The menu on a chat in the list (the "..." button and right-click).
fn row_menu(ui: &mut egui::Ui, id: &str, action: &mut Option<RowAction>) {
    if ui.button("Rename").clicked() {
        *action = Some(RowAction::Rename(id.to_owned()));
        ui.close();
    }
    if ui.button("Save as file...").clicked() {
        *action = Some(RowAction::SaveAsFile(id.to_owned()));
        ui.close();
    }
    if ui.button("Delete").clicked() {
        *action = Some(RowAction::Delete(id.to_owned()));
        ui.close();
    }
}

/// What a button under a message asked for.
enum MessageAction {
    Copy(String),
    TryAgain,
    Edit,
    /// Like (true) or dislike (false) an answer; pressing it again takes it back.
    Rate(bool),
}

/// Most tool steps in a row after one message, so a confused model can't loop.
pub(crate) const MAX_TOOL_ROUNDS: u32 = 4;
const TOOL_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) const SIDEBAR: Color32 = Color32::from_rgb(13, 15, 19);
const USER_BUBBLE: Color32 = Color32::from_rgb(38, 43, 53);
const CODE_BG: Color32 = Color32::from_rgb(8, 10, 14);
const COMPOSER_ID: &str = "stratagem-chat-composer";

pub(crate) struct ActiveStream {
    pub chat_id: String,
    pub receiver: mpsc::Receiver<StreamEvent>,
    pub cancel: Arc<AtomicBool>,
}

/// Tools Stratagem asked for that are still being run.
pub(crate) struct ToolRun {
    pub chat_id: String,
    pub queue: VecDeque<ToolCall>,
    pub waiting: Option<ToolWait>,
}

pub(crate) enum ToolWait {
    /// Waiting for the user to allow or refuse an MCP tool.
    Asking { call: ToolCall, server: String },
    /// Waiting for the user to allow or refuse running Python in the sandbox.
    AskingCode { call: ToolCall, needs: crate::sandbox::Needs },
    /// Waiting for the user to allow or refuse a server job (always asks).
    AskingServerJob { call: ToolCall, job: crate::server_jobs::Job },
    Running { call: ToolCall, receiver: mpsc::Receiver<Result<String, String>> },
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ToolAnswer {
    Once,
    Always,
    No,
}

/// Chat window state kept on the app.
pub(crate) struct ChatState {
    pub store: crate::chat::ChatStore,
    pub chats: Vec<Conversation>,
    pub current: Option<String>,
    pub composer: String,
    pub attachments: Vec<Attachment>,
    pub stream: Option<ActiveStream>,
    pub notice: String,
    pub server_online: Arc<AtomicBool>,
    /// The model's context in tokens, as the server reports it.
    pub context_length: Arc<std::sync::atomic::AtomicUsize>,
    /// Where auto compact started the last request, per chat.
    pub compacted_from: std::collections::HashMap<String, usize>,
    pub probe_in_flight: Arc<AtomicBool>,
    pub last_probe: Instant,
    pub confirm_delete: Option<String>,
    /// What's typed in the chat list's search box.
    pub search: String,
    /// The chat being renamed in the list, and the name typed so far.
    pub renaming: Option<String>,
    pub rename_draft: String,
    pub rename_focus: bool,
    pub tool_run: Option<ToolRun>,
    pub show_notes: bool,
    pub note_draft: String,
    /// Tool steps since the user's last message.
    pub tool_rounds: u32,
    /// Debug builds only: text sent once at start, for automated screenshots.
    pub demo_send: Option<String>,
    /// Whether Docker can run the sandbox (checked in the background).
    pub docker: Arc<Mutex<Option<crate::sandbox::DockerStatus>>>,
    pub docker_ready: Arc<AtomicBool>,
    /// PDFs are being read for old-chat search.
    pub pdf_reading: Arc<AtomicBool>,
    /// The second tick on a card for restarting or shutting down the server.
    pub server_job_confirmed: bool,
    /// Likes and dislikes on answers, saved on this PC (ratings.json).
    pub ratings: crate::ratings::RatingStore,
    /// The answer whose "what was wrong?" box is open: chat, position, text typed.
    pub rating_note: Option<(String, usize, String)>,
    /// What was read from the folders chosen for "look things up first".
    pub lookup_index: Arc<Mutex<crate::lookup::FolderIndex>>,
    pub lookup_reading: Arc<AtomicBool>,
    /// When the folders were last read (they're read again every few minutes).
    pub lookup_read_at: Option<Instant>,
}

impl ChatState {
    pub fn new(dir: PathBuf) -> Self {
        let ratings_path = dir.parent().unwrap_or(&dir).join(crate::ratings::FILE_NAME);
        let store = crate::chat::ChatStore::new(dir);
        let chats = store.load_all();
        let mut state = Self {
            store,
            chats,
            current: None,
            composer: String::new(),
            attachments: Vec::new(),
            stream: None,
            notice: String::new(),
            server_online: Arc::new(AtomicBool::new(false)),
            context_length: Arc::new(std::sync::atomic::AtomicUsize::new(crate::chat::DEFAULT_CONTEXT)),
            compacted_from: std::collections::HashMap::new(),
            probe_in_flight: Arc::new(AtomicBool::new(false)),
            last_probe: Instant::now() - Duration::from_secs(10),
            confirm_delete: None,
            search: String::new(),
            renaming: None,
            rename_draft: String::new(),
            rename_focus: false,
            tool_run: None,
            show_notes: false,
            note_draft: String::new(),
            tool_rounds: 0,
            demo_send: if cfg!(debug_assertions) { std::env::var("STRATAGEM_DEMO_SEND").ok() } else { None },
            docker: Arc::new(Mutex::new(None)),
            docker_ready: Arc::new(AtomicBool::new(false)),
            pdf_reading: Arc::new(AtomicBool::new(false)),
            server_job_confirmed: false,
            ratings: crate::ratings::RatingStore::load(ratings_path),
            rating_note: None,
            lookup_index: Arc::new(Mutex::new(crate::lookup::FolderIndex::default())),
            lookup_reading: Arc::new(AtomicBool::new(false)),
            lookup_read_at: None,
        };
        // Debug builds only: fill the search box or start renaming the newest
        // chat at start, for automated screenshots.
        if cfg!(debug_assertions) {
            if let Ok(search) = std::env::var("STRATAGEM_DEMO_SEARCH") {
                state.search = search;
            }
            if let (Ok(name), Some(first)) = (std::env::var("STRATAGEM_DEMO_RENAME"), state.chats.first()) {
                state.renaming = Some(first.id.clone());
                state.rename_draft = name;
                state.rename_focus = true;
            }
        }
        state.check_docker();
        state
    }

    /// Looks for Docker in the background (it takes a few seconds).
    pub fn check_docker(&self) {
        let (status, ready) = (Arc::clone(&self.docker), Arc::clone(&self.docker_ready));
        if let Ok(mut slot) = status.lock() {
            *slot = None;
        }
        thread::spawn(move || {
            let found = crate::sandbox::docker_status(&crate::sandbox::docker_program());
            ready.store(found.ready(), Ordering::Release);
            if let Ok(mut slot) = status.lock() {
                *slot = Some(found);
            }
        });
    }
}

impl StratagemApp {
    /// The local server the chat window talks to.
    pub(crate) fn chat_server_base(&self) -> String {
        let custom = self.settings.chat_server_url.trim();
        if custom.is_empty() {
            self.native_model_url()
        } else {
            normalize_base_url(custom)
        }
    }

    fn current_chat_index(&self) -> Option<usize> {
        let id = self.chat.current.as_ref()?;
        self.chat.chats.iter().position(|chat| &chat.id == id)
    }

    pub(crate) fn streaming(&self) -> bool {
        self.chat.stream.is_some() || self.chat.tool_run.is_some()
    }

    pub(crate) fn new_chat(&mut self) {
        self.chat.current = None;
        self.chat.composer.clear();
        self.chat.attachments.clear();
        self.chat.notice.clear();
        self.page = Page::Chat;
    }

    fn save_chat(&mut self, id: &str) {
        let mut has_pdf = false;
        if let Some(chat) = self.chat.chats.iter().find(|chat| chat.id == id) {
            if let Err(error) = self.chat.store.save(chat) {
                self.log(format!("Could not save chat: {error}"));
            }
            has_pdf = chat.messages.last().is_some_and(|message| message.attachments.iter().any(|file| file.name.to_lowercase().ends_with(".pdf")));
        }
        if has_pdf {
            self.read_new_pdfs();
        }
    }

    fn delete_chat(&mut self, id: &str) {
        if self.chat.stream.as_ref().is_some_and(|stream| stream.chat_id == id) {
            self.stop_stream();
        }
        if let Err(error) = self.chat.store.delete(id) {
            self.log(format!("Could not delete chat: {error}"));
            return;
        }
        self.chat.chats.retain(|chat| chat.id != id);
        // A deleted chat takes its likes and dislikes with it.
        if self.chat.ratings.remove_chat(id) {
            self.save_ratings();
        }
        if self.chat.rating_note.as_ref().is_some_and(|(chat, _, _)| chat == id) {
            self.chat.rating_note = None;
        }
        if self.chat.current.as_deref() == Some(id) {
            self.chat.current = None;
        }
    }

    pub(crate) fn save_ratings(&mut self) {
        if let Err(error) = self.chat.ratings.save() {
            self.log(format!("Could not save likes and dislikes: {error}"));
        }
    }

    /// Likes or dislikes the answer at `position`. Pressing the same button
    /// again takes the rating back. A dislike opens a box for what was wrong.
    fn rate_answer(&mut self, chat_id: &str, position: usize, liked: bool) {
        let Some(chat) = self.chat.chats.iter().find(|chat| chat.id == chat_id) else { return };
        let existing = self.chat.ratings.find(chat, position).cloned();
        match existing {
            Some(old) if old.liked == liked => {
                self.chat.ratings.remove(&old.id);
                self.chat.rating_note = None;
            }
            _ => {
                let Some(rating) = crate::ratings::rating_for(chat, position, liked, "", crate::chat::now_secs()) else { return };
                self.chat.ratings.set(rating);
                self.chat.rating_note = (!liked).then(|| (chat_id.to_owned(), position, String::new()));
            }
        }
        self.save_ratings();
    }

    /// Saves what was typed in the "what was wrong?" box with the dislike.
    fn save_rating_note(&mut self) {
        let Some((chat_id, position, note)) = self.chat.rating_note.take() else { return };
        let Some(chat) = self.chat.chats.iter().find(|chat| chat.id == chat_id) else { return };
        let Some(old) = self.chat.ratings.find(chat, position).cloned() else { return };
        if let Some(rating) = crate::ratings::rating_for(chat, position, false, &note, old.when) {
            self.chat.ratings.set(rating);
            self.save_ratings();
        }
    }

    /// Reads the chosen folders again in the background when they changed,
    /// or every 10 minutes so new and edited files are found.
    pub(crate) fn refresh_lookup_folders(&mut self, force: bool) {
        let folders: Vec<String> = if self.settings.lookup_enabled { self.settings.lookup_folders.clone() } else { Vec::new() };
        let changed = self.chat.lookup_index.lock().map(|index| index.folders != folders).unwrap_or(true);
        let stale = self.chat.lookup_read_at.is_none_or(|at| at.elapsed() > Duration::from_secs(600));
        if !(force || changed || (stale && !folders.is_empty())) || self.chat.lookup_reading.swap(true, Ordering::AcqRel) {
            return;
        }
        self.chat.lookup_read_at = Some(Instant::now());
        let index = Arc::clone(&self.chat.lookup_index);
        let reading = Arc::clone(&self.chat.lookup_reading);
        thread::spawn(move || {
            let fresh = crate::lookup::index_folders(&folders);
            if let Ok(mut slot) = index.lock() {
                *slot = fresh;
            }
            reading.store(false, Ordering::Release);
        });
    }

    /// Looks up the user's last question in what they allowed: the chosen
    /// folders, notes in other chats, and old chats when old-chat search is on.
    fn look_up(&self, chat_id: &str, context: usize) -> (Vec<String>, Vec<String>) {
        if !self.settings.lookup_enabled {
            return (Vec::new(), Vec::new());
        }
        let Some(chat) = self.chat.chats.iter().find(|chat| chat.id == chat_id) else { return (Vec::new(), Vec::new()) };
        let Some(question) = chat.messages.iter().rev().find(|message| message.role == "user").map(|message| message.text.clone()) else {
            return (Vec::new(), Vec::new());
        };
        let mut passages = crate::lookup::note_passages(&self.chat.chats, Some(chat_id));
        if self.settings.chat_memory_search {
            // Stratagem's own old answers are left out: a small model can be wrong,
            // and reading its mistakes back would make it repeat them.
            let old = crate::recall::passages(&self.chat.chats, Some(chat_id), 0, Some(&data_dir().join("file-text")));
            // So are questions you asked before: they don't hold the answer.
            passages.extend(old.into_iter().filter(|passage| passage.from != "Stratagem" && !passage.text.trim_end().ends_with('?')));
        }
        if let Ok(index) = self.chat.lookup_index.lock() {
            passages.extend(index.passages.iter().cloned());
        }
        let (limit, chars) = crate::lookup::budget(context);
        crate::lookup::find(&question, &passages, limit, chars)
    }

    /// Checks the chat server's /health every few seconds, off the UI thread.
    pub(crate) fn update_chat_server_status(&mut self) {
        if self.chat.last_probe.elapsed() < Duration::from_secs(3)
            || self.chat.probe_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return;
        }
        self.chat.last_probe = Instant::now();
        let url = format!("{}/health", self.chat_server_base());
        let online = Arc::clone(&self.chat.server_online);
        let in_flight = Arc::clone(&self.chat.probe_in_flight);
        let context = Arc::clone(&self.chat.context_length);
        thread::spawn(move || {
            let response = reqwest::blocking::Client::builder()
                .timeout(Duration::from_millis(1500))
                .build()
                .ok()
                .and_then(|client| client.get(url).send().ok())
                .filter(|response| response.status().is_success());
            let ready = response.is_some();
            if let Some(length) = response
                .and_then(|response| response.json::<serde_json::Value>().ok())
                .and_then(|health| health.get("context_length").and_then(serde_json::Value::as_u64))
                .filter(|length| (64..=1_000_000).contains(length))
            {
                context.store(length as usize, Ordering::Release);
            }
            online.store(ready, Ordering::Release);
            in_flight.store(false, Ordering::Release);
        });
    }

    fn add_attachment(&mut self, attachment: Attachment) {
        let images = self.chat.attachments.iter().filter(|file| file.is_image).count();
        let files = self.chat.attachments.len() - images;
        if attachment.is_image && images >= MAX_IMAGES {
            self.chat.notice = format!("You can add up to {MAX_IMAGES} pictures to one message.");
        } else if !attachment.is_image && files >= MAX_FILES {
            self.chat.notice = format!("You can add up to {MAX_FILES} files to one message.");
        } else {
            self.chat.attachments.push(attachment);
        }
    }

    fn attach_from_dialog(&mut self) {
        let Some(paths) = rfd::FileDialog::new()
            .add_filter("Pictures and files", &["png", "jpg", "jpeg", "gif", "bmp", "webp", "txt", "md", "pdf", "json", "csv", "lua", "luau", "py", "rs", "js", "ts", "html", "css", "toml", "yaml", "yml", "ps1", "obj", "gltf"])
            .add_filter("All files", &["*"])
            .pick_files()
        else {
            return;
        };
        for path in paths {
            match Attachment::from_path(&path) {
                Ok(file) => self.add_attachment(file),
                Err(error) => self.chat.notice = error,
            }
        }
    }

    /// Files dropped onto the window are added to the message box.
    pub(crate) fn take_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|input| input.raw.dropped_files.clone());
        if dropped.is_empty() || self.page != Page::Chat {
            return;
        }
        for file in dropped {
            let path = file.path();
            let result = if path.is_file() {
                Attachment::from_path(path)
            } else {
                let name = path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_else(|| "file".to_owned());
                file.bytes().and_then(|bytes| Attachment::from_bytes(&name, &bytes))
            };
            match result {
                Ok(attachment) => self.add_attachment(attachment),
                Err(error) => self.chat.notice = error,
            }
        }
    }

    fn send_message(&mut self, ctx: &egui::Context) {
        let text = self.chat.composer.trim().to_owned();
        if self.streaming() || (text.is_empty() && self.chat.attachments.is_empty()) {
            return;
        }
        let index = match self.current_chat_index() {
            Some(index) => index,
            None => {
                let chat = Conversation::new();
                self.chat.current = Some(chat.id.clone());
                self.chat.chats.insert(0, chat);
                0
            }
        };
        let attachments = std::mem::take(&mut self.chat.attachments);
        self.chat.composer.clear();
        self.chat.notice.clear();
        self.chat.tool_rounds = 0;
        let chat = &mut self.chat.chats[index];
        chat.messages.push(ChatMessage::user(text, attachments));
        chat.refresh_title();
        chat.updated = crate::chat::now_secs();
        let chat_id = chat.id.clone();

        // Newest chat goes to the top of the list.
        let moved = self.chat.chats.remove(index);
        self.chat.chats.insert(0, moved);
        self.request_reply(ctx, &chat_id);
    }

    /// Asks the model for the next reply in a chat and starts streaming it.
    fn request_reply(&mut self, ctx: &egui::Context, chat_id: &str) {
        let url = crate::chat::completions_url(&self.chat_server_base());
        let offer_tools = self.settings.chat_tools;
        let context = self.chat.context_length.load(Ordering::Acquire);
        let (lookup, looked_in) = self.look_up(chat_id, context);
        let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == chat_id) else { return };
        let options = GenerationOptions {
            max_tokens: self.settings.chat_max_tokens,
            temperature: self.settings.chat_temperature,
            system_prompt: self.settings.chat_system_prompt.clone(),
            memory: chat.memory.clone(),
            tools: if offer_tools { tools::offered_tools() } else { Vec::new() },
            summary: Vec::new(),
            lookup,
        };
        let (start, summary) = crate::chat::compact(&chat.messages, &options, context);
        let options = GenerationOptions { summary, ..options };
        let body = request_body(&chat.messages[start..], &options);
        if start > 0 {
            self.chat.compacted_from.insert(chat_id.to_owned(), start);
        } else {
            self.chat.compacted_from.remove(chat_id);
        }
        let mut answer = ChatMessage::assistant("");
        answer.looked_up = looked_in;
        chat.messages.push(answer);
        let cancel = Arc::new(AtomicBool::new(false));
        let wake_ctx = ctx.clone();
        let receiver = start_stream(url, body, Arc::clone(&cancel), move || wake_ctx.request_repaint());
        self.chat.stream = Some(ActiveStream { chat_id: chat_id.to_owned(), receiver, cancel });
        self.save_chat(chat_id);
    }

    fn stop_stream(&mut self) {
        if let Some(stream) = &self.chat.stream {
            stream.cancel.store(true, Ordering::Release);
            let id = stream.chat_id.clone();
            self.chat.stream = None;
            self.finish_reply(&id, None);
        }
        if let Some(run) = self.chat.tool_run.take() {
            if let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == run.chat_id) {
                let mut note = ChatMessage::assistant("(Stopped before the tools finished.)");
                note.error = true;
                chat.messages.push(note);
            }
            self.save_chat(&run.chat_id);
        }
    }

    /// "Try again": drops the last answer (and any tool steps in it) and asks
    /// the model again for the same message.
    fn try_again(&mut self, ctx: &egui::Context) {
        if self.streaming() {
            return;
        }
        let Some(index) = self.current_chat_index() else { return };
        let chat = &mut self.chat.chats[index];
        let Some(start) = crate::chat::last_answer_start(&chat.messages) else { return };
        chat.messages.truncate(start);
        chat.updated = crate::chat::now_secs();
        let chat_id = chat.id.clone();
        self.chat.notice.clear();
        self.chat.tool_rounds = 0;
        self.request_reply(ctx, &chat_id);
    }

    /// "Edit": takes the user's last message (and the answer to it) back into
    /// the message box, so it can be changed and sent again.
    fn edit_last(&mut self) {
        if self.streaming() {
            return;
        }
        if !self.chat.composer.trim().is_empty() || !self.chat.attachments.is_empty() {
            self.chat.notice = "Send or clear what's in the message box first, then press Edit.".to_owned();
            return;
        }
        let Some(index) = self.current_chat_index() else { return };
        let chat = &mut self.chat.chats[index];
        let Some(position) = crate::chat::last_user_message(&chat.messages) else { return };
        let named_by_app = chat.auto_title().is_some_and(|title| title == chat.title);
        let message = chat.messages.remove(position);
        chat.messages.truncate(position);
        if position == 0 && named_by_app {
            // The chat is empty again, so its title comes from the new first message
            // (unless the user renamed it by hand).
            chat.title = "New chat".to_owned();
        }
        chat.updated = crate::chat::now_secs();
        let chat_id = chat.id.clone();
        self.chat.composer = message.text;
        self.chat.attachments = message.attachments;
        self.chat.notice.clear();
        self.chat.compacted_from.remove(&chat_id);
        self.save_chat(&chat_id);
    }

    /// Ends the reply in the chat: saves it, or turns an empty reply into an error.
    fn finish_reply(&mut self, chat_id: &str, error: Option<String>) {
        if let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == chat_id) {
            if let Some(last) = chat.messages.last_mut().filter(|message| message.role == "assistant") {
                if let Some(error) = error {
                    if last.text.trim().is_empty() {
                        last.text = error;
                        last.error = true;
                    } else {
                        last.text.push_str(&format!("\n\n_{error}_"));
                    }
                } else if last.text.trim().is_empty() && last.tool_calls.is_empty() {
                    last.text = "(Stopped before Stratagem wrote anything.)".to_owned();
                    last.error = true;
                }
            }
            chat.updated = crate::chat::now_secs();
        }
        self.save_chat(chat_id);
    }

    /// After a finished reply that asked for tools, starts running them.
    fn begin_tools(&mut self, chat_id: &str) {
        let Some(chat) = self.chat.chats.iter().find(|chat| chat.id == chat_id) else { return };
        let Some(last) = chat.messages.last().filter(|message| message.role == "assistant" && !message.error) else { return };
        if last.tool_calls.is_empty() {
            return;
        }
        self.chat.tool_rounds += 1;
        self.chat.tool_run = Some(ToolRun { chat_id: chat_id.to_owned(), queue: last.tool_calls.iter().cloned().collect(), waiting: None });
    }

    fn add_tool_result(&mut self, chat_id: &str, call: &ToolCall, text: String) {
        if let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == chat_id) {
            chat.messages.push(ChatMessage::tool_result(call, text));
            chat.updated = crate::chat::now_secs();
        }
        self.save_chat(chat_id);
    }

    fn remember(&mut self, chat_id: &str, call: &ToolCall) -> String {
        let note = call.arguments.get("note").and_then(serde_json::Value::as_str).and_then(tools::clean_note);
        let Some(note) = note else { return "Error: the note was empty.".to_owned() };
        let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == chat_id) else { return "Error: no chat.".to_owned() };
        if !chat.memory.contains(&note) {
            chat.memory.push(note);
            while chat.memory.len() > tools::MAX_NOTES {
                chat.memory.remove(0);
            }
        }
        "Saved.".to_owned()
    }

    fn run_mcp_tool(&mut self, ctx: &egui::Context, call: ToolCall, server_id: &str) -> ToolWait {
        let (sender, receiver) = mpsc::channel();
        let server = self.settings.mcp_servers.iter().find(|server| server.id == server_id).cloned();
        let wake = ctx.clone();
        self.log(format!("Running tool {} from {server_id}", call.name));
        let name = call.name.clone();
        let arguments = call.arguments.clone();
        thread::spawn(move || {
            let result = match server {
                Some(server) if name == crate::gnb_studio::TEST_TOOL => crate::mcp::test_game(
                    &server.command, &server.args, crate::gnb_studio::test_seconds(&arguments), TOOL_TIMEOUT),
                Some(server) => {
                    let studio = crate::gnb_studio::is_studio(&server);
                    crate::mcp::call_tool(&server.command, &server.args, &name, &arguments, TOOL_TIMEOUT, studio)
                }
                None => Err("that tool's server isn't set up any more".to_owned()),
            };
            let _ = sender.send(result);
            wake.request_repaint();
        });
        ToolWait::Running { call, receiver }
    }

    /// `search_memory`: looks back at old chats, and at the part of this chat
    /// that auto compact has cut from what Stratagem sees.
    fn search_memory(&self, chat_id: &str, call: &ToolCall) -> String {
        let query = call.arguments.get("query").and_then(serde_json::Value::as_str).unwrap_or("");
        let hidden = self.chat.compacted_from.get(chat_id).copied().unwrap_or(0);
        let cache = data_dir().join("file-text");
        let passages = crate::recall::passages(&self.chat.chats, Some(chat_id), hidden, Some(&cache));
        crate::recall::answer(query, &passages)
    }

    /// Reads the text of PDFs in the chats, in the background and once each,
    /// so `search_memory` can look in them too.
    pub(crate) fn read_new_pdfs(&mut self) {
        if !self.settings.chat_memory_search || self.chat.pdf_reading.swap(true, Ordering::AcqRel) {
            return;
        }
        let cache = data_dir().join("file-text");
        let _ = fs::create_dir_all(&cache);
        let pdfs = crate::recall::unread_pdfs(&self.chat.chats, &cache);
        let python = self.settings.native_python_path.trim().to_owned();
        let model_dir = PathBuf::from(self.settings.native_model_dir.trim());
        if pdfs.is_empty() || python.is_empty() || !model_dir.join("stratagem_model").is_dir() {
            self.chat.pdf_reading.store(false, Ordering::Release);
            return;
        }
        let busy = Arc::clone(&self.chat.pdf_reading);
        let logs = Arc::clone(&self.logs);
        let log_path = self.log_path.clone();
        thread::spawn(move || {
            for pdf in pdfs {
                if let Err(error) = crate::recall::read_pdf(&python, &model_dir, &pdf, &cache) {
                    push_log(&logs, &log_path, format!("Could not read {} for old-chat search: {error}", pdf.name));
                }
            }
            busy.store(false, Ordering::Release);
        });
    }

    /// Runs `run_python` or `run_shell` for the chat, off the UI thread: in a
    /// Docker container when Docker is ready, otherwise in the Python sandbox.
    fn run_sandbox(&mut self, ctx: &egui::Context, call: ToolCall, chat_id: &str, allow: crate::sandbox::Needs) -> ToolWait {
        let (sender, receiver) = mpsc::channel();
        let python = self.settings.native_python_path.clone();
        let root = data_dir().join("sandbox");
        let chat_id = chat_id.to_owned();
        let (job, _) = crate::sandbox::job_for(&call.name, &call.arguments);
        let docker = self.chat.docker_ready.load(Ordering::Acquire);
        let wake = ctx.clone();
        self.log(format!("Running {} in {} (allowed to {})", call.name, if docker { "a Docker container" } else { "the Python sandbox" }, allow.describe()));
        thread::spawn(move || {
            let _ = sender.send(crate::sandbox::run_job(docker, &python, &root, &chat_id, &job, allow));
            wake.request_repaint();
        });
        ToolWait::Running { call, receiver }
    }

    /// `server_stats`: one look at this computer, off the UI thread.
    fn run_server_stats(&mut self, ctx: &egui::Context, call: ToolCall) -> ToolWait {
        let (sender, receiver) = mpsc::channel();
        let arguments = call.arguments.clone();
        let idrac = self.idrac_config();
        let balancer = self.balancer_status();
        let wake = ctx.clone();
        thread::spawn(move || {
            let _ = sender.send(Ok(crate::server::run_stats_tool(&arguments, &idrac, &balancer)));
            wake.request_repaint();
        });
        ToolWait::Running { call, receiver }
    }

    /// Runs the tools Stratagem asked for, one at a time, then asks it to go on.
    pub(crate) fn process_tools(&mut self, ctx: &egui::Context) {
        loop {
            let Some(run) = self.chat.tool_run.as_mut() else { return };
            let chat_id = run.chat_id.clone();
            match run.waiting.take() {
                Some(ToolWait::Asking { call, server }) => {
                    run.waiting = Some(ToolWait::Asking { call, server });
                    return;
                }
                Some(ToolWait::AskingCode { call, needs }) => {
                    run.waiting = Some(ToolWait::AskingCode { call, needs });
                    return;
                }
                Some(ToolWait::AskingServerJob { call, job }) => {
                    run.waiting = Some(ToolWait::AskingServerJob { call, job });
                    return;
                }
                Some(ToolWait::Running { call, receiver }) => match receiver.try_recv() {
                    Ok(result) => {
                        let text = result.unwrap_or_else(|error| format!("Error: {error}"));
                        self.add_tool_result(&chat_id, &call, text);
                        continue;
                    }
                    Err(mpsc::TryRecvError::Empty) => {
                        run.waiting = Some(ToolWait::Running { call, receiver });
                        return;
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.add_tool_result(&chat_id, &call, "Error: the tool stopped unexpectedly.".to_owned());
                        continue;
                    }
                },
                None => {}
            }
            let Some(call) = run.queue.pop_front() else {
                self.chat.tool_run = None;
                if self.chat.tool_rounds >= MAX_TOOL_ROUNDS {
                    if let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == chat_id) {
                        let mut note = ChatMessage::assistant(format!("(Stopped after {MAX_TOOL_ROUNDS} tool steps in a row. Send a message to go on.)"));
                        note.error = true;
                        chat.messages.push(note);
                    }
                    self.save_chat(&chat_id);
                } else {
                    self.request_reply(ctx, &chat_id);
                }
                return;
            };
            if call.name == "remember" {
                let text = self.remember(&chat_id, &call);
                self.add_tool_result(&chat_id, &call, text);
                continue;
            }
            let mut catalog = tools::catalog(&self.settings.mcp_servers);
            if self.settings.sandbox_permission != Permission::Deny {
                catalog.push(crate::sandbox::spec(self.settings.sandbox_permission));
                if self.chat.docker_ready.load(Ordering::Acquire) {
                    catalog.push(crate::sandbox::shell_spec(self.settings.sandbox_permission));
                }
            }
            if self.settings.chat_memory_search {
                catalog.push(crate::recall::spec());
                if call.name == crate::recall::TOOL_NAME {
                    let text = self.search_memory(&chat_id, &call);
                    self.add_tool_result(&chat_id, &call, text);
                    continue;
                }
            }
            if let Some((server, permission)) = crate::gnb_studio::test_server(&self.settings.mcp_servers) {
                catalog.push(crate::gnb_studio::test_spec(&server, permission));
            }
            if self.settings.server_stats {
                catalog.push(crate::server::stats_spec());
            }
            if self.settings.server_jobs {
                catalog.push(crate::server_jobs::job_spec());
            }
            if let Some(text) = tools::run_builtin(&call.name, &call.arguments, &catalog) {
                self.add_tool_result(&chat_id, &call, text);
                continue;
            }
            let Some(spec) = catalog.iter().find(|tool| tool.name == call.name) else {
                let text = format!("Error: there's no tool called {} that you can use. Use find_tools to look for one.", call.name);
                self.add_tool_result(&chat_id, &call, text);
                continue;
            };
            if spec.source == Source::Sandbox {
                let (_, needs) = crate::sandbox::job_for(&call.name, &call.arguments);
                // Writing files or going online always asks, whatever the permission.
                let wait = if spec.permission == Permission::Allow && !needs.any() {
                    self.run_sandbox(ctx, call, &chat_id, needs)
                } else {
                    ToolWait::AskingCode { call, needs }
                };
                if let Some(run) = self.chat.tool_run.as_mut() {
                    run.waiting = Some(wait);
                }
                continue;
            }
            if spec.source == Source::Server {
                // Only reads, so it runs without asking. Off the UI thread: it takes a moment.
                let wait = self.run_server_stats(ctx, call);
                if let Some(run) = self.chat.tool_run.as_mut() {
                    run.waiting = Some(wait);
                }
                continue;
            }
            if spec.source == Source::ServerJob {
                // Always asks, whatever any setting says. A broken call goes back to Stratagem.
                match crate::server_jobs::parse(&call.arguments) {
                    Ok(job) => {
                        self.chat.server_job_confirmed = false;
                        if let Some(run) = self.chat.tool_run.as_mut() {
                            run.waiting = Some(ToolWait::AskingServerJob { call, job });
                        }
                    }
                    Err(error) => self.add_tool_result(&chat_id, &call, format!("Error: {error}")),
                }
                continue;
            }
            let Source::Mcp { server } = spec.source.clone() else { continue };
            let wait = match spec.permission {
                Permission::Allow => self.run_mcp_tool(ctx, call, &server),
                Permission::Ask => ToolWait::Asking { call, server },
                Permission::Deny => {
                    self.add_tool_result(&chat_id, &call, "Error: the user doesn't allow this tool.".to_owned());
                    continue;
                }
            };
            if let Some(run) = self.chat.tool_run.as_mut() {
                run.waiting = Some(wait);
            }
        }
    }

    /// The user's answer to "Stratagem wants to use a tool".
    fn answer_tool_request(&mut self, ctx: &egui::Context, answer: ToolAnswer) {
        let Some(run) = self.chat.tool_run.as_mut() else { return };
        let chat_id = run.chat_id.clone();
        let waiting = run.waiting.take();
        if let Some(ToolWait::AskingServerJob { call, job }) = waiting {
            if answer == ToolAnswer::No {
                self.add_tool_result(&chat_id, &call, crate::server_jobs::SAID_NO.to_owned());
                return;
            }
            let (sender, receiver) = mpsc::channel();
            let idrac = self.idrac_config();
            let wake = ctx.clone();
            self.log(format!("Server job allowed by the user: {}", job.title()));
            thread::spawn(move || {
                let _ = sender.send(Ok(crate::server_jobs::run_job(&job, &idrac)));
                wake.request_repaint();
            });
            if let Some(run) = self.chat.tool_run.as_mut() {
                run.waiting = Some(ToolWait::Running { call, receiver });
            }
            return;
        }
        if let Some(ToolWait::AskingCode { call, needs }) = waiting {
            match answer {
                ToolAnswer::No => self.add_tool_result(&chat_id, &call, "The user said no to running this code.".to_owned()),
                ToolAnswer::Once | ToolAnswer::Always => {
                    if answer == ToolAnswer::Always && !needs.any() {
                        self.settings.sandbox_permission = Permission::Allow;
                        self.save_settings();
                    }
                    let wait = self.run_sandbox(ctx, call, &chat_id, needs);
                    if let Some(run) = self.chat.tool_run.as_mut() {
                        run.waiting = Some(wait);
                    }
                }
            }
            return;
        }
        let Some(ToolWait::Asking { call, server }) = waiting else { return };
        match answer {
            ToolAnswer::No => self.add_tool_result(&chat_id, &call, "The user said no to using this tool.".to_owned()),
            ToolAnswer::Once | ToolAnswer::Always => {
                if answer == ToolAnswer::Always {
                    // test_game follows Studio's playtest tool.
                    let name = if call.name == crate::gnb_studio::TEST_TOOL { "playtest" } else { call.name.as_str() };
                    if let Some(tool) = self.settings.mcp_servers.iter_mut()
                        .find(|item| item.id == server)
                        .and_then(|item| item.tools.iter_mut().find(|tool| tool.name == name))
                    {
                        tool.permission = Some(Permission::Allow);
                    }
                    self.save_settings();
                }
                let wait = self.run_mcp_tool(ctx, call, &server);
                if let Some(run) = self.chat.tool_run.as_mut() {
                    run.waiting = Some(wait);
                }
            }
        }
    }

    /// The card that asks before an MCP tool set to "Ask me each time" runs.
    fn tool_request_card(&mut self, ui: &mut egui::Ui) {
        if self.chat.current.as_deref() != self.chat.tool_run.as_ref().map(|run| run.chat_id.as_str()) {
            return;
        }
        if let Some(ToolWait::AskingServerJob { job, .. }) = self.chat.tool_run.as_ref().and_then(|run| run.waiting.as_ref()) {
            let job = job.clone();
            let idrac = self.idrac_config().is_set_up() && crate::server_jobs::reset_type(&job).is_some();
            let mut answer = None;
            egui::Frame::NONE
                .fill(CARD)
                .stroke(Stroke::new(1.0, AMBER))
                .corner_radius(12.0)
                .inner_margin(egui::Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    ui.label(RichText::new(job.title()).strong().color(TEXT));
                    ui.label(RichText::new(job.effect(idrac)).size(12.0).color(AMBER));
                    let second = job.needs_second_confirm();
                    if second {
                        ui.checkbox(&mut self.chat.server_job_confirmed, job.confirm_words());
                    }
                    ui.horizontal(|ui| {
                        let ready = !second || self.chat.server_job_confirmed;
                        if ui.add_enabled(ready, egui::Button::new("Allow once")).clicked() {
                            answer = Some(ToolAnswer::Once);
                        }
                        if ui.button("Don't allow").clicked() {
                            answer = Some(ToolAnswer::No);
                        }
                    });
                    ui.label(RichText::new("Server jobs always ask. There's no Always allow for them.").size(11.0).color(MUTED));
                });
            ui.add_space(6.0);
            if let Some(answer) = answer {
                let ctx = ui.ctx().clone();
                self.answer_tool_request(&ctx, answer);
            }
            return;
        }
        if let Some(ToolWait::AskingCode { call, needs }) = self.chat.tool_run.as_ref().and_then(|run| run.waiting.as_ref()) {
            let needs = *needs;
            let shell = call.name == crate::sandbox::SHELL_TOOL_NAME;
            let (job, _) = crate::sandbox::job_for(&call.name, &call.arguments);
            let code = match job { crate::sandbox::Job::Python(text) | crate::sandbox::Job::Shell(text) => text };
            let docker = self.chat.docker_ready.load(Ordering::Acquire);
            let mut answer = None;
            egui::Frame::NONE
                .fill(CARD)
                .stroke(Stroke::new(1.0, AMBER))
                .corner_radius(12.0)
                .inner_margin(egui::Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    let title = if shell { "Stratagem wants to run this shell command" } else { "Stratagem wants to run this Python code" };
                    ui.label(RichText::new(title).strong().color(TEXT));
                    egui::ScrollArea::vertical().max_height(160.0).id_salt("sandbox-code").show(ui, |ui| {
                        ui.label(RichText::new(&code).size(12.0).monospace().color(MUTED));
                    });
                    let allowed = if needs.any() { format!("If you run it, it may also {}.", needs.describe()) } else { "It can only work things out and print.".to_owned() };
                    let place = if docker { "a locked Docker container with only this chat's folder" } else { "a locked-down folder for this chat" };
                    let line = format!("It runs in {place}, for up to {} seconds. {allowed}", crate::sandbox::TIMEOUT.as_secs());
                    ui.label(RichText::new(line).size(12.0).color(if needs.any() { AMBER } else { MUTED }));
                    ui.horizontal(|ui| {
                        if ui.button("Run once").clicked() { answer = Some(ToolAnswer::Once); }
                        if !needs.any() && ui.button("Always allow").on_hover_text("Code that only works things out runs without asking. Writing files or going online still asks.").clicked() {
                            answer = Some(ToolAnswer::Always);
                        }
                        if ui.button("Don't run").clicked() { answer = Some(ToolAnswer::No); }
                    });
                });
            ui.add_space(6.0);
            if let Some(answer) = answer {
                let ctx = ui.ctx().clone();
                self.answer_tool_request(&ctx, answer);
            }
            return;
        }
        let Some(ToolWait::Asking { call, server }) = self.chat.tool_run.as_ref().and_then(|run| run.waiting.as_ref()) else { return };
        let arguments = crate::mcp::shorten(&call.arguments.to_string(), 300);
        let title = format!("Stratagem wants to use {} from {server}", call.name);
        let always_asks = self.settings.mcp_servers.iter().any(|item| item.id == *server && crate::gnb_studio::always_asks(item, &call.name));
        let mut answer = None;
        egui::Frame::NONE
            .fill(CARD)
            .stroke(Stroke::new(1.0, AMBER))
            .corner_radius(12.0)
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.label(RichText::new(title).strong().color(TEXT));
                ui.label(RichText::new(format!("With: {arguments}")).size(12.0).monospace().color(MUTED));
                ui.horizontal(|ui| {
                    if ui.button("Allow once").clicked() { answer = Some(ToolAnswer::Once); }
                    if !always_asks && ui.button("Always allow").on_hover_text("Changes this tool to Always allow in Settings > Tools (MCP)").clicked() { answer = Some(ToolAnswer::Always); }
                    if ui.button("Don't allow").clicked() { answer = Some(ToolAnswer::No); }
                });
                if always_asks {
                    ui.label(RichText::new("Saving can write over a game file on this PC, so it always asks.").size(11.0).color(MUTED));
                }
            });
        ui.add_space(6.0);
        if let Some(answer) = answer {
            let ctx = ui.ctx().clone();
            self.answer_tool_request(&ctx, answer);
        }
    }

    /// Moves streamed text from the background thread into the chat.
    pub(crate) fn poll_stream(&mut self) {
        let Some(stream) = &self.chat.stream else { return };
        let chat_id = stream.chat_id.clone();
        let mut ended: Option<Option<String>> = None;
        let mut text = String::new();
        let mut asked: Vec<ToolCall> = Vec::new();
        loop {
            match stream.receiver.try_recv() {
                Ok(StreamEvent::Delta(delta)) => text.push_str(&delta),
                Ok(StreamEvent::ToolCalls(calls)) => asked.extend(calls),
                Ok(StreamEvent::Done) => {
                    ended = Some(None);
                    break;
                }
                Ok(StreamEvent::Error(error)) => {
                    ended = Some(Some(error));
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    ended = Some(Some("The connection to the model closed unexpectedly.".to_owned()));
                    break;
                }
            }
        }
        if (!text.is_empty() || !asked.is_empty())
            && let Some(last) = self.chat.chats.iter_mut()
                .find(|chat| chat.id == chat_id)
                .and_then(|chat| chat.messages.last_mut())
            {
                last.text.push_str(&text);
                last.tool_calls.extend(asked);
            }
        if let Some(error) = ended {
            self.chat.stream = None;
            let failed = error.is_some();
            self.finish_reply(&chat_id, error);
            if !failed {
                self.begin_tools(&chat_id);
            }
        }
    }

    pub(crate) fn chat_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.image((self.icon_texture.id(), Vec2::splat(36.0)));
            ui.vertical(|ui| {
                ui.label(RichText::new("STRATAGEM").size(16.0).strong().color(TEXT));
                ui.label(RichText::new("YOUR OWN AI").size(9.0).strong().color(ACCENT));
            });
        });
        ui.add_space(14.0);
        if ui.add_sized([ui.available_width(), 38.0], egui::Button::new(RichText::new("+  New chat").size(14.0).strong()).fill(CARD)).clicked() {
            self.new_chat();
        }
        ui.add_space(12.0);
        ui.label(RichText::new("CHATS").size(10.0).strong().color(MUTED));
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            let clear_width = if self.chat.search.is_empty() { 0.0 } else { 24.0 };
            ui.add_sized(
                [ui.available_width() - clear_width, 28.0],
                egui::TextEdit::singleline(&mut self.chat.search).hint_text("Search chats"),
            );
            if !self.chat.search.is_empty()
                && ui.add(egui::Button::new(RichText::new("x").size(12.0).color(MUTED)).frame(false)).on_hover_text("Clear search").clicked()
            {
                self.chat.search.clear();
            }
        });
        ui.add_space(6.0);

        let footer_height = 92.0;
        let list_height = (ui.available_height() - footer_height).max(80.0);
        let words = crate::chat_list::query_words(&self.chat.search);
        let mut action = None;
        let state = &mut self.chat;
        egui::ScrollArea::vertical().max_height(list_height).auto_shrink([false, false]).show(ui, |ui| {
            if state.chats.is_empty() {
                ui.label(RichText::new("Your chats will show up here.").size(12.0).color(MUTED));
            }
            let mut shown = 0;
            // Fixed once, so a long name can't push the "..." button off the edge.
            let row_width = ui.available_width();
            for chat in &state.chats {
                if !crate::chat_list::matches(chat, &words) {
                    continue;
                }
                shown += 1;
                if state.renaming.as_deref() == Some(chat.id.as_str()) {
                    let response = ui.add_sized(
                        [row_width, 30.0],
                        egui::TextEdit::singleline(&mut state.rename_draft).hint_text("Chat name").char_limit(crate::chat_list::MAX_TITLE_CHARS),
                    );
                    if state.rename_focus {
                        response.request_focus();
                        state.rename_focus = false;
                    }
                    if ui.input(|input| input.key_pressed(egui::Key::Escape)) {
                        action = Some(RowAction::CancelRename);
                    } else if response.lost_focus() {
                        action = Some(RowAction::FinishRename);
                    }
                    continue;
                }
                let selected = state.current.as_deref() == Some(chat.id.as_str());
                ui.horizontal(|ui| {
                    let width = row_width - 30.0;
                    let button = egui::Button::new(RichText::new(&chat.title).size(13.0).color(if selected { TEXT } else { Color32::from_rgb(200, 205, 212) }))
                        .fill(if selected { Color32::from_rgb(43, 36, 26) } else { Color32::TRANSPARENT })
                        .stroke(Stroke::NONE)
                        .truncate()
                        .right_text("");
                    let response = ui.add_sized([width, 30.0], button).on_hover_text(format!("{}\nDouble-click to rename. Right-click for more.", chat.title));
                    if response.double_clicked() {
                        action = Some(RowAction::Rename(chat.id.clone()));
                    } else if response.clicked() {
                        action = Some(RowAction::Open(chat.id.clone()));
                    }
                    response.context_menu(|ui| row_menu(ui, &chat.id, &mut action));
                    let dots = egui::Button::new(RichText::new("...").size(12.0).color(MUTED)).frame(false);
                    egui::containers::menu::MenuButton::from_button(dots)
                        .ui(ui, |ui| row_menu(ui, &chat.id, &mut action))
                        .0
                        .on_hover_text("Rename, save as a file or delete");
                });
                if let Some(piece) = crate::chat_list::snippet(chat, &words) {
                    let label = egui::Label::new(RichText::new(piece).size(11.0).color(MUTED)).truncate().sense(egui::Sense::click());
                    if ui.add(label).clicked() {
                        action = Some(RowAction::Open(chat.id.clone()));
                    }
                    ui.add_space(2.0);
                }
            }
            if shown == 0 && !state.chats.is_empty() {
                ui.label(RichText::new(format!("No chats match \"{}\".", state.search.trim())).size(12.0).color(MUTED));
            }
        });
        match action {
            Some(RowAction::Open(id)) => {
                self.chat.current = Some(id);
                self.chat.notice.clear();
            }
            Some(RowAction::Rename(id)) => {
                self.chat.rename_draft = self.chat.chats.iter().find(|chat| chat.id == id).map(|chat| chat.title.clone()).unwrap_or_default();
                self.chat.renaming = Some(id);
                self.chat.rename_focus = true;
            }
            Some(RowAction::FinishRename) => self.finish_rename(),
            Some(RowAction::CancelRename) => self.chat.renaming = None,
            Some(RowAction::SaveAsFile(id)) => self.save_chat_as_file(&id),
            Some(RowAction::Delete(id)) => self.chat.confirm_delete = Some(id),
            None => {}
        }

        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.add_space(2.0);
            if ui.add_sized([ui.available_width(), 36.0], egui::Button::new(RichText::new("Settings").size(14.0).strong()).fill(CARD)).clicked() {
                self.page = Page::Settings;
            }
            ui.add_space(4.0);
            let online = self.chat.server_online.load(Ordering::Acquire);
            ui.horizontal(|ui| {
                status_dot(ui, if online { GREEN } else { RED });
                ui.label(RichText::new(if online { "Model ready" } else { "Model offline" }).size(12.0).color(MUTED));
            });
            ui.separator();
        });
    }

    /// Keeps the name typed in the chat list (an empty name keeps the old one).
    fn finish_rename(&mut self) {
        let Some(id) = self.chat.renaming.take() else { return };
        let Some(title) = crate::chat_list::clean_title(&self.chat.rename_draft) else { return };
        let Some(chat) = self.chat.chats.iter_mut().find(|chat| chat.id == id) else { return };
        if chat.title != title {
            chat.title = title;
            self.save_chat(&id);
        }
    }

    /// Saves one chat as a Markdown or text file the user picks.
    fn save_chat_as_file(&mut self, id: &str) {
        use crate::chat_list::{export, file_name, FileKind};
        let Some(chat) = self.chat.chats.iter().find(|chat| chat.id == id) else { return };
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save chat as a file")
            .set_file_name(file_name(&chat.title, FileKind::Markdown))
            .add_filter("Markdown", &["md"])
            .add_filter("Plain text", &["txt"]);
        if let Some(folder) = dirs::document_dir() {
            dialog = dialog.set_directory(folder);
        }
        let Some(path) = dialog.save_file() else { return };
        let kind = FileKind::from_path(&path);
        let path = if path.extension().is_none() { path.with_extension(kind.extension()) } else { path };
        self.chat.notice = match fs::write(&path, export(chat, kind)) {
            Ok(()) => format!("Saved \"{}\" to {}", chat.title, path.display()),
            Err(error) => format!("Could not save the chat: {error}"),
        };
    }

    fn delete_dialog(&mut self, ctx: &egui::Context) {
        let Some(id) = self.chat.confirm_delete.clone() else { return };
        let title = self.chat.chats.iter().find(|chat| chat.id == id).map(|chat| chat.title.clone()).unwrap_or_default();
        let mut close = false;
        egui::Window::new("Delete chat?")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(format!("\"{title}\" will be removed from this computer."));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.add(egui::Button::new("Delete").fill(Color32::from_rgb(110, 44, 48))).clicked() {
                        self.delete_chat(&id);
                        close = true;
                    }
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                });
            });
        if close {
            self.chat.confirm_delete = None;
        }
    }

    pub(crate) fn chat_page(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if let Some(text) = self.chat.demo_send.take() {
            self.chat.composer = text;
            self.send_message(&ctx);
        }
        self.delete_dialog(&ctx);
        let online = self.chat.server_online.load(Ordering::Acquire);
        let current = self.current_chat_index();

        egui::Panel::top("chat-header")
            .frame(egui::Frame::NONE.fill(BG).inner_margin(egui::Margin::symmetric(22, 12)))
            .show_separator_line(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let title = current.map(|index| self.chat.chats[index].title.clone()).unwrap_or_else(|| "New chat".to_owned());
                    ui.label(RichText::new(title).size(17.0).strong().color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(index) = current {
                            let count = self.chat.chats[index].memory.len();
                            let label = if count == 0 { "Notes".to_owned() } else { format!("Notes ({count})") };
                            if ui.button(label).on_hover_text("What Stratagem remembers in this chat").clicked() {
                                self.chat.show_notes = !self.chat.show_notes;
                            }
                        }
                        if online {
                            let (label, hover) = match &self.model_watch.started {
                                Some((folder, saved)) => (
                                    format!("Stratagem {} · running on this PC", crate::model_watch::label(folder)),
                                    format!("{}\nThis copy was saved by training {}.", folder.display(), crate::model_watch::ago(*saved, std::time::SystemTime::now())),
                                ),
                                None => ("Stratagem · running on this PC".to_owned(), "Stratagem's model is answering on this PC.".to_owned()),
                            };
                            ui.label(RichText::new(label).size(12.0).color(GREEN)).on_hover_text(hover);
                        } else {
                            if ui.button("Start model").clicked() {
                                if self.start_native_model() {
                                    self.chat.notice = "Starting Stratagem's model. It can take a few seconds to load.".to_owned();
                                } else {
                                    self.chat.notice = "The model couldn't start. Check the folders in Settings > Model (details are in Settings > Activity).".to_owned();
                                }
                                self.chat.last_probe = Instant::now() - Duration::from_secs(10);
                            }
                            ui.label(RichText::new("Model offline").size(12.0).color(RED));
                        }
                    });
                });
            });

        let newer = self.model_watch.newer.clone().filter(|_| online);
        if let Some((folder, saved)) = newer {
            let mut choice = None;
            egui::Panel::top("model-update")
                .frame(egui::Frame::NONE.fill(CARD).inner_margin(egui::Margin::symmetric(22, 8)))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let what = crate::model_watch::label(&folder);
                        let text = format!("Training saved a newer {what} {}. Switch to it?", crate::model_watch::ago(saved, std::time::SystemTime::now()));
                        ui.label(RichText::new(text).size(12.5).color(TEXT));
                        let busy = self.streaming();
                        if ui.add_enabled(!busy, egui::Button::new("Switch now")).on_disabled_hover_text("Wait for the answer to finish").clicked() {
                            choice = Some(true);
                        }
                        if ui.button("Not now").clicked() {
                            choice = Some(false);
                        }
                    });
                });
            match choice {
                Some(true) => self.switch_to_newer_model(),
                Some(false) => {
                    self.model_watch.dismissed = Some(saved);
                    self.model_watch.newer = None;
                }
                None => {}
            }
        }
        self.update_banner(ui);

        egui::Panel::bottom("chat-composer")
            .frame(egui::Frame::NONE.fill(BG).inner_margin(egui::Margin { left: 22, right: 22, top: 8, bottom: 14 }))
            .show_separator_line(false)
            .show(ui, |ui| self.composer(ui));

        if let Some(index) = current.filter(|_| self.chat.show_notes) {
            egui::Panel::top("chat-notes")
                .frame(egui::Frame::NONE.fill(CARD).inner_margin(egui::Margin::symmetric(22, 10)))
                .show(ui, |ui| self.notes_panel(ui, index));
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG).inner_margin(egui::Margin::symmetric(22, 10)))
            .show(ui, |ui| {
                let Some(index) = current.filter(|index| !self.chat.chats[*index].messages.is_empty()) else {
                    Self::welcome(ui, online);
                    return;
                };
                let streaming_here = self.chat.stream.as_ref().is_some_and(|stream| stream.chat_id == self.chat.chats[index].id);
                let busy = self.streaming();
                let mut action = None;
                let mut note_action = None;
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let full = ui.available_width();
                        let width = full.min(820.0);
                        let pad = ((full - width) / 2.0).max(0.0);
                        let messages = &self.chat.chats[index].messages;
                        let count = messages.len();
                        let compacted = self.chat.compacted_from.get(&self.chat.chats[index].id).copied();
                        let answer_start = crate::chat::last_answer_start(messages);
                        let last_user = crate::chat::last_user_message(messages);
                        for (position, message) in messages.iter().enumerate() {
                            if compacted == Some(position) {
                                ui.horizontal(|ui| {
                                    ui.add_space(pad);
                                    ui.label(RichText::new("Auto compact: Stratagem now sees a short summary of the messages above, plus its notes for this chat.").size(11.0).italics().color(MUTED));
                                });
                                ui.add_space(10.0);
                            }
                            ui.horizontal(|ui| {
                                ui.add_space(pad);
                                ui.vertical(|ui| {
                                    ui.set_width(width);
                                    let typing = streaming_here && position + 1 == count;
                                    let can_retry = !busy && answer_start.is_some() && position + 1 == count && message.role == "assistant";
                                    let can_edit = !busy && last_user == Some(position);
                                    let rated = self.chat.ratings.find(&self.chat.chats[index], position).map(|rating| rating.liked);
                                    if let Some(pressed) = Self::message(ui, message, typing, can_retry, can_edit, rated) {
                                        action = Some((position, pressed));
                                    }
                                    let noting = self.chat.rating_note.as_ref().is_some_and(|(chat, at, _)| *chat == self.chat.chats[index].id && *at == position);
                                    if noting {
                                        note_action = Self::rating_note_box(ui, &mut self.chat.rating_note);
                                    }
                                });
                            });
                            ui.add_space(14.0);
                        }
                    });
                let chat_id = self.chat.chats[index].id.clone();
                match action {
                    Some((_, MessageAction::Copy(text))) => ui.ctx().copy_text(text),
                    Some((_, MessageAction::TryAgain)) => self.try_again(&ctx),
                    Some((_, MessageAction::Edit)) => self.edit_last(),
                    Some((position, MessageAction::Rate(liked))) => self.rate_answer(&chat_id, position, liked),
                    None => {}
                }
                match note_action {
                    Some(true) => self.save_rating_note(),
                    Some(false) => self.chat.rating_note = None,
                    None => {}
                }
            });
    }

    /// The chat's notes: what Stratagem saved with `remember`, or the user added.
    fn notes_panel(&mut self, ui: &mut egui::Ui, index: usize) {
        ui.label(RichText::new("Notes for this chat").strong().color(TEXT));
        ui.label(RichText::new("Stratagem reads these with every message, so it keeps them even after older messages are summarized. It can add notes itself when you ask it to remember something.").size(11.0).color(MUTED));
        let mut remove = None;
        for (position, note) in self.chat.chats[index].memory.iter().enumerate() {
            ui.horizontal(|ui| {
                if ui.small_button("x").on_hover_text("Forget this note").clicked() {
                    remove = Some(position);
                }
                ui.label(RichText::new(note).size(13.0).color(TEXT));
            });
        }
        let mut add = false;
        ui.horizontal(|ui| {
            let response = ui.add(egui::TextEdit::singleline(&mut self.chat.note_draft).hint_text("Add a note, like: My game is called Ball Bearing Bash").desired_width(420.0));
            add = ui.button("Add").clicked() || (response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter)));
        });
        let id = self.chat.chats[index].id.clone();
        let mut changed = false;
        if let Some(position) = remove {
            self.chat.chats[index].memory.remove(position);
            changed = true;
        }
        if add {
            if let Some(note) = tools::clean_note(&self.chat.note_draft) {
                let memory = &mut self.chat.chats[index].memory;
                if !memory.contains(&note) {
                    memory.push(note);
                    while memory.len() > tools::MAX_NOTES {
                        memory.remove(0);
                    }
                }
                changed = true;
            }
            self.chat.note_draft.clear();
        }
        if changed {
            self.save_chat(&id);
        }
    }

    fn welcome(ui: &mut egui::Ui, online: bool) {
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.28).max(20.0));
            ui.label(RichText::new("What should we make today?").size(28.0).strong().color(TEXT));
            ui.add_space(8.0);
            ui.label(RichText::new("Stratagem runs on this PC. Your chats are saved here and never sent anywhere else.").size(13.0).color(MUTED));
            ui.add_space(4.0);
            if !online {
                ui.label(RichText::new("The model is offline. Press Start model at the top right, or set it up in Settings > Model.").size(12.0).color(AMBER));
            }
            ui.add_space(6.0);
            ui.label(RichText::new("You can add pictures and files with Attach, or drop them onto this window.").size(12.0).color(MUTED));
        });
    }

    /// The small box under a disliked answer: what was wrong (optional).
    /// Returns Some(true) to save the note, Some(false) to close without one.
    fn rating_note_box(ui: &mut egui::Ui, note: &mut Option<(String, usize, String)>) -> Option<bool> {
        let (_, _, draft) = note.as_mut()?;
        let mut choice = None;
        ui.horizontal(|ui| {
            let response = ui.add(
                egui::TextEdit::singleline(draft)
                    .hint_text("What was wrong? (optional, stays on this PC)")
                    .char_limit(crate::ratings::NOTE_CHARS)
                    .desired_width(380.0),
            );
            if ui.small_button("Save").clicked() || (response.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter))) {
                choice = Some(true);
            }
            if ui.small_button("Skip").clicked() {
                choice = Some(false);
            }
        });
        choice
    }

    /// Like and Dislike under an answer. The chosen one is lit up.
    fn rating_buttons(ui: &mut egui::Ui, rated: Option<bool>, action: &mut Option<MessageAction>) {
        for (liked, label, done, hover) in [
            (true, "Like", "Liked", "A good answer: training practises on answers you like"),
            (false, "Dislike", "Disliked", "A bad answer: training learns to avoid answers like this"),
        ] {
            let chosen = rated == Some(liked);
            let color = if !chosen { MUTED } else if liked { GREEN } else { AMBER };
            let text = RichText::new(if chosen { done } else { label }).size(11.0).color(color);
            let hover = if chosen { "Press again to take it back" } else { hover };
            if ui.add(egui::Button::new(text).frame(false)).on_hover_text(hover).clicked() {
                *action = Some(MessageAction::Rate(liked));
            }
        }
    }

    /// Draws one message. Returns what a button under it asked for: Copy, Like
    /// and Dislike on answers, Try again on the last answer, Edit on the
    /// user's last message.
    fn message(ui: &mut egui::Ui, message: &ChatMessage, typing: bool, can_retry: bool, can_edit: bool, rated: Option<bool>) -> Option<MessageAction> {
        let mut action = None;
        if message.role == "user" {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                // Size the bubble to its text, up to most of the column.
                let max = ui.available_width() * 0.78;
                let text_width = ui
                    .painter()
                    .layout(message.text.clone(), egui::FontId::proportional(14.5), TEXT, max)
                    .size()
                    .x;
                let width = if message.attachments.is_empty() { text_width } else { text_width.max(max.min(320.0)) };
                egui::Frame::NONE
                    .fill(USER_BUBBLE)
                    .corner_radius(14.0)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.set_width(width.ceil() + 1.0);
                        ui.vertical(|ui| {
                            Self::attachment_chips(ui, &message.attachments, None);
                            if !message.text.is_empty() {
                                ui.add(egui::Label::new(RichText::new(&message.text).size(14.5).color(TEXT)).wrap().selectable(true));
                            }
                        });
                    });
            });
            if can_edit {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                    let edit = egui::Button::new(RichText::new("Edit").size(11.0).color(MUTED)).frame(false);
                    if ui.add(edit).on_hover_text("Put this message back in the message box to change and resend it").clicked() {
                        action = Some(MessageAction::Edit);
                    }
                });
            }
        } else if message.role == "tool" {
            let result = crate::mcp::shorten(&message.text.split_whitespace().collect::<Vec<_>>().join(" "), 160);
            ui.label(RichText::new(format!("Tool {} answered: {result}", message.tool_name)).size(12.0).color(MUTED));
        } else {
            ui.horizontal(|ui| {
                ui.label(RichText::new("STRATAGEM").size(10.0).strong().color(ACCENT));
                if !message.looked_up.is_empty() {
                    let names = message.looked_up.join(", ");
                    ui.label(RichText::new(format!("· looked in {}", crate::mcp::shorten(&names, 90))).size(10.5).color(MUTED))
                        .on_hover_text(format!("Before answering, Stratagem looked these up on this PC:\n{}", message.looked_up.join("\n")));
                }
            });
            for call in &message.tool_calls {
                let arguments = crate::mcp::shorten(&call.arguments.to_string(), 160);
                ui.label(RichText::new(format!("Uses {} {arguments}", call.name)).size(12.0).monospace().color(MUTED));
            }
            if message.text.is_empty() && !message.tool_calls.is_empty() && !message.error {
                // Only tool calls, already shown above.
            } else if message.error {
                ui.add(egui::Label::new(RichText::new(&message.text).size(14.0).color(AMBER)).wrap());
                if can_retry && ui.add(egui::Button::new(RichText::new("Try again").size(11.0).color(MUTED)).frame(false)).clicked() {
                    action = Some(MessageAction::TryAgain);
                }
            } else if message.text.is_empty() && typing {
                ui.label(RichText::new("Thinking…").size(14.0).italics().color(MUTED));
            } else {
                action = Self::markdown(ui, &message.text).map(MessageAction::Copy);
                if typing {
                    ui.label(RichText::new("Writing…").size(11.0).italics().color(MUTED));
                } else {
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(RichText::new("Copy").size(11.0).color(MUTED)).frame(false)).clicked() {
                            action = Some(MessageAction::Copy(message.text.clone()));
                        }
                        let retry = egui::Button::new(RichText::new("Try again").size(11.0).color(MUTED)).frame(false);
                        if can_retry && ui.add(retry).on_hover_text("Ask Stratagem for a new answer to your last message").clicked() {
                            action = Some(MessageAction::TryAgain);
                        }
                        Self::rating_buttons(ui, rated, &mut action);
                    });
                }
            }
        }
        // A final answer that is only tool calls gets Try again too.
        if action.is_none() && can_retry && message.role == "assistant" && message.text.is_empty() && !message.tool_calls.is_empty()
            && ui.add(egui::Button::new(RichText::new("Try again").size(11.0).color(MUTED)).frame(false)).clicked() {
                action = Some(MessageAction::TryAgain);
            }
        action
    }

    fn attachment_chips(ui: &mut egui::Ui, files: &[Attachment], mut remove: Option<&mut Option<usize>>) {
        if files.is_empty() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            for (index, file) in files.iter().enumerate() {
                egui::Frame::NONE
                    .fill(CARD)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let kind = if file.is_image { "Picture" } else { "File" };
                            ui.label(RichText::new(kind).size(10.0).strong().color(ACCENT));
                            ui.label(RichText::new(&file.name).size(12.0).color(TEXT));
                            if let Some(slot) = remove.as_deref_mut()
                                && ui.add(egui::Button::new(RichText::new("x").size(11.0).color(MUTED)).frame(false)).on_hover_text("Remove").clicked() {
                                    *slot = Some(index);
                                }
                        });
                    });
            }
        });
    }

    fn composer(&mut self, ui: &mut egui::Ui) {
        let full = ui.available_width();
        let width = full.min(820.0);
        let pad = ((full - width) / 2.0).max(0.0);
        let ctx = ui.ctx().clone();
        let composer_id = egui::Id::unique(COMPOSER_ID);
        // Enter sends; Shift+Enter makes a new line.
        let enter_pressed = ui.memory(|memory| memory.has_focus(composer_id))
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
        let mut send = enter_pressed;
        let mut stop = false;
        let mut attach = false;
        let mut remove = None;

        ui.horizontal(|ui| {
            ui.add_space(pad);
            ui.vertical(|ui| {
                ui.set_width(width);
                self.tool_request_card(ui);
                if !self.chat.notice.is_empty() {
                    ui.label(RichText::new(&self.chat.notice).size(12.0).color(AMBER));
                }
                egui::Frame::NONE
                    .fill(CARD)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(16.0)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        Self::attachment_chips(ui, &self.chat.attachments, Some(&mut remove));
                        let response = ui.add(
                            egui::TextEdit::multiline(&mut self.chat.composer)
                                .id(composer_id)
                                .hint_text("Message Stratagem…")
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .frame(egui::Frame::NONE)
                                .font(egui::FontId::proportional(15.0)),
                        );
                        if self.chat.current.is_none() && self.chat.composer.is_empty() && !response.has_focus() && self.chat.confirm_delete.is_none() {
                            response.request_focus();
                        }
                        ui.horizontal(|ui| {
                            attach = ui.button("Attach").on_hover_text("Add pictures or files (you can also drop them here)").clicked();
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if self.streaming() {
                                    stop = ui.add(egui::Button::new(RichText::new("Stop").strong()).fill(Color32::from_rgb(83, 43, 46))).clicked();
                                } else {
                                    let ready = !self.chat.composer.trim().is_empty() || !self.chat.attachments.is_empty();
                                    let button = egui::Button::new(RichText::new("Send").strong().color(if ready { Color32::BLACK } else { MUTED }))
                                        .fill(if ready { ACCENT } else { CARD });
                                    send |= ui.add_enabled(ready, button).clicked();
                                }
                            });
                        });
                    });
                ui.label(RichText::new("Enter to send · Shift+Enter for a new line · Stratagem is small and still learning, so check what it says.").size(10.5).color(MUTED));
            });
        });

        if let Some(index) = remove {
            self.chat.attachments.remove(index);
        }
        if attach {
            self.attach_from_dialog();
        }
        if stop {
            self.stop_stream();
        } else if send {
            self.send_message(&ctx);
        }
    }

    /// Draws Markdown. Returns code to copy when a code block's Copy was pressed.
    fn markdown(ui: &mut egui::Ui, text: &str) -> Option<String> {
        let mut copy = None;
        for block in parse_markdown(text) {
            match block {
                Block::Heading(level, title) => {
                    let size = match level { 1 => 22.0, 2 => 19.0, _ => 16.5 };
                    ui.add_space(4.0);
                    ui.add(egui::Label::new(Self::inline(&title, size, true)).wrap().selectable(true));
                }
                Block::Paragraph(text) => {
                    ui.add(egui::Label::new(Self::inline(&text, 14.5, false)).wrap().selectable(true));
                }
                Block::Bullet(text) => {
                    ui.horizontal_top(|ui| {
                        ui.label(RichText::new("  •").size(14.5).color(ACCENT));
                        ui.add(egui::Label::new(Self::inline(&text, 14.5, false)).wrap().selectable(true));
                    });
                }
                Block::Numbered(number, text) => {
                    ui.horizontal_top(|ui| {
                        ui.label(RichText::new(format!("  {number}.")).size(14.5).color(ACCENT));
                        ui.add(egui::Label::new(Self::inline(&text, 14.5, false)).wrap().selectable(true));
                    });
                }
                Block::Quote(text) => {
                    egui::Frame::NONE
                        .stroke(Stroke::new(1.0, BORDER))
                        .inner_margin(egui::Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.add(egui::Label::new(Self::inline(&text, 14.0, false)).wrap().selectable(true));
                        });
                }
                Block::Rule => {
                    ui.separator();
                }
                Block::Code { language, code } => {
                    egui::Frame::NONE
                        .fill(CODE_BG)
                        .stroke(Stroke::new(1.0, BORDER))
                        .corner_radius(10.0)
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(if language.is_empty() { "code" } else { &language }).size(11.0).color(MUTED));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.add(egui::Button::new(RichText::new("Copy code").size(11.0)).small()).clicked() {
                                        copy = Some(code.clone());
                                    }
                                });
                            });
                            egui::ScrollArea::horizontal().id_salt(ui.next_auto_id()).show(ui, |ui| {
                                ui.add(egui::Label::new(RichText::new(&code).monospace().size(13.0).color(Color32::from_rgb(214, 222, 235))).extend().selectable(true));
                            });
                        });
                }
            }
        }
        copy
    }

    fn inline(text: &str, size: f32, heading: bool) -> egui::text::LayoutJob {
        let mut job = egui::text::LayoutJob::default();
        let base = egui::TextFormat {
            font_id: egui::FontId::proportional(size),
            color: TEXT,
            ..Default::default()
        };
        for span in parse_inline(text) {
            let (content, format) = match span {
                Span::Plain(text) => (text, egui::TextFormat { color: if heading { Color32::WHITE } else { TEXT }, ..base.clone() }),
                Span::Bold(text) => (text, egui::TextFormat { color: Color32::WHITE, ..base.clone() }),
                Span::Italic(text) => (text, egui::TextFormat { italics: true, ..base.clone() }),
                Span::Code(text) => (text, egui::TextFormat {
                    font_id: egui::FontId::monospace(size - 1.5),
                    color: Color32::from_rgb(236, 196, 120),
                    background: CODE_BG,
                    ..base.clone()
                }),
            };
            job.append(&content, 0.0, format);
        }
        job
    }
}
