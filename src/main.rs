#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui::{self, Color32, RichText, Stroke, Vec2};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    env,
    fs::{self, OpenOptions},
    io::Write,
    net::{IpAddr, TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

mod balancer;
mod chat;
mod chat_list;
mod chat_ui;
mod gnb_studio;
mod idrac;
mod lookup;
mod mcp;
mod mcp_ui;
mod model_watch;
mod ratings;
mod recall;
mod sandbox;
mod server;
mod server_jobs;
mod server_ui;
mod share_ui;
mod tools;
mod training;
mod update_ui;
mod updates;

const APP_NAME: &str = "Project Stratagem";
const BG: Color32 = Color32::from_rgb(10, 12, 16);
const PANEL: Color32 = Color32::from_rgb(17, 20, 26);
const CARD: Color32 = Color32::from_rgb(23, 27, 34);
const BORDER: Color32 = Color32::from_rgb(42, 47, 56);
const TEXT: Color32 = Color32::from_rgb(237, 239, 242);
const MUTED: Color32 = Color32::from_rgb(143, 151, 164);
const ACCENT: Color32 = Color32::from_rgb(206, 165, 87);
const GREEN: Color32 = Color32::from_rgb(76, 198, 132);
const RED: Color32 = Color32::from_rgb(230, 98, 106);
const AMBER: Color32 = Color32::from_rgb(223, 176, 93);

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    #[serde(alias = "bridge")]
    bridge_path: String,
    #[serde(alias = "node")]
    node_path: String,
    #[serde(alias = "cloudflared")]
    cloudflared_path: String,
    token_env: String,
    #[serde(alias = "target")]
    tunnel_target: String,
    #[serde(alias = "ollama")]
    ollama_url: String,
    #[serde(default = "default_worker_url")]
    worker_url: String,
    #[serde(default = "default_optimizer_enabled")]
    prompt_optimization: bool,
    #[serde(default = "default_optimizer_model")]
    optimizer_model: String,
    #[serde(default = "default_optimization_profile")]
    optimization_profile: String,
    #[serde(default)]
    native_model_enabled: bool,
    #[serde(default = "default_native_python")]
    native_python_path: String,
    #[serde(default)]
    native_model_dir: String,
    #[serde(default)]
    native_checkpoint_dir: String,
    #[serde(default = "default_native_model_port")]
    native_model_port: u16,
    /// Chat window server. Empty means the native model on native_model_port.
    #[serde(default)]
    chat_server_url: String,
    #[serde(default = "default_chat_max_tokens")]
    chat_max_tokens: u32,
    #[serde(default = "default_chat_temperature")]
    chat_temperature: f32,
    #[serde(default)]
    chat_system_prompt: String,
    /// Let Stratagem ask to use tools in the chat (built-in ones and MCP tools).
    #[serde(default = "default_chat_tools")]
    chat_tools: bool,
    /// MCP tool servers the user trusts, with their permission choices.
    #[serde(default)]
    mcp_servers: Vec<mcp::McpServer>,
    /// May Stratagem run Python in its sandbox? Writing files or going online always asks.
    #[serde(default)]
    sandbox_permission: mcp::Permission,
    /// Let Stratagem search old chats and their files (on this PC only).
    #[serde(default = "default_chat_tools")]
    chat_memory_search: bool,
    /// Look things up (chosen folders, notes, old chats) before each answer.
    #[serde(default = "default_chat_tools")]
    lookup_enabled: bool,
    /// The folders the user chose for that. Nothing else is read.
    #[serde(default)]
    lookup_folders: Vec<String>,
    /// Let Stratagem read this computer's stats (CPU, memory, disks, sensors).
    #[serde(default = "default_chat_tools")]
    server_stats: bool,
    /// Let Stratagem ask to do server jobs (each one always asks first).
    #[serde(default = "default_chat_tools")]
    server_jobs: bool,
    /// iDRAC on a Dell PowerEdge: address, user and the certificate the user
    /// trusted. The password is kept apart (see `save_idrac_password`).
    #[serde(default)]
    idrac_address: String,
    #[serde(default)]
    idrac_user: String,
    #[serde(default)]
    idrac_fingerprint: String,
    /// Start Stratagem's model when the app opens.
    #[serde(default = "default_chat_tools")]
    native_model_autostart: bool,
    /// The load balancer's switch and the user's limits (off by default).
    #[serde(default)]
    balancer: balancer::BalancerSettings,
    /// Letting other apps (roleplay front ends, sites) use the model (off by default).
    #[serde(default)]
    share: share_ui::ShareSettings,
    /// Look for a newer version of the app when it opens (it still asks
    /// before downloading or installing anything).
    #[serde(default = "default_chat_tools")]
    check_updates_on_start: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            bridge_path: default_bridge_path(),
            node_path: find_executable("node"),
            cloudflared_path: find_executable("cloudflared"),
            token_env: "BRIDGE_TOKEN".to_owned(),
            tunnel_target: "http://127.0.0.1:11435".to_owned(),
            ollama_url: "http://127.0.0.1:11434".to_owned(),
            worker_url: default_worker_url(),
            prompt_optimization: true,
            optimizer_model: default_optimizer_model(),
            optimization_profile: default_optimization_profile(),
            native_model_enabled: false,
            native_python_path: default_native_python(),
            native_model_dir: String::new(),
            native_checkpoint_dir: String::new(),
            native_model_port: default_native_model_port(),
            chat_server_url: String::new(),
            chat_max_tokens: default_chat_max_tokens(),
            chat_temperature: default_chat_temperature(),
            chat_system_prompt: String::new(),
            chat_tools: default_chat_tools(),
            mcp_servers: Vec::new(),
            sandbox_permission: mcp::Permission::Ask,
            chat_memory_search: true,
            lookup_enabled: true,
            lookup_folders: Vec::new(),
            server_stats: true,
            server_jobs: true,
            idrac_address: String::new(),
            idrac_user: String::new(),
            idrac_fingerprint: String::new(),
            native_model_autostart: true,
            balancer: balancer::BalancerSettings::default(),
            share: share_ui::ShareSettings::default(),
            check_updates_on_start: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Chat,
    Settings,
}

/// Sections of the Settings screen. Everything that isn't chatting lives here.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SettingsTab {
    Model,
    Training,
    Tools,
    Server,
    Share,
    Connectors,
    Intelligence,
    Advanced,
    Updates,
    Activity,
}

impl SettingsTab {
    const ALL: [SettingsTab; 10] = [
        SettingsTab::Model,
        SettingsTab::Training,
        SettingsTab::Tools,
        SettingsTab::Server,
        SettingsTab::Share,
        SettingsTab::Connectors,
        SettingsTab::Intelligence,
        SettingsTab::Advanced,
        SettingsTab::Updates,
        SettingsTab::Activity,
    ];

    fn label(self) -> &'static str {
        match self {
            SettingsTab::Model => "Model & chat",
            SettingsTab::Training => "Training",
            SettingsTab::Tools => "Tools (MCP)",
            SettingsTab::Server => "Server",
            SettingsTab::Share => "Share with apps",
            SettingsTab::Connectors => "Connectors",
            SettingsTab::Intelligence => "Prompt helper",
            SettingsTab::Advanced => "Paths & tokens",
            SettingsTab::Updates => "Updates",
            SettingsTab::Activity => "Activity logs",
        }
    }

    fn subtitle(self) -> &'static str {
        match self {
            SettingsTab::Model => "Stratagem's own model and how it answers in chat",
            SettingsTab::Training => "How Stratagem's training is going on this PC",
            SettingsTab::Tools => "Tool servers Stratagem may use, and what each one is allowed to do",
            SettingsTab::Server => "This computer's stats, which Stratagem can read and report",
            SettingsTab::Share => "Let roleplay apps and sites use Stratagem as their model",
            SettingsTab::Connectors => "Ollama, the bridge, the Cloudflare tunnel and Clank World",
            SettingsTab::Intelligence => "The optional Ollama prompt optimizer in the bridge",
            SettingsTab::Advanced => "Program paths, gateway addresses and the bridge token",
            SettingsTab::Updates => "New versions of this app, from Stratagem's own GitHub releases",
            SettingsTab::Activity => "What the app and its services have been doing",
        }
    }
}

struct ManagedProcess {
    child: Child,
}

struct StratagemApp {
    settings: Settings,
    token: String,
    worker_api_key: String,
    show_token: bool,
    share_show_key: bool,
    page: Page,
    settings_tab: SettingsTab,
    chat: chat_ui::ChatState,
    mcp: mcp_ui::McpUiState,
    server_view: server_ui::ServerUiState,
    /// iDRAC's password, loaded from its own protected file. Never logged.
    idrac_password: String,
    training: training::TrainingView,
    model_watch: model_watch::ModelWatch,
    updater: updates::Updater,
    processes: HashMap<String, ManagedProcess>,
    logs: Arc<Mutex<VecDeque<String>>>,
    log_path: PathBuf,
    logs_dir: PathBuf,
    settings_path: PathBuf,
    token_path: PathBuf,
    ollama_online: bool,
    bridge_online: bool,
    tunnel_running: bool,
    last_status_check: Instant,
    status_check_in_flight: Arc<AtomicBool>,
    status_result: Arc<Mutex<(bool, bool, Option<bool>)>>,
    saved_message: String,
    prompt_preview: String,
    prompt_preview_result: Arc<Mutex<String>>,
    icon_texture: egui::TextureHandle,
}

/// A small coloured circle, drawn rather than typed so it never shows as a box.
fn status_dot(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.5, color);
}

fn data_dir() -> PathBuf {
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("ProjectStratagem")
}

fn default_worker_url() -> String {
    "https://ollama-gateway.pizzadoe173.workers.dev".to_owned()
}

fn default_optimizer_enabled() -> bool { true }
fn default_optimizer_model() -> String { "qwen3.5:9b".to_owned() }
fn default_optimization_profile() -> String { "auto".to_owned() }
fn default_native_python() -> String { find_executable("python") }
fn default_native_model_port() -> u16 { 11436 }
fn default_chat_max_tokens() -> u32 { 256 }
fn default_chat_temperature() -> f32 { 0.8 }
fn default_chat_tools() -> bool { true }

/// Where the training workflow keeps Stratagem's checkpoint and its code on
/// the Windows training PC. Used only to fill empty folders in Settings.
fn training_root() -> Option<PathBuf> {
    env::var_os("STRATAGEM_TRAINING_DIR")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join("StratagemTraining")))
}

fn detected_native_paths() -> (Option<PathBuf>, Option<PathBuf>) {
    let training_root = training_root();
    let checkpoint = training_root.as_deref().and_then(preferred_checkpoint);
    let mut model_dirs = Vec::new();
    if let Ok(exe) = env::current_exe() {
        // A copy of the app sitting inside the repository (target\release).
        for ancestor in exe.ancestors().skip(1).take(4) {
            model_dirs.push(ancestor.join("model"));
        }
    }
    model_dirs.push(PathBuf::from(r"C:\actions-runner-stratagem\_work\Project-Stratagem\Project-Stratagem\model"));
    let model_dir = model_dirs
        .into_iter()
        .find(|path| path.join("pyproject.toml").is_file() && path.join("stratagem_model").join("serve.py").is_file());
    (checkpoint, model_dir)
}

/// The chat-trained model when chat training has made one, otherwise the
/// book-and-code model it is fine-tuned from: the word-piece model
/// (`stratagem-bpe`) once it exists, else the older letter-by-letter one.
fn preferred_checkpoint(training_root: &Path) -> Option<PathBuf> {
    ["stratagem-chat", "stratagem-bpe", "stratagem-60m"]
        .iter()
        .map(|name| training_root.join("checkpoints").join(name))
        .find(|path| path.join("model.pt").is_file())
}

/// Settings filled in before chat training existed point at the book model.
/// Move them to the chat model once it exists; a folder the user picked
/// themselves stays as it is.
fn upgraded_checkpoint(saved: &str, training_root: &Path) -> Option<PathBuf> {
    let checkpoints = training_root.join("checkpoints");
    let saved = Path::new(saved.trim());
    let is_book = ["stratagem-60m", "stratagem-bpe"].iter().any(|name| saved == checkpoints.join(name));
    if !is_book {
        return None;
    }
    preferred_checkpoint(training_root).filter(|best| best.as_path() != saved)
}

/// Turns whatever the user pasted into a clean origin with no trailing
/// `/`, `/v1`, or `/v1/chat/completions`. Without this, a pasted Base URL
/// produced requests to `.../v1/v1/models`, which looks like an auth failure.
fn normalize_base_url(raw: &str) -> String {
    let mut url = raw.trim().trim_end_matches('/').to_owned();
    for suffix in ["/chat/completions", "/models", "/v1"] {
        if url.to_ascii_lowercase().ends_with(suffix) {
            url.truncate(url.len() - suffix.len());
            url = url.trim_end_matches('/').to_owned();
        }
    }
    url
}

/// Short, single-line excerpt of a response body for the activity log.
fn excerpt(body: &str) -> String {
    let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.is_empty() {
        "(empty body)".to_owned()
    } else {
        flat.chars().take(240).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Probe {
    /// 2xx response.
    Ok,
    /// 401/403: the credential sent on this hop was rejected.
    Rejected,
    /// Cloudflare could not reach the tunnel/origin (502, 503, 504, 52x, 530).
    Unreachable,
    /// Some other HTTP status.
    Other,
    /// No HTTP response at all (DNS, refused connection, timeout).
    NoResponse,
}

fn classify(status: reqwest::StatusCode) -> Probe {
    match status.as_u16() {
        200..=299 => Probe::Ok,
        401 | 403 => Probe::Rejected,
        502 | 503 | 504 | 520..=530 => Probe::Unreachable,
        _ => Probe::Other,
    }
}

/// Checks whether the configured optimizer model is present in an OpenAI-compatible model list.
/// Both the full model ID and an Ollama-style ID before an optional digest suffix are accepted.
fn model_list_contains(body: &str, configured: &str) -> bool {
    let wanted = configured.trim();
    if wanted.is_empty() { return false; }
    let Ok(json) = serde_json::from_str::<serde_json::Value>(body) else { return false; };
    let Some(models) = json.get("data").or_else(|| json.get("models")).and_then(|value| value.as_array()) else { return false; };
    models.iter().any(|model| {
        let id = model.get("id").or_else(|| model.get("name")).and_then(|value| value.as_str()).unwrap_or("").trim();
        id.eq_ignore_ascii_case(wanted)
            || id.split('@').next().is_some_and(|base| base.eq_ignore_ascii_case(wanted))
    })
}

/// Sends GET `{base}/v1/models` with one auth header and returns the
/// classification plus a human-readable detail line.
fn probe_models(client: &reqwest::blocking::Client, base: &str, header: &str, value: &str) -> (Probe, String) {
    let url = format!("{base}/v1/models");
    match client.get(&url).header(header, value).send() {
        Ok(response) => {
            let status = response.status();
            let body = response.text().unwrap_or_default();
            let kind = classify(status);
            let detail = match kind {
                Probe::Ok => {
                    let count = serde_json::from_str::<serde_json::Value>(&body)
                        .ok()
                        .and_then(|json| {
                            json.get("data")
                                .or_else(|| json.get("models"))
                                .and_then(|list| list.as_array())
                                .map(|list| list.len())
                        });
                    match count {
                        Some(count) => format!("HTTP {status}, {count} models"),
                        None => format!("HTTP {status}"),
                    }
                }
                _ => format!("HTTP {status}: {}", excerpt(&body)),
            };
            (kind, detail)
        }
        Err(error) => (Probe::NoResponse, error.to_string()),
    }
}

fn http_client(seconds: u64) -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(seconds))
        .build()
        .map_err(|error| error.to_string())
}

fn native_api_is_ready(base: &str) -> bool {
    http_client(2).ok()
        .and_then(|client| client.get(format!("{base}/health")).send().ok())
        .filter(|response| response.status().is_success())
        .and_then(|response| response.json::<serde_json::Value>().ok())
        .and_then(|body| body.get("model").and_then(|value| value.as_str()).map(str::to_owned))
        .is_some_and(|model| model == "stratagem-native")
}

/// True if a process command line runs the configured bridge script.
/// Compares with normalized slashes and case, and also accepts a bare
/// relative `bridge.mjs` (what you get from `cd folder; node bridge.mjs`).
/// Only the Windows build looks up processes, so other builds use it in tests only.
#[cfg_attr(not(windows), allow(dead_code))]
fn command_line_runs_bridge(command_line: &str, bridge_path: &str) -> bool {
    let norm = |text: &str| text.replace('/', "\\").to_ascii_lowercase();
    let line = command_line.trim_start();

    // The bridge is launched as the first argument after node.exe. Only
    // inspect that argument, never an arbitrary later option or parameter.
    let executable_end = if let Some(rest) = line.strip_prefix('"') {
        match rest.find('"') {
            Some(end) => end + 2,
            None => return false,
        }
    } else {
        match line.find(char::is_whitespace) {
            Some(end) => end,
            None => return false,
        }
    };
    let arguments = line[executable_end..].trim_start();
    let script_argument = if let Some(rest) = arguments.strip_prefix('"') {
        match rest.find('"') {
            Some(end) => rest[..end].to_owned(),
            None => return false,
        }
    } else {
        match arguments.split_whitespace().next() {
            Some(argument) => argument.to_owned(),
            None => return false,
        }
    };

    let script = norm(&script_argument);
    let path = norm(bridge_path);
    if !path.is_empty() && script == path {
        return true;
    }

    let file_name = Path::new(&path.replace('\\', "/"))
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    !file_name.is_empty() &&
        (script == file_name || script == format!(".\\{file_name}"))
}

fn default_bridge_path() -> String {
    let Some(home) = dirs::home_dir() else {
        return String::new();
    };
    // Join one component at a time so Windows gets consistent backslashes.
    // A mixed path like C:\Users\me\Downloads/ollama-gateway-setup/bridge.mjs
    // never matched the command line of a manually started bridge.
    let setup = home.join("Downloads").join("ollama-gateway-setup");
    let candidates = [
        setup.join("ollama-gateway-setup").join("bridge.mjs"),
        setup.join("bridge.mjs"),
    ];
    candidates
        .iter()
        .find(|path| path.is_file())
        .unwrap_or(&candidates[0])
        .to_string_lossy()
        .into_owned()
}

fn find_executable(name: &str) -> String {
    let path_var = env::var_os("PATH").unwrap_or_default();
    let mut names = vec![name.to_owned()];
    if cfg!(windows) && !name.to_ascii_lowercase().ends_with(".exe") {
        names.push(format!("{name}.exe"));
    }
    for dir in env::split_paths(&path_var) {
        for candidate in &names {
            let path = dir.join(candidate);
            if path.is_file() {
                return path.to_string_lossy().into_owned();
            }
        }
    }
    String::new()
}

const MAX_LOG_BYTES: u64 = 2 * 1024 * 1024;
const LOG_BACKUPS: usize = 3;

/// Rotate a log before appending when it reaches its size budget.
/// Retains numbered backups alongside the active log.
fn rotate_log_file(path: &Path, max_bytes: u64, backups: usize) -> std::io::Result<()> {
    let size = match fs::metadata(path) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    if size < max_bytes || backups == 0 {
        return Ok(());
    }

    let extension = path.extension().and_then(|value| value.to_str()).unwrap_or("log");
    let oldest = path.with_extension(format!("{extension}.{backups}"));
    match fs::remove_file(&oldest) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }

    for index in (1..backups).rev() {
        let from = path.with_extension(format!("{extension}.{index}"));
        let to = path.with_extension(format!("{extension}.{}", index + 1));
        match fs::rename(&from, &to) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }

    fs::rename(path, path.with_extension(format!("{extension}.1")))
}

fn push_log(logs: &Arc<Mutex<VecDeque<String>>>, log_path: &Path, message: impl AsRef<str>) {
    let line = format!(
        "[{}] {}",
        chrono_like_time(),
        message.as_ref().trim()
    );
    if let Ok(mut entries) = logs.lock() {
        entries.push_back(line.clone());
        while entries.len() > 700 {
            entries.pop_front();
        }
    }
    let _ = rotate_log_file(log_path, MAX_LOG_BYTES, LOG_BACKUPS);
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(file, "{line}");
    }
}

fn chrono_like_time() -> String {
    // Keep the logger dependency-free; timestamps are UTC.
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let seconds = now % 60;
    let minutes = (now / 60) % 60;
    let hours = (now / 3600) % 24;
    format!("{hours:02}:{minutes:02}:{seconds:02} UTC")
}

fn endpoint_is_open(host: &str, port: u16) -> bool {
    let address = (host, port)
        .to_socket_addrs()
        .ok()
        .and_then(|mut addresses| addresses.next());
    address
        .and_then(|address| TcpStream::connect_timeout(&address, Duration::from_millis(180)).ok())
        .is_some()
}

fn port_is_open(port: u16) -> bool {
    endpoint_is_open("127.0.0.1", port)
}

/// Returns a local HTTP Ollama listener only when the configured endpoint is
/// loopback. Remote endpoints must never cause the app to launch a second
/// local Ollama server.
fn local_ollama_endpoint(raw: &str) -> Option<(String, u16)> {
    let url = reqwest::Url::parse(raw.trim()).ok()?;
    if url.scheme() != "http" || !url.username().is_empty() || url.password().is_some() {
        return None;
    }
    // URL host_str() retains brackets around IPv6 literals (for example,
    // "[::1]"). Strip those delimiters before parsing and before passing the
    // host to socket APIs; launch() adds brackets back for OLLAMA_HOST.
    let host = url.host_str()?.trim_start_matches('[').trim_end_matches(']').to_owned();
    let is_loopback = host.eq_ignore_ascii_case("localhost") ||
        host.parse::<IpAddr>().is_ok_and(|address| address.is_loopback());
    if !is_loopback {
        return None;
    }
    Some((host, url.port().unwrap_or(11434)))
}

/// iDRAC's password lives here, not in settings.json.
const IDRAC_SECRET: &str = "idrac.secret";

/// Saves iDRAC's password: encrypted for this Windows user (DPAPI), or on
/// Linux in a file only this user can read. An empty password removes it.
fn save_idrac_password(path: &Path, password: &str) -> Result<(), String> {
    if password.is_empty() {
        return match fs::remove_file(path) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error.to_string()),
            _ => Ok(()),
        };
    }
    if cfg!(windows) {
        return protect_token(password).and_then(|encrypted| fs::write(path, encrypted).map_err(|error| error.to_string()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut file = fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path).map_err(|error| error.to_string())?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|error| error.to_string())?;
        file.write_all(password.as_bytes()).map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn load_idrac_password(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    if cfg!(windows) { unprotect_token(&bytes).ok() } else { String::from_utf8(bytes).ok() }
}

#[cfg(windows)]
fn protect_token(token: &str) -> Result<Vec<u8>, String> {
    use std::ffi::c_void;
    use std::slice;
    use windows::{
        core::PCWSTR,
        Win32::{
            Foundation::{HLOCAL, LocalFree},
            Security::Cryptography::{
                CryptProtectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
            },
        },
    };

    let input = CRYPT_INTEGER_BLOB {
        cbData: token.len() as u32,
        pbData: token.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB::default();
    unsafe {
        CryptProtectData(
            &input,
            PCWSTR::null(),
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
        .map_err(|error| format!("Windows DPAPI encryption failed: {error}"))?;
        let encrypted = slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec();
        let _ = LocalFree(Some(HLOCAL(output.pbData as *mut c_void)));
        Ok(encrypted)
    }
}

#[cfg(not(windows))]
fn protect_token(_token: &str) -> Result<Vec<u8>, String> {
    Err("Token encryption is supported only on Windows.".to_owned())
}

#[cfg(windows)]
fn unprotect_token(encrypted: &[u8]) -> Result<String, String> {
    use std::{ffi::c_void, slice};
    use windows::{
        Win32::{
            Foundation::{HLOCAL, LocalFree},
            Security::Cryptography::{
                CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
            },
        },
    };

    let input = CRYPT_INTEGER_BLOB {
        cbData: encrypted.len() as u32,
        pbData: encrypted.as_ptr() as *mut u8,
    };
    let mut output = CRYPT_INTEGER_BLOB::default();
    unsafe {
        CryptUnprotectData(
            &input,
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut output,
        )
        .map_err(|error| format!("Windows DPAPI decryption failed: {error}"))?;
        let bytes = slice::from_raw_parts(output.pbData, output.cbData as usize);
        let token_result = String::from_utf8(bytes.to_vec())
            .map_err(|error| format!("Stored token is not valid UTF-8: {error}"));
        let _ = LocalFree(Some(HLOCAL(output.pbData as *mut c_void)));
        token_result
    }
}

#[cfg(not(windows))]
fn unprotect_token(_encrypted: &[u8]) -> Result<String, String> {
    Err("Token decryption is supported only on Windows.".to_owned())
}

impl StratagemApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        cc.egui_ctx.style_mut_of(egui::Theme::Dark, |style| {
            style.visuals.panel_fill = BG;
            style.visuals.window_fill = PANEL;
            style.visuals.override_text_color = Some(TEXT);
            style.visuals.widgets.noninteractive.bg_fill = PANEL;
            // Checkbox boxes and slider rails use this; buttons use weak_bg_fill.
            style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(62, 68, 80);
            style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(39, 51, 68);
            style.visuals.widgets.active.bg_fill = Color32::from_rgb(44, 86, 135);
            style.visuals.selection.bg_fill = ACCENT;
            style.spacing.item_spacing = Vec2::new(10.0, 9.0);
            style.spacing.button_padding = Vec2::new(12.0, 8.0);
        });

        let icon_rgba = image::load_from_memory(include_bytes!("../assets/stratagem-icon.png"))
            .expect("embedded Stratagem icon must be valid PNG")
            .to_rgba8();
        let icon_texture = cc.egui_ctx.load_texture(
            "stratagem-icon",
            egui::ColorImage::from_rgba_unmultiplied(
                [icon_rgba.width() as usize, icon_rgba.height() as usize],
                icon_rgba.as_raw(),
            ),
            egui::TextureOptions::LINEAR,
        );

        let root = data_dir();
        let logs_dir = root.join("logs");
        let _ = fs::create_dir_all(&logs_dir);
        let settings_path = root.join("settings.json");
        let token_path = root.join("token.dpapi");
        let log_path = logs_dir.join("stratagem.log");

        let mut settings = Settings::default();
        if let Ok(raw) = fs::read_to_string(&settings_path)
            && let Ok(stored) = serde_json::from_str::<Settings>(&raw) {
                settings = stored;
            }
        let (found_checkpoint, found_model_dir) = detected_native_paths();
        if let Some(root) = training_root()
            && let Some(chat) = upgraded_checkpoint(&settings.native_checkpoint_dir, &root) {
                settings.native_checkpoint_dir = chat.to_string_lossy().into_owned();
            }
        if settings.native_checkpoint_dir.trim().is_empty()
            && let Some(path) = found_checkpoint {
                settings.native_checkpoint_dir = path.to_string_lossy().into_owned();
            }
        if settings.native_model_dir.trim().is_empty()
            && let Some(path) = found_model_dir {
                settings.native_model_dir = path.to_string_lossy().into_owned();
            }

        let logs = Arc::new(Mutex::new(VecDeque::new()));
        // Remember a decryption failure so it shows in Activity instead of the
        // token silently coming back empty (which then breaks every request).
        let mut token_error = None;
        let token = match fs::read(&token_path) {
            Ok(bytes) => unprotect_token(&bytes).unwrap_or_else(|error| {
                token_error = Some(error);
                String::new()
            }),
            Err(_) => String::new(),
        };
        let app = Self {
            settings,
            token,
            worker_api_key: String::new(),
            share_show_key: false,
            show_token: false,
            page: Page::Chat,
            settings_tab: SettingsTab::Model,
            chat: chat_ui::ChatState::new(root.join("chats")),
            mcp: mcp_ui::McpUiState::default(),
            server_view: server_ui::ServerUiState::default(),
            idrac_password: load_idrac_password(&root.join(IDRAC_SECRET)).unwrap_or_default(),
            training: training::TrainingView::default(),
            model_watch: model_watch::ModelWatch::default(),
            updater: updates::Updater::default(),
            processes: HashMap::new(),
            logs,
            log_path,
            logs_dir,
            settings_path,
            token_path,
            ollama_online: false,
            bridge_online: false,
            tunnel_running: false,
            last_status_check: Instant::now() - Duration::from_secs(10),
            status_check_in_flight: Arc::new(AtomicBool::new(false)),
            status_result: Arc::new(Mutex::new((false, false, None))),
            saved_message: String::new(),
            prompt_preview: String::new(),
            prompt_preview_result: Arc::new(Mutex::new("Enter a prompt and run a local preview.".to_owned())),
            icon_texture,
        };
        let mut app = app;
        // Debug builds only: open a Settings section at start, for automated screenshots.
        if cfg!(debug_assertions)
            && let Ok(tab) = env::var("STRATAGEM_DEMO_SETTINGS") {
                app.page = Page::Settings;
                if let Some(found) = SettingsTab::ALL.into_iter().find(|item| item.label().eq_ignore_ascii_case(&tab)) {
                    app.settings_tab = found;
                }
            }
        app.log("Project Stratagem started. Native Rust build.");
        app.read_new_pdfs();
        app.start_updater();
        if let Some(error) = token_error {
            app.log(format!("Saved bridge token could not be read ({error}). Enter it again in Settings and save it."));
        }
        if app.settings.native_model_autostart
            && app.settings.chat_server_url.trim().is_empty()
            && !app.settings.native_checkpoint_dir.trim().is_empty()
            && env::var_os("STRATAGEM_DEMO_SETTINGS").is_none()
        {
            app.log("Starting Stratagem's model, as Settings > Model & chat asks.");
            if !app.start_native_model() {
                app.chat.notice = "Stratagem's model couldn't start by itself. Check the folders in Settings > Model & chat (details are in Settings > Activity logs).".to_owned();
            }
        }
        app
    }

    /// The checkpoint the app would pick now: the best one training has made
    /// when the setting points into the training folder, else the user's own.
    fn best_checkpoint(&self) -> Option<PathBuf> {
        let saved = PathBuf::from(self.settings.native_checkpoint_dir.trim());
        if let Some(root) = training_root()
            && saved.starts_with(root.join("checkpoints")) {
                return preferred_checkpoint(&root);
            }
        (!saved.as_os_str().is_empty()).then_some(saved)
    }

    /// Every half minute: has training saved a newer model?
    fn scan_models(&mut self) {
        if self.model_watch.started.is_some() && self.model_watch.due() {
            let candidate = self.best_checkpoint();
            self.model_watch.scan(candidate);
        }
    }

    /// Restarts the model with the newer checkpoint training saved.
    fn switch_to_newer_model(&mut self) {
        let Some((folder, _)) = self.model_watch.newer.take() else { return };
        self.stop_native_model();
        self.settings.native_checkpoint_dir = folder.to_string_lossy().into_owned();
        self.save_settings();
        self.chat.notice = if self.start_native_model() {
            format!("Switching to the newer {}. It can take a few seconds to load.", model_watch::label(&folder))
        } else {
            "The newer model couldn't start. Details are in Settings > Activity logs.".to_owned()
        };
        self.chat.last_probe = Instant::now() - Duration::from_secs(10);
    }

    fn log(&self, message: impl AsRef<str>) {
        push_log(&self.logs, &self.log_path, message);
    }

    fn save_settings(&mut self) {
        match serde_json::to_string_pretty(&self.settings)
            .map_err(|error| error.to_string())
            .and_then(|json| fs::write(&self.settings_path, json).map_err(|error| error.to_string()))
        {
            Ok(()) => {
                self.saved_message = "Settings saved".to_owned();
                self.log("Settings saved.");
                self.save_mcp_files();
            }
            Err(error) => {
                self.saved_message = format!("Could not save settings: {error}");
                self.log(&self.saved_message);
            }
        }
    }

    /// What the server stats need to read iDRAC (empty fields if it isn't set up).
    fn idrac_config(&self) -> idrac::IdracConfig {
        idrac::IdracConfig {
            address: self.settings.idrac_address.clone(),
            user: self.settings.idrac_user.clone(),
            password: self.idrac_password.clone(),
            fingerprint: self.settings.idrac_fingerprint.clone(),
        }
    }

    fn save_token(&mut self) {
        let token = self.token.trim();
        if token.is_empty() {
            self.saved_message = "Enter a token before saving".to_owned();
            return;
        }
        match protect_token(token).and_then(|encrypted| {
            fs::write(&self.token_path, encrypted).map_err(|error| error.to_string())
        }) {
            Ok(()) => {
                self.saved_message = "Token protected with Windows DPAPI".to_owned();
                self.log("Bridge token encrypted and saved for the current Windows account.");
            }
            Err(error) => {
                self.saved_message = error.clone();
                self.log(error);
            }
        }
    }

    fn generate_token(&mut self) {
        self.token = uuid::Uuid::new_v4().simple().to_string();
        self.saved_message = "New token generated. Save it, then configure the bridge/Worker to match.".to_owned();
        self.log("Generated a new random token. It is not active until the bridge and remote secret use the same value.");
    }

    fn launch(&mut self, key: &str, program: &str, args: &[String], cwd: Option<&Path>, token: Option<(&str, &str)>) {
        if self.process_running(key) {
            self.log(format!("{key} is already running under Stratagem."));
            return;
        }

        let log_file = self.logs_dir.join(format!("{key}.log"));
        let _ = rotate_log_file(&log_file, MAX_LOG_BYTES, LOG_BACKUPS);
        let stdout = match OpenOptions::new().create(true).append(true).open(&log_file) {
            Ok(file) => file,
            Err(error) => {
                self.log(format!("Cannot open {}: {error}", log_file.display()));
                return;
            }
        };
        let stderr = match stdout.try_clone() {
            Ok(file) => file,
            Err(error) => {
                self.log(format!("Cannot prepare process log: {error}"));
                return;
            }
        };

        let mut command = Command::new(program);
        command
            .args(args)
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr));
        if let Some(directory) = cwd {
            command.current_dir(directory);
        }
        if let Some((name, value)) = token {
            command.env(name, value);
        }
        if key == "bridge" {
            let target_url = if self.settings.native_model_enabled {
                format!("http://127.0.0.1:{}", self.settings.native_model_port)
            } else {
                self.settings.ollama_url.trim().to_owned()
            };
            command
                .env("OLLAMA_URL", target_url)
                .env("STRATAGEM_OPTIMIZE", if self.settings.prompt_optimization && !self.settings.native_model_enabled { "true" } else { "false" })
                .env("STRATAGEM_FAST_MODE", if self.settings.native_model_enabled { "true" } else { "false" })
                .env("STRATAGEM_OPTIMIZER_MODEL", self.settings.optimizer_model.trim())
                .env("STRATAGEM_PROFILE", self.settings.optimization_profile.trim());
        } else if key == "ollama"
            && let Some((host, port)) = local_ollama_endpoint(&self.settings.ollama_url) {
                let bind_host = if host.contains(':') { format!("[{host}]") } else { host };
                command.env("OLLAMA_HOST", format!("{bind_host}:{port}"));
            }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }

        match command.spawn() {
            Ok(child) => {
                let pid = child.id();
                self.processes.insert(key.to_owned(), ManagedProcess { child });
                self.log(format!("Started {key} (PID {pid}). Output: {}", log_file.display()));
            }
            Err(error) => self.log(format!("Could not start {key}: {error}")),
        }
    }

    fn process_running(&mut self, key: &str) -> bool {
        match self.processes.get_mut(key) {
            Some(process) => matches!(process.child.try_wait(), Ok(None)),
            None => false,
        }
    }

    fn native_model_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.settings.native_model_port)
    }

    fn start_native_model(&mut self) -> bool {
        let python = self.settings.native_python_path.trim().to_owned();
        let model_dir = PathBuf::from(self.settings.native_model_dir.trim());
        let checkpoint = PathBuf::from(self.settings.native_checkpoint_dir.trim());
        if python.is_empty() || !Path::new(&python).is_file() {
            self.log("Native model Python executable is missing. Select python.exe in Settings.");
            return false;
        }
        if !model_dir.join("pyproject.toml").is_file()
            || !model_dir.join("stratagem_model").join("serve.py").is_file()
        {
            self.log("Native model package directory is invalid. Select the repository's model folder in Settings.");
            return false;
        }
        for name in ["model.pt", "config.json", "tokenizer.json"] {
            if !checkpoint.join(name).is_file() {
                self.log(format!("Native checkpoint is missing {name}. Select a completed Stratagem checkpoint directory."));
                return false;
            }
        }
        if !(1024..=65535).contains(&self.settings.native_model_port) {
            self.log("Native model port must be between 1024 and 65535.");
            return false;
        }
        if port_is_open(self.settings.native_model_port) {
            if native_api_is_ready(&self.native_model_url()) {
                self.log(format!("Native Stratagem API is already responding on port {}.", self.settings.native_model_port));
                if self.model_watch.started.is_none() {
                    self.model_watch.started_with(&checkpoint);
                }
                return true;
            }
            self.log(format!("Port {} is occupied by a service that did not identify itself as the native Stratagem API. Startup cancelled.", self.settings.native_model_port));
            return false;
        }
        let mut args = vec![
            "-m".to_owned(), "stratagem_model.serve".to_owned(),
            "--checkpoint".to_owned(), checkpoint.to_string_lossy().into_owned(),
            "--host".to_owned(), "127.0.0.1".to_owned(),
            "--port".to_owned(), self.settings.native_model_port.to_string(),
            // Pictures: the best picture reader the training sessions have
            // made, found next to the checkpoint (off if there is none yet).
            "--vision-checkpoint".to_owned(), "auto".to_owned(),
        ];
        // Settings > Share with apps: a second, key-protected address for other apps.
        let share = share_ui::launch_args(&self.settings.share, self.settings.native_model_port);
        if self.settings.share.enabled && share.is_none()
            && let Some(problem) = share_ui::problem(&self.settings.share, self.settings.native_model_port) {
                self.log(format!("Sharing with other apps is on but can't start: {problem}"));
            }
        if let Some((extra, _)) = &share {
            args.extend(extra.iter().cloned());
            self.log(format!("Sharing with other apps at {} (key required).", share_ui::base_url(&self.settings.share)));
        }
        let share_key = share.as_ref().map(|(_, key)| ("STRATAGEM_SHARE_KEY", key.as_str()));
        self.launch("native-model", &python, &args, Some(&model_dir), share_key);
        if self.process_running("native-model") {
            self.model_watch.started_with(&checkpoint);
            true
        } else {
            self.log("Native model process did not remain running after launch. Check native-model.log.");
            false
        }
    }

    fn stop_native_model(&mut self) {
        if let Some(mut process) = self.processes.remove("native-model") {
            match process.child.try_wait() {
                Ok(Some(_)) => self.log("Native model process has already exited."),
                Ok(None) => match process.child.kill() {
                    Ok(()) => {
                        let _ = process.child.wait();
                        self.log("Stopped the native Stratagem model process.");
                    }
                    Err(error) => self.log(format!("Could not stop native model process: {error}")),
                },
                Err(error) => self.log(format!("Could not inspect native model process: {error}")),
            }
        } else {
            self.log("No native model process launched by Stratagem is currently managed.");
        }
    }

    fn start_ollama(&mut self) {
        if self.settings.native_model_enabled {
            self.start_native_model();
            return;
        }
        let Some((host, port)) = local_ollama_endpoint(&self.settings.ollama_url) else {
            self.log("The configured Ollama URL is not a local HTTP loopback endpoint. Stratagem will not launch a local Ollama process for a remote or non-loopback server.");
            return;
        };
        if endpoint_is_open(&host, port) {
            self.log(format!("Ollama is already responding on {host}:{port}; leaving the existing process alone."));
            return;
        }
        let executable = find_executable("ollama");
        if executable.is_empty() {
            self.log("Ollama executable was not found in PATH. Install Ollama or add its folder to PATH.");
            return;
        }
        self.launch("ollama", &executable, &["serve".to_owned()], None, None);
    }

    fn start_bridge(&mut self) {
        if port_is_open(11435) {
            self.log("Port 11435 is already responding; not starting a duplicate bridge. If you changed the token, use Restart Bridge so the running bridge picks it up.");
            return;
        }
        let script = PathBuf::from(self.settings.bridge_path.trim());
        let node = if self.settings.node_path.trim().is_empty() {
            find_executable("node")
        } else {
            self.settings.node_path.trim().to_owned()
        };
        let env_name = if self.settings.token_env.trim().is_empty() {
            "BRIDGE_TOKEN".to_owned()
        } else {
            self.settings.token_env.trim().to_owned()
        };
        let token = self.token.trim().to_owned();
        if !script.is_file() {
            self.log(format!("bridge.mjs was not found at {}. Set its path in Settings.", script.display()));
            return;
        }
        if node.is_empty() || !Path::new(&node).is_file() {
            self.log("Node.js was not found. Install it or select node.exe in Settings.");
            return;
        }
        if token.is_empty() {
            self.log("Bridge token is empty. Enter or generate one in Settings, save it, then start the bridge.");
            return;
        }
        self.launch(
            "bridge",
            &node,
            &[script.to_string_lossy().into_owned()],
            script.parent(),
            Some((&env_name, &token)),
        );
    }

    fn install_bundled_bridge(&mut self) {
        let script = PathBuf::from(self.settings.bridge_path.trim());
        if script.as_os_str().is_empty() {
            self.saved_message = "Set the bridge.mjs path in Settings first.".to_owned();
            return;
        }
        let Some(parent) = script.parent() else {
            self.saved_message = "The configured bridge path has no parent directory.".to_owned();
            return;
        };
        if let Err(error) = fs::create_dir_all(parent) {
            self.saved_message = format!("Could not create bridge directory: {error}");
            return;
        }
        if script.exists() {
            let mut backup = script.with_extension("mjs.backup");
            let mut suffix = 1;
            while backup.exists() {
                backup = script.with_extension(format!("mjs.backup.{suffix}"));
                suffix += 1;
            }
            if let Err(error) = fs::copy(&script, &backup) {
                self.saved_message = format!("Could not back up existing bridge: {error}");
                return;
            }
            self.log(format!("Backed up existing bridge to {}.", backup.display()));
        }
        match fs::write(&script, include_str!("../bridge/bridge.mjs")) {
            Ok(()) => {
                self.saved_message = "Bundled Stratagem Intelligence bridge installed. Restart the bridge to apply it.".to_owned();
                self.log(format!("Installed bundled Intelligence bridge at {}.", script.display()));
            }
            Err(error) => {
                self.saved_message = format!("Could not install bundled bridge: {error}");
                self.log(&self.saved_message);
            }
        }
    }

    fn run_prompt_preview(&mut self) {
        let prompt = self.prompt_preview.trim().to_owned();
        if prompt.is_empty() {
            self.saved_message = "Enter a prompt to inspect.".to_owned();
            return;
        }
        let base = normalize_base_url(&self.settings.tunnel_target);
        let token = self.token.trim().to_owned();
        let profile = self.settings.optimization_profile.clone();
        let result = Arc::clone(&self.prompt_preview_result);
        let logs = Arc::clone(&self.logs);
        let log_path = self.log_path.clone();
        if let Ok(mut current) = result.lock() {
            *current = "Analyzing locally with Ollama…".to_owned();
        }
        thread::spawn(move || {
            let outcome = http_client(90).and_then(|client| {
                let response = client
                    .post(format!("{base}/intelligence/preview"))
                    .header("X-Bridge-Token", token)
                    .header("X-Stratagem-Profile", profile)
                    .json(&serde_json::json!({
                        "messages": [{"role": "user", "content": prompt}]
                    }))
                    .send()
                    .map_err(|error| error.to_string())?;
                let status = response.status();
                let body = response.text().map_err(|error| error.to_string())?;
                if !status.is_success() {
                    return Err(format!("Bridge returned HTTP {status}: {}", excerpt(&body)));
                }
                let value: serde_json::Value = serde_json::from_str(&body).map_err(|error| error.to_string())?;
                let detected = value.get("profile").and_then(|v| v.as_str()).unwrap_or("unknown");
                let guidance = value.get("guidance").and_then(|v| v.as_str()).unwrap_or("");
                Ok(if guidance.is_empty() {
                    format!("Detected profile: {detected}\n\nNo additional guidance was needed. Your original prompt would pass through unchanged.")
                } else {
                    format!("Detected profile: {detected}\n\nSupplemental guidance:\n{guidance}\n\nYour original prompt remains unchanged.")
                })
            });
            let message = outcome.unwrap_or_else(|error| format!("Preview failed: {error}"));
            if let Ok(mut current) = result.lock() { *current = message.clone(); }
            push_log(&logs, &log_path, if message.starts_with("Preview failed:") {
                message
            } else {
                "Prompt preview completed. Prompt contents were not logged.".to_owned()
            });
        });
    }

    fn restart_bridge(&mut self) {
        self.save_settings();
        self.save_token();

        let script = PathBuf::from(self.settings.bridge_path.trim());
        if !script.is_file() {
            self.log(format!("Cannot restart bridge: bridge.mjs was not found at {}.", script.display()));
            return;
        }

        if let Some(mut process) = self.processes.remove("bridge") {
            match process.child.try_wait() {
                Ok(Some(_)) => self.log("The bridge process launched by Stratagem has already exited."),
                Ok(None) => match process.child.kill() {
                    Ok(()) => {
                        let _ = process.child.wait();
                        self.log("Stopped the bridge process launched by Stratagem.");
                    }
                    Err(error) => self.log(format!("Could not stop the bridge process launched by Stratagem: {error}")),
                },
                Err(error) => self.log(format!("Could not inspect the bridge process launched by Stratagem: {error}")),
            }
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // List every listener on 11435 as "PID<TAB>Name<TAB>CommandLine".
            // The decision about what is safe to stop is made in Rust, using
            // normalized path matching (see command_line_runs_bridge).
            let list = r#"
$owners = @(Get-NetTCPConnection -LocalPort 11435 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
foreach ($ownerPid in $owners) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerPid" -ErrorAction SilentlyContinue
    if ($owner) { Write-Output ("{0}`t{1}`t{2}" -f $ownerPid, $owner.Name, $owner.CommandLine) }
}
"#;
            self.log("Restarting the configured bridge. Only a node.exe process running bridge.mjs can be stopped.");
            let output = Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", list])
                .creation_flags(0x08000000)
                .output();
            let output = match output {
                Ok(output) => output,
                Err(error) => {
                    self.log(format!("Could not run the safe bridge-restart check: {error}"));
                    return;
                }
            };
            if !output.status.success() {
                self.log(format!(
                    "PowerShell could not list the bridge listener: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            let bridge_path = script.to_string_lossy().into_owned();
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                let mut parts = line.splitn(3, '\t');
                let (Some(pid), Some(name), command_line) = (parts.next(), parts.next(), parts.next().unwrap_or("")) else {
                    continue;
                };
                let Ok(pid) = pid.trim().parse::<u32>() else { continue };
                if name.eq_ignore_ascii_case("node.exe") && command_line_runs_bridge(command_line, &bridge_path) {
                    let killed = Command::new("taskkill.exe")
                        .args(["/PID", &pid.to_string(), "/F"])
                        .creation_flags(0x08000000)
                        .output()
                        .map(|out| out.status.success())
                        .unwrap_or(false);
                    if killed {
                        self.log(format!("Stopped old bridge (PID {pid}): {command_line}"));
                    } else {
                        self.log(format!("Could not stop old bridge PID {pid}. Close it manually."));
                    }
                } else {
                    self.log(format!(
                        "Left PID {pid} ({name}) running on port 11435; it is not node.exe running bridge.mjs. Command line: {command_line}"
                    ));
                }
            }
        }

        #[cfg(not(windows))]
        {
            self.log("Automatic restart of an external bridge process is supported on Windows only.");
        }

        for _ in 0..30 {
            if !port_is_open(11435) {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }

        if port_is_open(11435) {
            self.log("Port 11435 is still occupied. Stratagem did not terminate it because its process could not be confirmed as the configured bridge.mjs. Check Settings > bridge.mjs path and the Activity log.");
            return;
        }

        self.log("Port 11435 is free. Starting bridge with the saved token and environment-variable name.");
        self.start_bridge();
    }

    fn start_tunnel(&mut self) {
        if self.process_running("tunnel") {
            self.log("Cloudflare Quick Tunnel is already running under Stratagem.");
            return;
        }
        let executable = if self.settings.cloudflared_path.trim().is_empty() {
            find_executable("cloudflared")
        } else {
            self.settings.cloudflared_path.trim().to_owned()
        };
        if executable.is_empty() || !Path::new(&executable).is_file() {
            self.log("cloudflared.exe was not found. Install cloudflared or select it in Settings.");
            return;
        }
        let target = self.settings.tunnel_target.trim().to_owned();
        if target.is_empty() {
            self.log("Tunnel target URL is blank. Set it in Settings.");
            return;
        }
        // Each Quick Tunnel gets a brand-new random URL. tunnel.log used to be
        // appended forever, so the app kept showing the *previous* (dead) URL
        // until the new one was printed. Start the log fresh for each tunnel.
        let _ = fs::write(self.logs_dir.join("tunnel.log"), "");
        self.log("A new Quick Tunnel means a NEW trycloudflare.com URL. Update the Worker's BRIDGE_URL to it, or Clank World requests will fail.");
        self.launch(
            "tunnel",
            &executable,
            &["tunnel".to_owned(), "--url".to_owned(), target.clone()],
            None,
            None,
        );
        self.log(format!("Quick Tunnel requested for {target}. Its temporary public URL is written to tunnel.log."));
    }

    fn start_all(&mut self) {
        self.save_settings();
        if self.settings.native_model_enabled {
            if !self.start_native_model() {
                self.log("Native model did not start. Bridge and tunnel startup were cancelled.");
                return;
            }
        } else {
            self.start_ollama();
        }
        self.start_bridge();
        self.start_tunnel();
    }

    fn stop_all(&mut self) {
        for key in ["tunnel", "bridge", "native-model", "ollama"] {
            if let Some(mut process) = self.processes.remove(key) {
                match process.child.try_wait() {
                    Ok(Some(_)) => self.log(format!("{key} has already exited.")),
                    Ok(None) => match process.child.kill() {
                        Ok(()) => {
                            let _ = process.child.wait();
                            self.log(format!("Stopped {key}."));
                        }
                        Err(error) => self.log(format!("Could not stop {key}: {error}")),
                    },
                    Err(error) => self.log(format!("Could not inspect {key}: {error}")),
                }
            }
        }
        self.log("Only processes launched by this app were stopped. Existing Ollama/bridge services were left untouched.");
    }

    fn test_ollama(&mut self) {
        let base = if self.settings.native_model_enabled {
            self.native_model_url()
        } else {
            self.settings.ollama_url.trim().trim_end_matches('/').to_owned()
        };
        let logs = Arc::clone(&self.logs);
        let log_path = self.log_path.clone();
        self.log(format!("Testing Ollama API at {base}/api/tags ..."));
        thread::spawn(move || {
            let result = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(6))
                .build()
                .map_err(|error| error.to_string())
                .and_then(|client| {
                    client
                        .get(format!("{base}/api/tags"))
                        .send()
                        .and_then(|response| response.error_for_status())
                        .map_err(|error| error.to_string())
                })
                .and_then(|response| response.json::<serde_json::Value>().map_err(|error| error.to_string()));
            match result {
                Ok(body) => {
                    let names = body
                        .get("models")
                        .and_then(|models| models.as_array())
                        .map(|models| {
                            models
                                .iter()
                                .filter_map(|model| model.get("name").and_then(|name| name.as_str()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        })
                        .unwrap_or_default();
                    let summary = if names.is_empty() { "API responded; no models listed".to_owned() } else { format!("API connected. Models: {names}") };
                    push_log(&logs, &log_path, summary);
                }
                Err(error) => push_log(&logs, &log_path, format!("Ollama API test failed: {error}")),
            }
        });
    }

    /// Local-only check: bridge on 127.0.0.1 plus the Quick Tunnel.
    fn test_bridge_auth(&mut self) {
        self.diagnose_chain(false);
    }

    /// Full check, including the Cloudflare Worker with the Clank World key.
    fn test_worker_api_key(&mut self) {
        if self.worker_api_key.trim().is_empty() {
            self.log("Enter the Clank World API key (the Worker's API_KEY secret) in Settings first.");
            return;
        }
        self.diagnose_chain(true);
    }

    /// Walks the request path hop by hop, the same way Clank World's request
    /// travels, and names the first hop that fails:
    ///
    ///   Clank World --API_KEY--> Worker --X-Bridge-Token--> Quick Tunnel --> bridge.mjs --> Ollama
    ///
    /// A 401 at Clank World can come from the Worker (wrong API_KEY) *or* be
    /// the bridge's 401 passed back through the Worker (Worker BRIDGE_TOKEN
    /// does not match the local token). Those look identical from Clank
    /// World, which is why this was so hard to pin down. This test tells
    /// them apart by also sending a deliberately wrong key and comparing.
    fn diagnose_chain(&mut self, include_worker: bool) {
        let token = self.token.trim().to_owned();
        let api_key = self.worker_api_key.trim().to_owned();
        let local = normalize_base_url(&self.settings.tunnel_target);
        let worker = normalize_base_url(&self.settings.worker_url);
        let tunnel = self.current_tunnel_url();
        let env_name = self.settings.token_env.trim().to_owned();
        let logs = Arc::clone(&self.logs);
        let log_path = self.log_path.clone();
        self.log("── Connection diagnosis started ──");
        thread::spawn(move || {
            let say = |message: String| push_log(&logs, &log_path, message);
            let client = match http_client(12) {
                Ok(client) => client,
                Err(error) => return say(format!("Could not create HTTP client: {error}")),
            };
            if token.is_empty() {
                return say("Stop: the bridge token in Settings is empty.".to_owned());
            }

            // Hop 1: local bridge, using the header the Worker sends.
            let (hop1, detail) = probe_models(&client, &local, "X-Bridge-Token", &token);
            say(format!("1. Local bridge {local} with X-Bridge-Token → {detail}"));
            match hop1 {
                Probe::Ok => {}
                Probe::NoResponse => {
                    return say("   ✗ The bridge is not running or not on that port. Start Bridge, then test again.".to_owned());
                }
                Probe::Rejected => {
                    let (bearer, _) = probe_models(&client, &local, "Authorization", &format!("Bearer {token}"));
                    if bearer == Probe::Ok {
                        return say("   ✗ The bridge accepts Authorization: Bearer but NOT X-Bridge-Token. The Worker sends X-Bridge-Token, so every Worker request fails. Make bridge.mjs accept X-Bridge-Token, or make the Worker send Authorization: Bearer.".to_owned());
                    }
                    return say(format!("   ✗ The running bridge has a DIFFERENT token than Settings. Most likely an old bridge is still running, or bridge.mjs reads a variable other than {env_name}. Click Restart Bridge, then test again."));
                }
                Probe::Unreachable | Probe::Other => {
                    return say("   ✗ The bridge answered, but not with a model list. Check that Ollama is running (Test Ollama API) and read bridge.log.".to_owned());
                }
            }
            say("   ✓ Local bridge and token are good.".to_owned());

            // Hop 2: the public Quick Tunnel straight to the bridge.
            match &tunnel {
                None => say("2. No Quick Tunnel URL found in tunnel.log (tunnel not started by Stratagem). Skipping.".to_owned()),
                Some(url) => {
                    let (hop2, detail) = probe_models(&client, url, "X-Bridge-Token", &token);
                    say(format!("2. Quick Tunnel {url} → {detail}"));
                    if hop2 != Probe::Ok {
                        return say("   ✗ The tunnel is down or still starting. Wait ~15 seconds or restart the tunnel, then copy the new URL into the Worker's BRIDGE_URL.".to_owned());
                    }
                    say("   ✓ Tunnel reaches the bridge.".to_owned());
                }
            }

            if !include_worker {
                return say("Local checks passed. Enter the Clank World key and click Test Worker Key to test the Worker too.".to_owned());
            }

            // Hop 3: the Worker, exactly like Clank World calls it.
            let bearer = format!("Bearer {api_key}");
            let (hop3, detail) = probe_models(&client, &worker, "Authorization", &bearer);
            say(format!("3. Worker {worker}/v1/models with Clank World key → {detail}"));
            match hop3 {
                Probe::Ok => say(format!(
                    "   ✓ Whole chain works. In Clank World use Base URL {worker}/v1 and this exact API key. If Clank World still fails, re-paste the key there (watch for spaces)."
                )),
                Probe::Rejected => {
                    // Who said no? Send a key that is definitely wrong. If the
                    // Worker gives the same answer, it is rejecting our key too.
                    let bogus = format!("Bearer stratagem-wrong-{}", uuid::Uuid::new_v4().simple());
                    let (_, bogus_detail) = probe_models(&client, &worker, "Authorization", &bogus);
                    if bogus_detail == detail {
                        say("   ✗ The Worker rejected the API key itself. The key you entered does not match the Worker's API_KEY secret. Re-set it with: npx wrangler secret put API_KEY (type it, don't pipe it with echo, which adds a newline).".to_owned());
                    } else {
                        say(format!(
                            "   ✗ The API key passed the Worker, but the bridge rejected the Worker's token. The Worker's BRIDGE_TOKEN secret does not match the token in Stratagem. Copy the token from Settings and run: npx wrangler secret put BRIDGE_TOKEN. (Wrong-key response was: {bogus_detail})"
                        ));
                    }
                }
                Probe::Unreachable => say(match &tunnel {
                    Some(url) => format!("   ✗ The Worker cannot reach your PC. Its BRIDGE_URL is probably an old tunnel address. Set BRIDGE_URL to {url} and redeploy the Worker."),
                    None => "   ✗ The Worker cannot reach your PC. Start the tunnel and set the Worker's BRIDGE_URL to the new trycloudflare.com address.".to_owned(),
                }),
                Probe::Other => say("   ✗ Unexpected Worker response. 404 usually means the Worker URL in Settings is wrong.".to_owned()),
                Probe::NoResponse => say("   ✗ Could not reach the Worker at all. Check the Worker URL and your internet connection.".to_owned()),
            }
        });
    }

    fn current_tunnel_url(&self) -> Option<String> {
        let contents = fs::read_to_string(self.logs_dir.join("tunnel.log")).ok()?;
        for line in contents.lines().rev() {
            if let Some(start) = line.find("https://") {
                let tail = &line[start..];
                let end = tail.find(char::is_whitespace).unwrap_or(tail.len());
                let candidate = tail[..end].trim_end_matches(['.', ',', ')']);
                if candidate.contains(".trycloudflare.com") {
                    return Some(candidate.to_owned());
                }
            }
        }
        None
    }

    fn update_status(&mut self) {
        if let Ok((ollama, bridge, _)) = self.status_result.lock().map(|status| *status) {
            self.ollama_online = ollama;
            self.bridge_online = bridge;
        }
        self.tunnel_running = self.process_running("tunnel");

        if self.last_status_check.elapsed() < Duration::from_secs(2)
            || self.status_check_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return;
        }
        self.last_status_check = Instant::now();

        let ollama_url = if self.settings.native_model_enabled {
            self.native_model_url()
        } else {
            self.settings.ollama_url.trim().trim_end_matches('/').to_owned()
        };
        let ollama_is_local = if self.settings.native_model_enabled {
            true
        } else {
            local_ollama_endpoint(&self.settings.ollama_url).is_some()
        };
        let bridge_token = self.token.trim().to_owned();
        let optimizer_model = self.settings.optimizer_model.trim().to_owned();
        let status_result = Arc::clone(&self.status_result);
        let in_flight = Arc::clone(&self.status_check_in_flight);

        // Probe the actual APIs off the UI thread. A TCP listener alone can be
        // an unrelated process and should not make a service appear healthy.
        thread::spawn(move || {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_millis(1500))
                .build();
            let (ollama_online, bridge_online, optimizer_model_available) = match client {
                Ok(client) => {
                    let ollama_online = ollama_is_local && client
                        .get(format!("{ollama_url}/api/version"))
                        .send()
                        .is_ok_and(|response| response.status().is_success());
                    let bridge_response = if bridge_token.is_empty() { None } else {
                        client.get("http://127.0.0.1:11435/v1/models")
                            .header("X-Bridge-Token", bridge_token)
                            .send().ok().filter(|response| response.status().is_success())
                    };
                    let bridge_online = bridge_response.is_some();
                    let optimizer_model_available = bridge_response.and_then(|response| response.text().ok())
                        .map(|body| model_list_contains(&body, &optimizer_model));
                    (ollama_online, bridge_online, optimizer_model_available)
                }
                Err(_) => (false, false, None),
            };
            if let Ok(mut status) = status_result.lock() {
                *status = (ollama_online, bridge_online, optimizer_model_available);
            }
            in_flight.store(false, Ordering::Release);
        });
    }

    fn open_path(path: &Path) {
        #[cfg(windows)]
        {
            let _ = Command::new("explorer.exe").arg(path).spawn();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("xdg-open").arg(path).spawn();
        }
    }

    fn browse_file(current: &str, filter: (&str, &[&str])) -> Option<String> {
        let mut dialog = rfd::FileDialog::new().add_filter(filter.0, filter.1);
        if let Some(parent) = Path::new(current).parent().filter(|path| path.exists()) {
            dialog = dialog.set_directory(parent);
        }
        dialog.pick_file().map(|path| path.to_string_lossy().into_owned())
    }

    fn status_card(ui: &mut egui::Ui, title: &str, value: &str, detail: &str, healthy: bool) {
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(16))
            .show(ui, |ui| {
                ui.set_min_width(190.0);
                ui.horizontal(|ui| {
                    let color = if healthy { GREEN } else { RED };
                    status_dot(ui, color);
                    ui.label(RichText::new(title).size(12.0).strong().color(MUTED));
                });
                ui.add_space(8.0);
                ui.label(RichText::new(value).size(22.0).strong().color(if healthy { GREEN } else { RED }));
                ui.label(RichText::new(detail).size(11.0).color(MUTED));
            });
    }

    fn dashboard(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("The local AI stack, at a glance.").color(MUTED));
        ui.add_space(14.0);

        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(28, 28, 31))
            .stroke(Stroke::new(1.0, Color32::from_rgb(74, 63, 44)))
            .inner_margin(egui::Margin::same(22))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new("STRATAGEM CONTROL").size(10.0).strong().color(ACCENT));
                        ui.add_space(7.0);
                        ui.heading(RichText::new("Your local AI.\nUnder command.").size(25.0).strong());
                        ui.label(RichText::new("Start your model server, bridge, and secure tunnel in one move.").color(MUTED));
                        ui.add_space(12.0);
                        ui.horizontal_wrapped(|ui| {
                            if ui.add_sized([138.0, 38.0], egui::Button::new(RichText::new("START ALL").strong()).fill(Color32::from_rgb(37, 110, 75))).clicked() {
                                self.start_all();
                            }
                            if ui.add_sized([110.0, 38.0], egui::Button::new(RichText::new("STOP ALL").strong()).fill(Color32::from_rgb(83, 43, 46))).clicked() {
                                self.stop_all();
                            }
                        });
                    });
                });
            });

        ui.add_space(14.0);
        ui.horizontal(|ui| {
            ui.heading("Services");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Refresh").clicked() {
                    self.last_status_check = Instant::now() - Duration::from_secs(3);
                }
            });
        });
        ui.columns(3, |columns| {
            Self::status_card(&mut columns[0], "Model API", if self.ollama_online { "Online" } else { "Offline" }, if self.settings.native_model_enabled { "Native Stratagem inference" } else { "Configured Ollama API" }, self.ollama_online);
            Self::status_card(&mut columns[1], "Bridge · 11435", if self.bridge_online { "Online" } else { "Offline" }, "Authenticated API check", self.bridge_online);
            Self::status_card(&mut columns[2], "Cloudflare Tunnel", if self.tunnel_running { "Running" } else { "Stopped" }, "Public connection", self.tunnel_running);
        });
        let optimizer_status = self.status_result.lock().map(|status| status.2).unwrap_or(None);
        let (optimizer_label, optimizer_color) = if self.settings.native_model_enabled {
            ("Bypassed for native target", AMBER)
        } else {
            match optimizer_status {
                Some(true) => ("Available", GREEN),
                Some(false) => ("Not found in bridge model list", AMBER),
                None => ("Unknown · bridge check pending or unavailable", MUTED),
            }
        };
        ui.horizontal(|ui| {
            ui.label(RichText::new("Prompt optimizer model:").strong().color(TEXT));
            ui.label(RichText::new(format!("{} · {optimizer_label}", self.settings.optimizer_model.trim())).color(optimizer_color));
        });

        ui.add_space(14.0);
        ui.columns(2, |columns| {
            egui::Frame::group(columns[0].style())
                .fill(CARD)
                .stroke(Stroke::new(1.0, BORDER))
                .inner_margin(egui::Margin::same(16))
                .show(&mut columns[0], |ui| {
                    ui.heading("Quick actions");
                    ui.label(RichText::new("Start or test a service individually.").color(MUTED).size(12.0));
                    ui.add_space(9.0);
                    if ui.button(if self.settings.native_model_enabled { "Start Native Model" } else { "Start Ollama" }).clicked() { self.start_ollama(); }
                    if ui.button("Start Bridge").clicked() { self.start_bridge(); }
                    if ui.button("Restart Bridge (apply saved token)").clicked() { self.restart_bridge(); }
                    if ui.button("Start Cloudflare Tunnel").clicked() { self.start_tunnel(); }
                    ui.separator();
                    if ui.button(if self.settings.native_model_enabled { "Test Native Model API" } else { "Test Ollama API" }).clicked() { self.test_ollama(); }
                    if ui.button("Test Bridge Token").clicked() { self.test_bridge_auth(); }
                });

            egui::Frame::group(columns[1].style())
                .fill(CARD)
                .stroke(Stroke::new(1.0, BORDER))
                .inner_margin(egui::Margin::same(16))
                .show(&mut columns[1], |ui| {
                    ui.heading("Clank World · Cloudflare Gateway");
                    ui.label(RichText::new("Stable Worker endpoint · OpenAI-compatible API").color(MUTED).size(12.0));
                    ui.add_space(7.0);
                    let base_url = format!("{}/v1", normalize_base_url(&self.settings.worker_url));
                    ui.label("Base URL");
                    ui.label(RichText::new(&base_url).monospace().color(TEXT));
                    if ui.button("Copy Clank World Base URL").clicked() {
                        ui.ctx().copy_text(base_url);
                        self.saved_message = "Cloudflare Worker Base URL copied".to_owned();
                    }
                    ui.add_space(4.0);
                    ui.label(RichText::new("Clank World API Key = the Cloudflare Worker API_KEY secret. The Worker forwards requests to the local bridge using BRIDGE_TOKEN.").color(AMBER).size(11.0));
                });
        });

        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(PANEL)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(13))
            .show(ui, |ui| {
                ui.label(RichText::new("QUICK TUNNEL").strong().color(AMBER));
                ui.label("Cloudflare Quick Tunnel addresses are temporary. If it restarts, update the Worker BRIDGE_URL binding with the new tunnel URL. Clank World itself should keep using the stable workers.dev URL.");
            });
    }

    fn intelligence_page(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Local prompt analysis before requests reach the target model. Original messages and generation parameters are preserved.").color(MUTED));
        ui.add_space(12.0);

        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("Prompt optimization");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.checkbox(&mut self.settings.prompt_optimization, "Enabled");
                    });
                });
                ui.label(RichText::new(if self.settings.native_model_enabled {
                    "Prompt optimization is disabled while the native model is selected. The native checkpoint handles target generation; Ollama-only optimizer calls are bypassed."
                } else {
                    "When enabled, Stratagem asks a local Ollama model for concise supplemental guidance. If analysis fails, the request is forwarded unchanged."
                }).color(MUTED).size(12.0));
                ui.add_space(10.0);
                ui.label("Optimizer model");
                ui.text_edit_singleline(&mut self.settings.optimizer_model);
                ui.label(RichText::new("Use an installed Ollama model tag, for example qwen3.5:9b. This is separate from the model selected by Clank.world.").color(MUTED).size(11.0));
                ui.add_space(8.0);
                ui.label("Optimization profile");
                egui::ComboBox::from_id_salt("stratagem-profile")
                    .selected_text(&self.settings.optimization_profile)
                    .show_ui(ui, |ui| {
                        for profile in ["auto", "roleplay", "coding", "creative", "general"] {
                            ui.selectable_value(&mut self.settings.optimization_profile, profile.to_owned(), profile);
                        }
                    });
                ui.add_space(10.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Save settings").clicked() { self.save_settings(); }
                    if ui.button("Install bundled bridge (backup existing)").clicked() { self.install_bundled_bridge(); }
                    if ui.button("Restart bridge to apply").clicked() { self.restart_bridge(); }
                });
                ui.label(RichText::new("Changes take effect when the bridge is started or restarted.").color(AMBER).size(11.0));
            });

        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Prompt inspector");
                ui.label(RichText::new("Test how Stratagem classifies a prompt and what supplemental guidance it would add. This preview is sent only to your local bridge.").color(MUTED).size(12.0));
                ui.add_space(8.0);
                ui.add(egui::TextEdit::multiline(&mut self.prompt_preview).desired_rows(6).desired_width(f32::INFINITY).hint_text("Paste a prompt or describe the task you want to inspect…"));
                ui.horizontal(|ui| {
                    if ui.button("Analyze prompt").clicked() { self.run_prompt_preview(); }
                    if ui.button("Clear").clicked() {
                        self.prompt_preview.clear();
                        if let Ok(mut value) = self.prompt_preview_result.lock() {
                            *value = "Enter a prompt and run a local preview.".to_owned();
                        }
                    }
                });
                ui.separator();
                ui.label("Analysis result");
                let preview = self.prompt_preview_result.lock().map(|value| value.clone()).unwrap_or_else(|_| "Preview unavailable.".to_owned());
                egui::Frame::group(ui.style())
                    .fill(Color32::from_rgb(8, 12, 18))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(RichText::new(preview).monospace().size(12.0));
                    });
            });
    }

    fn save_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.add_sized([150.0, 36.0], egui::Button::new(RichText::new("SAVE SETTINGS").strong().color(Color32::BLACK)).fill(ACCENT)).clicked() {
                self.save_settings();
            }
            if !self.saved_message.is_empty() {
                ui.label(RichText::new(&self.saved_message).color(MUTED));
            }
        });
    }

    fn model_settings_page(&mut self, ui: &mut egui::Ui) {
        let online = self.chat.server_online.load(Ordering::Acquire);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    status_dot(ui, if online { GREEN } else { RED });
                    ui.label(RichText::new(if online { "Stratagem's model is running" } else { "Stratagem's model is offline" }).size(16.0).strong());
                });
                ui.label(RichText::new(format!("Chat window server: {}", self.chat_server_base())).monospace().size(11.0).color(MUTED));
            });
        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Native Stratagem model");
                ui.label(RichText::new("The chat window talks to this model. It runs a trained Stratagem checkpoint on this PC.").color(MUTED).size(11.0));
                ui.checkbox(&mut self.settings.native_model_autostart, "Start the model when the app opens");
                ui.checkbox(&mut self.settings.native_model_enabled, "Also use it for the bridge and Start All (instead of Ollama)");
                ui.add_space(5.0);
                ui.label("Python executable");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.native_python_path).desired_width(ui.available_width() - 130.0));
                    if ui.button("Browse").clicked()
                        && let Some(path) = Self::browse_file(&self.settings.native_python_path, ("Python executable", &["exe"])) {
                            self.settings.native_python_path = path;
                        }
                });
                ui.label("Repository model directory");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.native_model_dir).desired_width(ui.available_width() - 130.0));
                    if ui.button("Browse folder").clicked()
                        && let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.settings.native_model_dir = path.to_string_lossy().into_owned();
                        }
                });
                ui.label("Trained checkpoint directory");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.native_checkpoint_dir).desired_width(ui.available_width() - 130.0));
                    if ui.button("Browse folder").clicked()
                        && let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.settings.native_checkpoint_dir = path.to_string_lossy().into_owned();
                        }
                });
                ui.horizontal(|ui| {
                    ui.label("Native API port");
                    ui.add(egui::DragValue::new(&mut self.settings.native_model_port).range(1024..=65535));
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Find folders automatically").clicked() {
                        let (checkpoint, model_dir) = detected_native_paths();
                        match (&checkpoint, &model_dir) {
                            (None, None) => self.saved_message = "Couldn't find the training folders on this PC".to_owned(),
                            _ => self.saved_message = "Filled in the folders that were found. Save to keep them.".to_owned(),
                        }
                        if let Some(path) = checkpoint { self.settings.native_checkpoint_dir = path.to_string_lossy().into_owned(); }
                        if let Some(path) = model_dir { self.settings.native_model_dir = path.to_string_lossy().into_owned(); }
                    }
                    if ui.button("Start native model").clicked() { self.start_native_model(); self.chat.last_probe = Instant::now() - Duration::from_secs(10); }
                    if ui.button("Stop native model").clicked() { self.stop_native_model(); }
                    if ui.button("Copy native API URL").clicked() {
                        ui.ctx().copy_text(self.native_model_url());
                        self.saved_message = "Native model API URL copied".to_owned();
                    }
                });
                ui.label(RichText::new("Requires a completed checkpoint containing model.pt, config.json, and tokenizer.json. The server uses CUDA when the selected Python environment has CUDA-enabled PyTorch. It does not install dependencies or start training.").color(AMBER).size(11.0));
            });

        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Chat answers");
                ui.label(RichText::new("How the chat window asks Stratagem for answers.").color(MUTED).size(11.0));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("Longest answer (tokens)");
                    ui.add(egui::Slider::new(&mut self.settings.chat_max_tokens, 16..=512));
                });
                ui.horizontal(|ui| {
                    ui.label("Creativity (temperature)");
                    ui.add(egui::Slider::new(&mut self.settings.chat_temperature, 0.1..=2.0).fixed_decimals(2));
                });
                ui.label(RichText::new("Lower creativity gives steadier, more repetitive answers. Higher gives more varied ones.").size(11.0).color(MUTED));
                ui.add_space(6.0);
                ui.checkbox(&mut self.settings.chat_tools, "Let Stratagem use tools");
                ui.checkbox(&mut self.settings.chat_memory_search, "Let Stratagem search old chats and their files");
                ui.label(RichText::new("It looks them up on this PC with a word search and reads back a few short pieces. Nothing leaves your PC.").size(11.0).color(MUTED));
                ui.add_space(4.0);
                ui.checkbox(&mut self.settings.lookup_enabled, "Look things up before answering");
                ui.label(RichText::new("Before each answer, Stratagem searches your notes in other chats, your old chats (when the box above is ticked) and the folders below, then answers from what it finds and says where it came from. Only the folders you add here are read. It all stays on this PC.").size(11.0).color(MUTED));
                if self.settings.lookup_enabled {
                    let mut remove = None;
                    for (position, folder) in self.settings.lookup_folders.iter().enumerate() {
                        ui.horizontal(|ui| {
                            if ui.small_button("Remove").clicked() {
                                remove = Some(position);
                            }
                            ui.label(RichText::new(folder).size(12.0).monospace().color(TEXT));
                        });
                    }
                    if let Some(position) = remove {
                        self.settings.lookup_folders.remove(position);
                        self.refresh_lookup_folders(true);
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Add folder...").clicked()
                            && let Some(path) = rfd::FileDialog::new().pick_folder() {
                                let folder = path.to_string_lossy().into_owned();
                                if !self.settings.lookup_folders.contains(&folder) {
                                    self.settings.lookup_folders.push(folder);
                                }
                                self.refresh_lookup_folders(true);
                            }
                        if !self.settings.lookup_folders.is_empty() && ui.small_button("Read them again").clicked() {
                            self.refresh_lookup_folders(true);
                        }
                        let status = if self.chat.lookup_reading.load(Ordering::Acquire) {
                            "Reading the folders...".to_owned()
                        } else if self.settings.lookup_folders.is_empty() {
                            "No folders added, so no files are read.".to_owned()
                        } else {
                            let index = self.chat.lookup_index.lock().map(|index| (index.files, index.skipped)).unwrap_or((0, 0));
                            format!("{} text files ready to search{}.", index.0, if index.1 > 0 { format!(" ({} left out: too big or not text)", index.1) } else { String::new() })
                        };
                        ui.label(RichText::new(status).size(11.0).color(MUTED));
                    });
                }
                ui.add_space(4.0);
                ui.checkbox(&mut self.settings.server_stats, "Let Stratagem read this computer's stats");
                ui.label(RichText::new("CPU, memory, disks, sensors and services, as on the Server page. It only reads; nothing leaves your PC.").size(11.0).color(MUTED));
                ui.label(RichText::new("Stratagem can look up and use the calculator, the clock, its notes for each chat, and your MCP tools in Settings > Tools (MCP). Tools set to \"Ask me each time\" ask in the chat first; \"Never allow\" tools are hidden from it.").size(11.0).color(MUTED));
                ui.add_space(6.0);
                let mut learn = self.chat.ratings.use_for_training;
                if ui.checkbox(&mut learn, "Learn from my likes and dislikes").changed() {
                    self.chat.ratings.use_for_training = learn;
                    self.save_ratings();
                }
                ui.label(RichText::new("Press Like or Dislike under an answer. Chat training on this PC practises on the answers you liked and learns to avoid the ones you disliked. Your ratings stay on this PC.").size(11.0).color(MUTED));
                ui.horizontal(|ui| {
                    ui.label(RichText::new(ratings::summary(&self.chat.ratings)).size(11.0).color(MUTED))
                        .on_hover_text(format!("Saved in {}", self.chat.ratings.path().display()));
                    if !self.chat.ratings.ratings.is_empty() && ui.small_button("Forget all ratings").clicked() {
                        self.chat.ratings.clear();
                        self.chat.rating_note = None;
                        self.save_ratings();
                    }
                });
                ui.add_space(6.0);
                ui.label("Instructions sent at the start of every chat (optional)");
                ui.add(egui::TextEdit::multiline(&mut self.settings.chat_system_prompt).desired_rows(3).desired_width(f32::INFINITY).hint_text("For example: You are Stratagem, a helpful assistant for Roblox game makers."));
                ui.add_space(6.0);
                ui.label("Chat server address (leave empty to use the native model above)");
                let default_server = self.native_model_url();
                ui.add(egui::TextEdit::singleline(&mut self.settings.chat_server_url).desired_width(f32::INFINITY).hint_text(default_server));
                ui.label(RichText::new("Any server that speaks the same chat format as Stratagem's own server works here, as long as it runs on your computer.").size(11.0).color(MUTED));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("Chats are saved in {}", self.chat.store.dir().display())).size(11.0).color(MUTED));
                    if ui.small_button("Open folder").clicked() {
                        Self::open_path(self.chat.store.dir());
                    }
                });
            });
        ui.add_space(12.0);
        self.save_bar(ui);
    }

    fn settings_page(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Configure the local executables, gateway URLs, and bridge authentication.").color(MUTED));
        ui.add_space(12.0);

        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Runtime paths");
                ui.add_space(6.0);

                ui.label("bridge.mjs");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.bridge_path).desired_width(ui.available_width() - 130.0));
                    if ui.button("Browse").clicked()
                        && let Some(path) = Self::browse_file(&self.settings.bridge_path, ("JavaScript modules", &["mjs", "js"])) {
                            self.settings.bridge_path = path;
                        }
                });

                ui.add_space(7.0);
                ui.label("Node.js executable");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.node_path).desired_width(ui.available_width() - 130.0));
                    if ui.button("Browse").clicked()
                        && let Some(path) = Self::browse_file(&self.settings.node_path, ("Windows executable", &["exe"])) {
                            self.settings.node_path = path;
                        }
                });

                ui.add_space(7.0);
                ui.label("cloudflared.exe");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.settings.cloudflared_path).desired_width(ui.available_width() - 130.0));
                    if ui.button("Browse").clicked()
                        && let Some(path) = Self::browse_file(&self.settings.cloudflared_path, ("Windows executable", &["exe"])) {
                            self.settings.cloudflared_path = path;
                        }
                });
            });


        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Connection settings");
                ui.add_space(6.0);
                ui.label("Ollama API base URL");
                ui.text_edit_singleline(&mut self.settings.ollama_url);
                ui.add_space(6.0);
                ui.label("Tunnel local target");
                ui.text_edit_singleline(&mut self.settings.tunnel_target);
                ui.add_space(6.0);
                ui.label("Cloudflare Worker URL (used by Clank World)");
                ui.text_edit_singleline(&mut self.settings.worker_url);
                ui.label(RichText::new("Clank World Base URL is this address plus /v1. Do not use the temporary trycloudflare.com URL as Clank World's Base URL.").size(11.0).color(MUTED));
                ui.add_space(6.0);
                ui.label("Bridge token environment variable");
                ui.text_edit_singleline(&mut self.settings.token_env);
                ui.label(RichText::new("Must match the variable name read by bridge.mjs. Usually BRIDGE_TOKEN.").size(11.0).color(MUTED));
                ui.add_space(6.0);
                ui.label("Bridge token");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.token)
                            .password(!self.show_token)
                            .desired_width(ui.available_width() - 190.0),
                    );
                    if ui.button(if self.show_token { "Hide" } else { "Show" }).clicked() {
                        self.show_token = !self.show_token;
                    }
                    if ui.button("Copy token").clicked() && !self.token.trim().is_empty() {
                        ui.ctx().copy_text(self.token.trim().to_owned());
                        self.saved_message = "Bridge token copied to clipboard".to_owned();
                    }
                });
                ui.label(RichText::new("This token is for the local bridge only. It must match the Cloudflare Worker's BRIDGE_TOKEN secret; it is not the Clank World client API key.").size(11.0).color(AMBER));
                ui.horizontal(|ui| {
                    if ui.button("Generate token").clicked() {
                        self.generate_token();
                    }
                    if ui.button("Save encrypted token").clicked() {
                        self.save_token();
                    }
                });
            });

        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(PANEL)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Clank World · Cloudflare Gateway");
                ui.label(RichText::new("Use the stable Worker URL in Clank World, not the temporary Quick Tunnel address.").color(MUTED));
                let base_url = format!("{}/v1", normalize_base_url(&self.settings.worker_url));
                ui.label("Base URL");
                ui.label(RichText::new(&base_url).monospace());
                if ui.button("Copy Clank World Base URL").clicked() {
                    ui.ctx().copy_text(base_url);
                    self.saved_message = "Cloudflare Worker Base URL copied".to_owned();
                }
                ui.label(RichText::new("Clank World API Key = the Cloudflare Worker API_KEY secret.").size(11.0).color(AMBER));
                ui.label("Worker API key test (same key you enter in Clank World)");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.worker_api_key).password(true).desired_width(ui.available_width() - 140.0));
                    if ui.button("Test Worker Key").clicked() { self.test_worker_api_key(); }
                });
                ui.label(RichText::new("Tests every hop: local bridge, Quick Tunnel, then the Worker. It reports exactly which hop fails. The key is kept in memory only, never saved or logged.").size(11.0).color(MUTED));
                ui.label(RichText::new("Bridge Token = Cloudflare Worker BRIDGE_TOKEN. This is sent by the Worker to the local bridge in the X-Bridge-Token header.").size(11.0).color(MUTED));
                if let Some(tunnel) = self.current_tunnel_url() {
                    ui.separator();
                    ui.label("Current Quick Tunnel (Worker BRIDGE_URL)");
                    ui.label(RichText::new(&tunnel).monospace().size(11.0));
                    if ui.button("Copy current tunnel URL").clicked() {
                        ui.ctx().copy_text(tunnel);
                        self.saved_message = "Current Quick Tunnel URL copied".to_owned();
                    }
                }
                if ui.button("Test bridge + tunnel (local only)").clicked() {
                    self.test_bridge_auth();
                }
            });
        ui.add_space(12.0);
        self.save_bar(ui);
        ui.add_space(8.0);
        ui.label(RichText::new("Token storage uses Windows DPAPI and is tied to this Windows user account.").size(11.0).color(MUTED));
    }

    fn activity_page(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Open log folder").clicked() {
                    Self::open_path(&self.logs_dir);
                }
            });
        });
        ui.label(RichText::new("Application events are shown here. Process output is saved to individual log files.").color(MUTED));
        ui.add_space(10.0);

        let mut copy_activity = false;
        egui::Frame::group(ui.style())
            .fill(Color32::from_rgb(8, 12, 18))
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                ui.set_min_height(230.0);
                ui.set_max_height(400.0);
                egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                    if let Ok(entries) = self.logs.lock() {
                        for entry in entries.iter() {
                            ui.label(RichText::new(entry).monospace().size(12.0).color(Color32::from_rgb(190, 204, 222)));
                        }
                    }
                });
            });
        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            copy_activity = ui.button("Copy activity log").clicked();
            for name in ["ollama.log", "bridge.log", "tunnel.log", "stratagem.log"] {
                if ui.button(format!("Open {name}")).clicked() {
                    Self::open_path(&self.logs_dir.join(name));
                }
            }
        });
        if copy_activity
            && let Ok(entries) = self.logs.lock() {
                ui.ctx().copy_text(entries.iter().cloned().collect::<Vec<_>>().join("\n"));
                self.saved_message = "Activity log copied to clipboard".to_owned();
            }
    }
}

impl StratagemApp {
    fn settings_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.image((self.icon_texture.id(), Vec2::splat(36.0)));
            ui.vertical(|ui| {
                ui.label(RichText::new("STRATAGEM").size(16.0).strong().color(TEXT));
                ui.label(RichText::new("SETTINGS").size(9.0).strong().color(ACCENT));
            });
        });
        ui.add_space(14.0);
        if ui.add_sized([ui.available_width(), 38.0], egui::Button::new(RichText::new("<  Back to chat").size(14.0).strong()).fill(CARD)).clicked() {
            self.page = Page::Chat;
        }
        ui.add_space(14.0);
        for tab in SettingsTab::ALL {
            let selected = self.settings_tab == tab;
            let button = egui::Button::new(RichText::new(tab.label()).size(14.0).color(if selected { TEXT } else { Color32::from_rgb(200, 205, 212) }))
                .fill(if selected { Color32::from_rgb(43, 36, 26) } else { Color32::TRANSPARENT })
                .stroke(Stroke::NONE)
                .right_text("");
            if ui.add_sized([ui.available_width(), 34.0], button).clicked() {
                self.settings_tab = tab;
            }
        }
        ui.add_space(18.0);
        ui.label(RichText::new("SERVICES").size(10.0).strong().color(MUTED));
        ui.add_space(6.0);
        let model_online = self.chat.server_online.load(Ordering::Acquire);
        for (label, online) in [
            ("Stratagem model", model_online),
            ("Ollama", self.ollama_online && !self.settings.native_model_enabled),
            ("Bridge", self.bridge_online),
            ("Tunnel", self.tunnel_running),
        ] {
            ui.horizontal(|ui| {
                status_dot(ui, if online { GREEN } else { RED });
                ui.label(RichText::new(label).color(TEXT).size(12.0));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(if online { "READY" } else { "OFF" }).size(9.0).color(if online { GREEN } else { MUTED }));
                });
            });
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.label(RichText::new("Local-first. Your hardware.").size(10.0).color(MUTED));
            ui.label(RichText::new(concat!(env!("CARGO_PKG_VERSION"), " · CHAT EDITION")).size(9.0).color(MUTED));
            ui.separator();
        });
    }

    fn settings_screen(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new(self.settings_tab.label()).size(23.0).strong().color(TEXT));
                ui.label(RichText::new(self.settings_tab.subtitle()).size(11.0).color(MUTED));
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Open data folder").clicked() {
                    Self::open_path(&data_dir());
                }
            });
        });
        ui.add_space(12.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(980.0));
            match self.settings_tab {
                SettingsTab::Model => self.model_settings_page(ui),
                SettingsTab::Training => {
                    let logs = training_root().map(|root| root.join("logs"));
                    if let Some(folder) = training::show(ui, &mut self.training, logs.as_deref()) {
                        Self::open_path(&folder);
                    }
                }
                SettingsTab::Tools => self.tools_settings_page(ui),
                SettingsTab::Server => self.server_settings_page(ui),
                SettingsTab::Share => self.share_settings_page(ui),
                SettingsTab::Connectors => self.dashboard(ui),
                SettingsTab::Intelligence => self.intelligence_page(ui),
                SettingsTab::Advanced => self.settings_page(ui),
                SettingsTab::Updates => self.updates_page(ui),
                SettingsTab::Activity => self.activity_page(ui),
            }
            ui.add_space(18.0);
        });
    }
}

impl eframe::App for StratagemApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.update_status();
        self.balancer_tick(ui.ctx());
        self.update_chat_server_status();
        self.refresh_lookup_folders(false);
        self.scan_models();
        self.poll_stream();
        self.process_tools(&ui.ctx().clone());
        self.take_dropped_files(&ui.ctx().clone());
        ui.ctx().request_repaint_after(Duration::from_millis(800));

        egui::Panel::left("stratagem-sidebar")
            .exact_size(250.0)
            .resizable(false)
            .frame(egui::Frame::NONE.fill(chat_ui::SIDEBAR).inner_margin(egui::Margin::symmetric(14, 16)))
            .show(ui, |ui| match self.page {
                Page::Chat => self.chat_sidebar(ui),
                Page::Settings => self.settings_sidebar(ui),
            });

        match self.page {
            Page::Chat => {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(BG))
                    .show(ui, |ui| self.chat_page(ui));
            }
            Page::Settings => {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(PANEL).inner_margin(egui::Margin::symmetric(26, 18)))
                    .show(ui, |ui| self.settings_screen(ui));
            }
        }
    }
}

fn app_icon() -> egui::IconData {
    let rgba = image::load_from_memory(include_bytes!("../assets/stratagem-icon.png"))
        .expect("embedded Stratagem icon must be valid PNG")
        .to_rgba8();
    egui::IconData {
        rgba: rgba.as_raw().to_vec(),
        width: rgba.width(),
        height: rgba.height(),
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 860.0])
            .with_min_inner_size([980.0, 700.0])
            .with_icon(app_icon()),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        APP_NAME,
        options,
        Box::new(|cc| Ok(Box::new(StratagemApp::new(cc)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_model_is_preferred_once_it_exists() {
        let root = env::temp_dir().join(format!("stratagem-chat-pick-{}", std::process::id()));
        let book = root.join("checkpoints").join("stratagem-60m");
        let chat = root.join("checkpoints").join("stratagem-chat");
        fs::create_dir_all(&book).unwrap();
        fs::write(book.join("model.pt"), b"x").unwrap();
        assert_eq!(preferred_checkpoint(&root), Some(book.clone()));
        assert_eq!(upgraded_checkpoint(&book.to_string_lossy(), &root), None);
        fs::create_dir_all(&chat).unwrap();
        fs::write(chat.join("model.pt"), b"x").unwrap();
        assert_eq!(preferred_checkpoint(&root), Some(chat.clone()));
        assert_eq!(upgraded_checkpoint(&book.to_string_lossy(), &root), Some(chat.clone()));
        assert_eq!(upgraded_checkpoint(r"D:\my\own\model", &root), None);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn word_piece_book_model_is_preferred_over_the_letter_model() {
        let root = env::temp_dir().join(format!("stratagem-bpe-pick-{}", std::process::id()));
        let old = root.join("checkpoints").join("stratagem-60m");
        let new = root.join("checkpoints").join("stratagem-bpe");
        for dir in [&old, &new] {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("model.pt"), b"x").unwrap();
        }
        assert_eq!(preferred_checkpoint(&root), Some(new.clone()));
        assert_eq!(upgraded_checkpoint(&old.to_string_lossy(), &root), Some(new.clone()));
        assert_eq!(upgraded_checkpoint(&new.to_string_lossy(), &root), None);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn native_model_settings_are_backward_compatible() {
        let settings = serde_json::from_str::<Settings>("{}").unwrap();
        assert!(!settings.native_model_enabled);
        assert_eq!(settings.native_model_port, 11436);
        assert!(settings.native_model_dir.is_empty());
        assert!(settings.native_checkpoint_dir.is_empty());
        assert!(settings.check_updates_on_start, "older settings files check for updates by default");
    }

    #[test]
    fn local_ollama_endpoint_accepts_custom_loopback_ports() {
        assert_eq!(local_ollama_endpoint("http://127.0.0.1:11435"), Some(("127.0.0.1".to_owned(), 11435)));
        assert_eq!(local_ollama_endpoint("http://localhost:12345/api"), Some(("localhost".to_owned(), 12345)));
        assert_eq!(local_ollama_endpoint("http://127.0.0.1"), Some(("127.0.0.1".to_owned(), 11434)));
        assert_eq!(local_ollama_endpoint("http://[::1]:11434"), Some(("::1".to_owned(), 11434)));
    }

    #[test]
    fn local_ollama_endpoint_rejects_remote_and_non_http_urls() {
        assert_eq!(local_ollama_endpoint("https://ollama.example.com"), None);
        assert_eq!(local_ollama_endpoint("http://192.0.2.10:11434"), None);
        assert_eq!(local_ollama_endpoint("http://user:pass@127.0.0.1:11434"), None);
        assert_eq!(local_ollama_endpoint("not a URL"), None);
    }

    #[test]
    fn activity_log_rotation_keeps_a_bounded_number_of_backups() {
        let directory = env::temp_dir().join(format!("stratagem-log-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join("activity.log");
        fs::write(&path, "first").unwrap();

        rotate_log_file(&path, 4, 2).unwrap();
        assert!(!path.exists());
        assert_eq!(fs::read_to_string(directory.join("activity.log.1")).unwrap(), "first");

        fs::write(&path, "second").unwrap();
        rotate_log_file(&path, 4, 2).unwrap();
        assert_eq!(fs::read_to_string(directory.join("activity.log.1")).unwrap(), "second");
        assert_eq!(fs::read_to_string(directory.join("activity.log.2")).unwrap(), "first");

        fs::write(&path, "third").unwrap();
        rotate_log_file(&path, 4, 2).unwrap();
        assert_eq!(fs::read_to_string(directory.join("activity.log.1")).unwrap(), "third");
        assert_eq!(fs::read_to_string(directory.join("activity.log.2")).unwrap(), "second");
        assert!(!directory.join("activity.log.3").exists());

        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn base_url_strips_pasted_suffixes() {
        let want = "https://gw.example.workers.dev";
        for raw in [
            "https://gw.example.workers.dev",
            "https://gw.example.workers.dev/",
            " https://gw.example.workers.dev/v1 ",
            "https://gw.example.workers.dev/v1/",
            "https://gw.example.workers.dev/v1/models",
            "https://gw.example.workers.dev/v1/chat/completions",
        ] {
            assert_eq!(normalize_base_url(raw), want, "input: {raw:?}");
        }
        assert_eq!(normalize_base_url("http://127.0.0.1:11435"), "http://127.0.0.1:11435");
    }

    #[test]
    fn bridge_match_handles_slashes_case_and_relative_launch() {
        let configured = r"C:\Users\Ro\Downloads/ollama-gateway-setup/bridge.mjs";
        assert!(command_line_runs_bridge(r#""C:\Program Files\nodejs\node.exe" C:\users\ro\downloads\ollama-gateway-setup\bridge.mjs"#, configured));
        assert!(command_line_runs_bridge("node bridge.mjs", configured));
        assert!(command_line_runs_bridge(r#"node ".\bridge.mjs""#, configured));
        assert!(!command_line_runs_bridge(r#"node "C:\Other\bridge.mjs""#, configured));
        assert!(!command_line_runs_bridge(
            r#"node other.js --bridge-path "C:\Users\Ro\Downloads\ollama-gateway-setup\bridge.mjs""#,
            configured
        ));
        assert!(!command_line_runs_bridge("node server.js", configured));
        assert!(!command_line_runs_bridge("node not-bridge.mjs", configured));
    }

    #[test]
    fn optimizer_model_detection_handles_openai_and_ollama_lists() {
        assert!(model_list_contains(r#"{"data":[{"id":"qwen3.5:9b"}]}"#, "qwen3.5:9b"));
        assert!(model_list_contains(r#"{"models":[{"name":"qwen3.5:9b"}]}"#, "qwen3.5:9b"));
        assert!(model_list_contains(r#"{"data":[{"id":"qwen3.5:9b@sha256:abc"}]}"#, "qwen3.5:9b"));
        assert!(!model_list_contains(r#"{"data":[{"id":"llama3:8b"}]}"#, "qwen3.5:9b"));
        assert!(!model_list_contains("not json", "qwen3.5:9b"));
        assert!(!model_list_contains(r#"{"data":[]}"#, ""));
    }

    #[test]
    fn status_classification() {
        use reqwest::StatusCode;
        assert_eq!(classify(StatusCode::OK), Probe::Ok);
        assert_eq!(classify(StatusCode::UNAUTHORIZED), Probe::Rejected);
        assert_eq!(classify(StatusCode::FORBIDDEN), Probe::Rejected);
        assert_eq!(classify(StatusCode::BAD_GATEWAY), Probe::Unreachable);
        assert_eq!(classify(StatusCode::from_u16(530).unwrap()), Probe::Unreachable);
        assert_eq!(classify(StatusCode::NOT_FOUND), Probe::Other);
    }
}
