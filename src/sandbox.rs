//! `run_python`: Stratagem can run a short Python program in a locked-down
//! sandbox and read its output.
//!
//! What keeps it in the box:
//!
//! - It runs in its own folder per chat (`%LOCALAPPDATA%\ProjectStratagem\sandbox\<chat>`),
//!   with Python's isolated mode (`-I`: no user site-packages, no environment
//!   variables), an empty environment and no input.
//! - A Python audit hook, installed before the program's first line, refuses:
//!   starting other programs, `ctypes` and other ways round the hook, going
//!   online, reading files outside its folder and Python's own install, and
//!   writing anywhere outside its folder.
//! - Writing files (even in its folder) and going online are off unless the
//!   user allowed them for that one run. The app looks at the code first and,
//!   if it seems to need either, always asks, whatever the tool's permission.
//! - It is stopped after `TIMEOUT`, and only the first `MAX_OUTPUT` characters
//!   of its output are kept.
//!
//! This is a restriction layer inside Python, not an operating-system
//! container: a determined program could find a gap. A container (Docker)
//! would need installing on the PC, so it isn't used yet.

use crate::mcp::Permission;
use crate::tools::{Source, ToolSpec};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

pub const TOOL_NAME: &str = "run_python";
pub const TIMEOUT: Duration = Duration::from_secs(10);
pub const MAX_OUTPUT: usize = 3000;
const MAX_CODE: usize = 20_000;

/// The tool as `find_tools` lists it.
pub fn spec(permission: Permission) -> ToolSpec {
    ToolSpec {
        name: TOOL_NAME.to_owned(),
        description: "Run a short Python program and see what it prints.".to_owned(),
        arguments: vec!["code".to_owned()],
        source: Source::Sandbox,
        keywords: "python code program script run execute compute calculate list sort".to_owned(),
        permission,
    }
}

/// What a program seems to want beyond working things out and printing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    pub write: bool,
    pub network: bool,
}

impl Needs {
    pub fn any(self) -> bool {
        self.write || self.network
    }

    /// For the card that asks: "write files in its folder and go online".
    pub fn describe(self) -> String {
        match (self.write, self.network) {
            (true, true) => "write files in its own folder and go online".to_owned(),
            (true, false) => "write files in its own folder".to_owned(),
            (false, true) => "go online".to_owned(),
            (false, false) => "only work things out and print".to_owned(),
        }
    }
}

/// A quick look at the code, to know whether to ask first. The audit hook
/// enforces the rules whatever this finds, so a miss here only means the
/// program is refused instead of asked about.
pub fn needs(code: &str) -> Needs {
    let flat: String = code.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    let write_mode = flat.match_indices("open(").any(|(start, _)| {
        let call: String = flat[start..].chars().take(160).take_while(|char| *char != ')').collect();
        ["'w", "\"w", "'a", "\"a", "'x", "\"x", "+'", "+\"", "mode='w", "mode=\"w", "mode='a", "mode=\"a"]
            .iter()
            .any(|mode| call.contains(mode))
    });
    let write_words = [
        ".write_text(", ".write_bytes(", "mkdir(", "makedirs(", "os.remove(", "os.unlink(", ".unlink(", "rename(",
        "os.replace(", "rmdir(", "rmtree(", "shutil.copy", "shutil.move", ".touch(", "savefig(", "to_csv(",
        "json.dump(",
    ];
    let network_words = [
        "socket", "urllib", "urlopen", "http.client", "requests", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib",
        "open_connection", "webbrowser",
    ];
    Needs {
        write: write_mode || write_words.iter().any(|word| flat.contains(word)),
        network: network_words.iter().any(|word| flat.contains(word)),
    }
}

/// A Python string literal for any text (no quoting tricks can break out).
fn python_literal(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned())
}

/// The script that installs the guard and then runs the program.
pub fn runner_source(folder: &Path, code: &str, allow: Needs) -> String {
    let folder = python_literal(&folder.to_string_lossy());
    let code = python_literal(code);
    let write = if allow.write { "True" } else { "False" };
    let network = if allow.network { "True" } else { "False" };
    format!(
        r#"import os, sys
_FOLDER = {folder}
_ALLOW_WRITE = {write}
_ALLOW_NETWORK = {network}
_CODE = {code}

def _norm(path):
    return os.path.normcase(os.path.realpath(os.fspath(path)))

_HOME = _norm(_FOLDER)
_READABLE = [_HOME] + [_norm(path) for path in {{sys.prefix, sys.base_prefix, sys.exec_prefix}} if path]

def _inside(path, roots):
    if isinstance(path, int) or path is None:
        return True
    try:
        path = _norm(path if os.path.isabs(os.fspath(path)) else os.path.join(_HOME, os.fspath(path)))
    except Exception:
        return False
    return any(path == root or path.startswith(root.rstrip(os.sep) + os.sep) for root in roots)

def _refuse(what):
    raise PermissionError("Stratagem's sandbox blocked this: " + what)

_NO_RUN = ("subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
           "os.startfile", "os.kill", "os.killpg", "_winapi.", "ctypes.", "winreg.", "msvcrt.", "pty.")
_NO_IMPORT = {{"ctypes", "_ctypes", "_winapi", "winreg", "_posixsubprocess", "msvcrt", "pty", "_ssl", "ssl",
               "multiprocessing"}}
_WRITES = {{"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.replace", "os.truncate", "shutil.rmtree",
           "os.chmod", "os.chown", "os.symlink", "os.link", "os.utime", "shutil.copyfile", "shutil.copytree",
           "shutil.move", "shutil.unpack_archive", "os.removexattr", "os.setxattr"}}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

def _check_write(paths):
    if not _ALLOW_WRITE:
        _refuse("writing files (not allowed for this run)")
    for path in paths:
        if isinstance(path, (str, bytes, os.PathLike)) and not _inside(path, [_HOME]):
            _refuse("writing outside its own folder")

def _guard(event, args):
    if event.startswith(_NO_RUN):
        _refuse("starting programs or reaching outside Python (" + event + ")")
    if event == "import" and args and str(args[0]).split(".")[0] in _NO_IMPORT:
        if not (args[0] in ("_ssl", "ssl") and _ALLOW_NETWORK):
            _refuse("using " + str(args[0]))
    if event.startswith("socket.") or event in ("urllib.Request", "http.client.connect", "webbrowser.open"):
        if not _ALLOW_NETWORK:
            _refuse("going online (not allowed for this run)")
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writing = (isinstance(mode, str) and any(char in mode for char in "wax+")) or (
            isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing:
            _check_write([path])
        elif not _inside(path, _READABLE):
            _refuse("reading files outside its own folder")
    elif event in _WRITES:
        _check_write(args[:2])
    elif event in ("os.listdir", "os.scandir", "glob.glob", "os.walk") and args:
        if not _inside(args[0], _READABLE):
            _refuse("looking outside its own folder")

os.chdir(_HOME)
sys.addaudithook(_guard)
exec(compile(_CODE, "program.py", "exec"), {{"__name__": "__main__", "__builtins__": __builtins__}})
"#
    )
}

/// Keeps the first `MAX_OUTPUT` bytes of a pipe and throws the rest away.
fn drain(mut pipe: impl Read + Send + 'static, into: Arc<Mutex<Vec<u8>>>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut buffer = [0u8; 4096];
        while let Ok(count) = pipe.read(&mut buffer) {
            if count == 0 {
                break;
            }
            if let Ok(mut kept) = into.lock() {
                let room = (MAX_OUTPUT + 4).saturating_sub(kept.len());
                kept.extend_from_slice(&buffer[..count.min(room)]);
            }
        }
    })
}

fn shown(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes).replace('\r', "");
    if text.chars().count() > MAX_OUTPUT {
        format!("{}\n(cut: the output was longer than {MAX_OUTPUT} characters)", text.chars().take(MAX_OUTPUT).collect::<String>())
    } else {
        text.trim_end().to_owned()
    }
}

/// The program's folder for a chat (made if it doesn't exist).
pub fn folder_for(root: &Path, chat_id: &str) -> PathBuf {
    let safe: String = chat_id.chars().filter(|char| char.is_ascii_alphanumeric() || *char == '-').take(64).collect();
    root.join(if safe.is_empty() { "chat".to_owned() } else { safe })
}

/// Runs the program and returns what the model reads back.
pub fn run(python: &str, root: &Path, chat_id: &str, code: &str, allow: Needs, timeout: Duration) -> Result<String, String> {
    if code.trim().is_empty() {
        return Err("there was no code to run".to_owned());
    }
    if code.len() > MAX_CODE {
        return Err(format!("the program is too long (more than {MAX_CODE} characters)"));
    }
    if python.trim().is_empty() {
        return Err("no Python is set up (Settings > Model & chat > Python executable)".to_owned());
    }
    let folder = folder_for(root, chat_id);
    fs::create_dir_all(&folder).map_err(|error| format!("couldn't make the sandbox folder: {error}"))?;
    let folder = fs::canonicalize(&folder).unwrap_or(folder);
    // The runner lives beside the folder, not in it, so the program can't change it.
    let runs = root.join(".runs");
    fs::create_dir_all(&runs).map_err(|error| format!("couldn't make the sandbox folder: {error}"))?;
    let script = runs.join(format!("{}.py", uuid::Uuid::new_v4().simple()));
    fs::write(&script, runner_source(&folder, code, allow)).map_err(|error| format!("couldn't write the program: {error}"))?;

    let mut command = Command::new(python.trim());
    command
        .args(["-I", "-B", "-X", "utf8"])
        .arg(&script)
        .current_dir(&folder)
        .env_clear()
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in ["SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP"] {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let child = command.spawn().map_err(|error| format!("couldn't start Python ({}): {error}", python.trim()))?;
    let (status, text) = wait_for(child, timeout, || {});
    let _ = fs::remove_file(&script);
    Ok(result_text(status, text, timeout))
}

/// Reads a started program's output (keeping the first part) until it ends
/// or `timeout` passes; then `on_timeout` runs and the program is killed.
fn wait_for(mut child: Child, timeout: Duration, on_timeout: impl FnOnce()) -> (Option<ExitStatus>, String) {
    let started = Instant::now();
    let output = Arc::new(Mutex::new(Vec::new()));
    let mut readers = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        readers.push(drain(stdout, Arc::clone(&output)));
    }
    if let Some(stderr) = child.stderr.take() {
        readers.push(drain(stderr, Arc::clone(&output)));
    }
    let status = loop {
        if let Ok(Some(status)) = child.try_wait() {
            break Some(status);
        }
        if started.elapsed() >= timeout {
            on_timeout();
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(20));
    };
    for reader in readers {
        let _ = reader.join();
    }
    let text = output.lock().map(|bytes| shown(&bytes)).unwrap_or_default();
    (status, text)
}

fn result_text(status: Option<ExitStatus>, text: String, timeout: Duration) -> String {
    let text = if text.is_empty() { "(it printed nothing)".to_owned() } else { text };
    match status {
        None => format!("Stopped after {} seconds.\n{text}", timeout.as_secs()),
        Some(status) if status.success() => text,
        Some(status) => format!("It stopped with an error (exit code {}).\n{text}", status.code().unwrap_or(-1)),
    }
}

// ---------------------------------------------------------------- Docker

/// The container image programs run in. Getting it is a setup step for the
/// user (`docker pull python:3.12-slim`); the app never downloads it.
pub const IMAGE: &str = "python:3.12-slim";
pub const SHELL_TOOL_NAME: &str = "run_shell";
const CONTAINER_MEMORY: &str = "512m";
const CONTAINER_CPUS: &str = "1";
const CONTAINER_PIDS: &str = "64";

/// The shell-command tool, offered only when Docker is ready.
pub fn shell_spec(permission: Permission) -> ToolSpec {
    ToolSpec {
        name: SHELL_TOOL_NAME.to_owned(),
        description: "Run a shell command in a locked container and see its output.".to_owned(),
        arguments: vec!["command".to_owned()],
        source: Source::Sandbox,
        keywords: "shell command terminal bash sh linux run execute ls grep".to_owned(),
        permission,
    }
}

/// What a shell command seems to want beyond reading and printing.
pub fn shell_needs(command: &str) -> Needs {
    let flat = format!(" {} ", command.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase());
    let writes = [">", " touch ", " mkdir ", " rm ", " rmdir ", " mv ", " cp ", " tee ", "sed -i", " dd ", " truncate ",
                  " chmod ", " ln ", " unzip ", " tar x", " tar -x", " python", " pip "];
    let network = [" curl ", " wget ", " pip ", " apt", " git clone", " git pull", " git fetch", " nc ", " ping ",
                   " ssh ", " scp ", " npm ", " nslookup ", " dig "];
    Needs {
        write: writes.iter().any(|word| flat.contains(word)),
        network: network.iter().any(|word| flat.contains(word)),
    }
}

/// What to run in the container.
#[derive(Clone, Debug, PartialEq)]
pub enum Job {
    Python(String),
    Shell(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum DockerStatus {
    /// No `docker` program found.
    NotInstalled,
    /// Docker is installed but Docker Desktop (its engine) isn't running.
    NotRunning,
    /// Docker runs, but the Python image hasn't been downloaded yet.
    NoImage,
    Ready { version: String },
}

impl DockerStatus {
    pub fn ready(&self) -> bool {
        matches!(self, DockerStatus::Ready { .. })
    }

    /// One plain line for Settings.
    pub fn describe(&self) -> String {
        match self {
            DockerStatus::NotInstalled => "Docker isn't installed, so code runs in the Python sandbox and shell commands are off.".to_owned(),
            DockerStatus::NotRunning => "Docker is installed but not running. Start Docker Desktop. Until then, code runs in the Python sandbox and shell commands are off.".to_owned(),
            DockerStatus::NoImage => format!("Docker is running, but the Python image is missing. Run: docker pull {IMAGE}. Until then, code runs in the Python sandbox and shell commands are off."),
            DockerStatus::Ready { version } => format!("Docker {version} is ready: code and shell commands run in a locked container."),
        }
    }
}

/// The `docker` program: on PATH, or where Docker Desktop puts it on Windows.
pub fn docker_program() -> String {
    #[cfg(windows)]
    {
        for base in [std::env::var_os("ProgramFiles"), Some("C:\\Program Files".into())].into_iter().flatten() {
            let path = PathBuf::from(base).join("Docker").join("Docker").join("resources").join("bin").join("docker.exe");
            if path.is_file() {
                return path.to_string_lossy().into_owned();
            }
        }
    }
    "docker".to_owned()
}

fn quiet(program: &str) -> Command {
    let mut command = Command::new(program);
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    command
}

/// Runs a short docker command; `None` when `docker` can't be started at all.
fn docker_says(docker: &str, args: &[&str], timeout: Duration) -> Option<(bool, String)> {
    let child = quiet(docker).args(args).spawn().ok()?;
    let (status, text) = wait_for(child, timeout, || {});
    Some((status.is_some_and(|status| status.success()), text))
}

/// Is Docker installed, running, and does it have the image? Takes a few seconds at most.
pub fn docker_status(docker: &str) -> DockerStatus {
    let Some((running, version)) = docker_says(docker, &["version", "--format", "{{.Server.Version}}"], Duration::from_secs(15)) else {
        return DockerStatus::NotInstalled;
    };
    if !running || version.trim().is_empty() {
        return DockerStatus::NotRunning;
    }
    match docker_says(docker, &["image", "inspect", "--format", "{{.Id}}", IMAGE], Duration::from_secs(15)) {
        Some((true, _)) => DockerStatus::Ready { version: version.lines().next().unwrap_or("").trim().to_owned() },
        _ => DockerStatus::NoImage,
    }
}

/// The `docker run` arguments: no network unless allowed, memory, CPU and
/// process limits, a read-only system, no Linux capabilities, an unprivileged
/// user, and only the chat's folder mounted (read-only unless writes are allowed).
pub fn docker_args(name: &str, folder: &Path, script: &Path, allow: Needs, job: &Job) -> Vec<String> {
    let mut args: Vec<String> = [
        "run", "--rm", "--name", name, "--pull", "never",
        "--network", if allow.network { "bridge" } else { "none" },
        "--memory", CONTAINER_MEMORY, "--memory-swap", CONTAINER_MEMORY, "--cpus", CONTAINER_CPUS,
        "--pids-limit", CONTAINER_PIDS, "--read-only", "--tmpfs", "/tmp:rw,size=64m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
        "--env", "HOME=/tmp", "--env", "PYTHONIOENCODING=utf-8", "--workdir", "/work",
    ]
    .iter()
    .map(|arg| (*arg).to_owned())
    .collect();
    let mount = |source: &Path, target: &str, read_only: bool| {
        format!("type=bind,source={},target={target}{}", source.to_string_lossy(), if read_only { ",readonly" } else { "" })
    };
    args.push("--mount".to_owned());
    args.push(mount(folder, "/work", !allow.write));
    args.push("--mount".to_owned());
    args.push(mount(script, "/stratagem/program.py", true));
    args.push(IMAGE.to_owned());
    match job {
        Job::Python(_) => args.extend(["python", "-I", "-B", "-X", "utf8", "/stratagem/program.py"].map(str::to_owned)),
        Job::Shell(command) => args.extend(["sh".to_owned(), "-c".to_owned(), command.clone()]),
    }
    args
}

/// Runs a job in a fresh container that is removed afterwards.
pub fn run_in_docker(docker: &str, root: &Path, chat_id: &str, job: &Job, allow: Needs, timeout: Duration) -> Result<String, String> {
    let body = match job {
        Job::Python(code) | Job::Shell(code) => code,
    };
    if body.trim().is_empty() {
        return Err("there was nothing to run".to_owned());
    }
    if body.len() > MAX_CODE {
        return Err(format!("it is too long (more than {MAX_CODE} characters)"));
    }
    let folder = folder_for(root, chat_id);
    fs::create_dir_all(&folder).map_err(|error| format!("couldn't make the sandbox folder: {error}"))?;
    let folder = fs::canonicalize(&folder).unwrap_or(folder);
    #[cfg(unix)]
    if allow.write {
        // The container's user isn't this PC's user, so the folder must be open to it.
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&folder, fs::Permissions::from_mode(0o777));
    }
    let runs = root.join(".runs");
    fs::create_dir_all(&runs).map_err(|error| format!("couldn't make the sandbox folder: {error}"))?;
    let id = uuid::Uuid::new_v4().simple().to_string();
    let script = runs.join(format!("{id}.py"));
    let program = match job {
        Job::Python(code) => runner_source(Path::new("/work"), code, allow),
        Job::Shell(_) => String::new(),
    };
    fs::write(&script, program).map_err(|error| format!("couldn't write the program: {error}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&script, fs::Permissions::from_mode(0o644));
    }
    let name = format!("stratagem-sandbox-{id}");
    let child = quiet(docker)
        .args(docker_args(&name, &folder, &script, allow, job))
        .spawn()
        .map_err(|error| format!("couldn't start Docker: {error}"))?;
    let (status, text) = wait_for(child, timeout, || {
        let _ = quiet(docker).args(["kill", &name]).status();
    });
    let _ = fs::remove_file(&script);
    Ok(result_text(status, text, timeout))
}

/// The job a `run_python` or `run_shell` call asks for, and what it seems to need.
pub fn job_for(tool: &str, arguments: &serde_json::Value) -> (Job, Needs) {
    if tool == SHELL_TOOL_NAME {
        let command = arguments.get("command").and_then(serde_json::Value::as_str).unwrap_or("").to_owned();
        let found = shell_needs(&command);
        (Job::Shell(command), found)
    } else {
        let code = arguments.get("code").and_then(serde_json::Value::as_str).unwrap_or("").to_owned();
        let found = needs(&code);
        (Job::Python(code), found)
    }
}

/// Runs a job the best way this PC allows: in Docker when it's ready,
/// otherwise Python in the Python sandbox (shell commands need Docker).
pub fn run_job(docker_ready: bool, python: &str, root: &Path, chat_id: &str, job: &Job, allow: Needs) -> Result<String, String> {
    if docker_ready {
        return run_in_docker(&docker_program(), root, chat_id, job, allow, TIMEOUT);
    }
    match job {
        Job::Python(code) => run(python, root, chat_id, code, allow, TIMEOUT),
        Job::Shell(_) => Err("shell commands need Docker, which isn't ready on this PC".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_spots_writes_and_network() {
        assert_eq!(needs("print(sum(range(10)))"), Needs::default());
        assert_eq!(needs("text = open('notes.txt').read()"), Needs::default());
        assert!(needs("with open('out.txt', 'w') as f:\n    f.write('hi')").write);
        assert!(needs("open(\"log.txt\", mode=\"a\")").write);
        assert!(needs("from pathlib import Path\nPath('a').write_text('x')").write);
        assert!(needs("import urllib.request\nurllib.request.urlopen('https://example.com')").network);
        assert!(needs("import socket").network);
        assert_eq!(needs("import json, socket\njson.dump({}, open('a.json','w'))").describe(), "write files in its own folder and go online");
    }

    #[test]
    fn runner_quotes_code_safely() {
        let source = runner_source(Path::new("C:\\Users\\me\\sandbox\\abc"), "print(\"\"\"hi\"\"\")\n'''", Needs::default());
        assert!(source.contains(r#"_FOLDER = "C:\\Users\\me\\sandbox\\abc""#));
        assert!(source.contains(r#"_CODE = "print(\"\"\"hi\"\"\")\n'''""#));
        assert!(source.contains("_ALLOW_WRITE = False") && source.contains("_ALLOW_NETWORK = False"));
    }

    #[test]
    fn folder_names_are_safe() {
        assert_eq!(folder_for(Path::new("/s"), "../../etc"), PathBuf::from("/s/etc"));
        assert_eq!(folder_for(Path::new("/s"), "a1b2-c3"), PathBuf::from("/s/a1b2-c3"));
        assert_eq!(folder_for(Path::new("/s"), "///"), PathBuf::from("/s/chat"));
    }

    /// The Python on this machine, for the tests that really run code.
    fn python() -> Option<String> {
        ["python3", "python"].into_iter().map(str::to_owned).find(|name| {
            Command::new(name).arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|status| status.success())
        })
    }

    fn temp_root() -> PathBuf {
        let root = std::env::temp_dir().join(format!("stratagem-sandbox-test-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn programs_run_and_are_kept_in_the_box() {
        let Some(python) = python() else {
            eprintln!("no Python on this machine: the sandbox run tests are left out");
            return;
        };
        let root = temp_root();
        let run = |code: &str, allow: Needs| run(&python, &root, "chat-1", code, allow, TIMEOUT).unwrap();

        assert_eq!(run("print(sum(range(10)))", Needs::default()), "45");
        let blocked = run("open('out.txt', 'w').write('hi')", Needs::default());
        assert!(blocked.contains("blocked this: writing files"), "{blocked}");
        let written = run("open('out.txt', 'w').write('hi')\nprint(open('out.txt').read())", Needs { write: true, network: false });
        assert_eq!(written, "hi");
        assert!(root.join("chat-1").join("out.txt").is_file());
        let outside = run("open('../escape.txt', 'w').write('x')", Needs { write: true, network: false });
        assert!(outside.contains("writing outside its own folder"), "{outside}");
        assert!(!root.join("escape.txt").exists());
        let secret = root.join("secret.txt");
        fs::write(&secret, "private").unwrap();
        let read = run(&format!("print(open({}).read())", python_literal(&secret.to_string_lossy())), Needs::default());
        assert!(read.contains("reading files outside its own folder"), "{read}");
        let program = run("import subprocess\nsubprocess.run(['echo', 'hi'])", Needs::default());
        assert!(program.contains("blocked this"), "{program}");
        let system = run("import os\nos.system('echo hi')", Needs::default());
        assert!(system.contains("blocked this: starting programs"), "{system}");
        let online = run("import socket\nsocket.create_connection(('example.com', 80), timeout=1)", Needs::default());
        assert!(online.contains("blocked this: going online"), "{online}");
        let hooks = run("import ctypes", Needs::default());
        assert!(hooks.contains("blocked this: using ctypes"), "{hooks}");
        let error = run("raise ValueError('nope')", Needs::default());
        assert!(error.starts_with("It stopped with an error") && error.contains("ValueError: nope"), "{error}");
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn shell_needs_spots_writes_and_network() {
        assert_eq!(shell_needs("ls -la && cat notes.txt"), Needs::default());
        assert!(shell_needs("echo hi > out.txt").write);
        assert!(shell_needs("mkdir build").write);
        assert!(shell_needs("curl https://example.com").network);
        let both = shell_needs("pip install requests");
        assert!(both.write && both.network);
    }

    #[test]
    fn container_is_locked_down_unless_allowed() {
        let folder = Path::new("/data/sandbox/chat-1");
        let script = Path::new("/data/sandbox/.runs/abc.py");
        let args = docker_args("box", folder, script, Needs::default(), &Job::Python("print(1)".into()));
        let joined = args.join(" ");
        for part in ["--network none", "--memory 512m", "--memory-swap 512m", "--cpus 1", "--pids-limit 64", "--read-only",
                     "--cap-drop ALL", "no-new-privileges", "--user 65534:65534", "--pull never", "--rm"] {
            assert!(joined.contains(part), "missing {part} in {joined}");
        }
        assert!(joined.contains("type=bind,source=/data/sandbox/chat-1,target=/work,readonly"));
        assert!(joined.contains("target=/stratagem/program.py,readonly"));
        assert!(joined.ends_with(&format!("{IMAGE} python -I -B -X utf8 /stratagem/program.py")));
        let open = docker_args("box", folder, script, Needs { write: true, network: true }, &Job::Shell("ls; echo 'a b'".into()));
        let joined = open.join(" ");
        assert!(joined.contains("--network bridge") && joined.contains("target=/work --mount"));
        assert_eq!(open[open.len() - 3..], ["sh".to_owned(), "-c".to_owned(), "ls; echo 'a b'".to_owned()], "the command stays one argument");
    }

    #[test]
    fn docker_status_reads_plainly_and_a_missing_docker_is_not_installed() {
        assert_eq!(docker_status("/no/such/docker-program"), DockerStatus::NotInstalled);
        assert!(DockerStatus::NoImage.describe().contains("docker pull python:3.12-slim"));
        assert!(DockerStatus::Ready { version: "29.1".into() }.ready());
        assert!(!DockerStatus::NotRunning.ready());
        let (job, found) = job_for(SHELL_TOOL_NAME, &serde_json::json!({"command": "touch a"}));
        assert_eq!((job, found.write), (Job::Shell("touch a".into()), true));
        assert_eq!(job_for(TOOL_NAME, &serde_json::json!({"code": "print(2)"})).0, Job::Python("print(2)".into()));
        let root = temp_root();
        let refused = run_job(false, "python3", &root, "c", &Job::Shell("ls".into()), Needs::default()).unwrap_err();
        assert!(refused.contains("need Docker"));
        fs::remove_dir_all(&root).unwrap();
    }

    /// Runs only where Docker is running and has the image (not on the Windows build machine).
    #[test]
    fn jobs_run_in_a_real_container_when_docker_is_ready() {
        let docker = docker_program();
        if !docker_status(&docker).ready() {
            eprintln!("Docker isn't ready on this machine: the container tests are left out");
            return;
        }
        let root = temp_root();
        let run = |job: Job, allow: Needs| run_in_docker(&docker, &root, "chat-1", &job, allow, Duration::from_secs(30)).unwrap();
        assert_eq!(run(Job::Python("print(6 * 7)".into()), Needs::default()), "42");
        assert_eq!(run(Job::Shell("echo hello && whoami 2>/dev/null || id -u".into()), Needs::default()).lines().next(), Some("hello"));
        let blocked = run(Job::Shell("echo hi > out.txt".into()), Needs::default());
        assert!(blocked.contains("Read-only file system"), "{blocked}");
        let written = run(Job::Shell("echo hi > out.txt && cat out.txt".into()), Needs { write: true, network: false });
        assert_eq!(written, "hi");
        assert!(root.join("chat-1").join("out.txt").is_file());
        let outside = run(Job::Shell("ls /data /home/* 2>&1; cat /etc/hostname > /dev/null; echo done".into()), Needs::default());
        assert!(outside.ends_with("done"));
        let offline = run(Job::Shell("python -c \"import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)\"".into()), Needs::default());
        assert!(offline.starts_with("It stopped with an error"), "{offline}");
        let slow = run_in_docker(&docker, &root, "chat-1", &Job::Shell("sleep 30".into()), Needs::default(), Duration::from_secs(3)).unwrap();
        assert!(slow.starts_with("Stopped after 3 seconds."), "{slow}");
        fs::remove_dir_all(&root).unwrap_or_default();
    }

    #[test]
    fn long_runs_are_stopped_and_long_output_is_cut() {
        let Some(python) = python() else { return };
        let root = temp_root();
        let slow = run(&python, &root, "c", "while True:\n    pass", Needs::default(), Duration::from_millis(1500)).unwrap();
        assert!(slow.starts_with("Stopped after 1 seconds."), "{slow}");
        let long = run(&python, &root, "c", "print('x' * 100000)", Needs::default(), TIMEOUT).unwrap();
        assert!(long.contains("(cut: the output was longer than") && long.chars().count() < MAX_OUTPUT + 100);
        assert!(run(&python, &root, "c", "  ", Needs::default(), TIMEOUT).is_err());
        assert!(run("", &root, "c", "print(1)", Needs::default(), TIMEOUT).unwrap_err().contains("no Python"));
        fs::remove_dir_all(&root).unwrap();
    }
}
