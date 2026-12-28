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
    process::{Command, Stdio},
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
    let started = Instant::now();
    let mut child = command.spawn().map_err(|error| format!("couldn't start Python ({}): {error}", python.trim()))?;
    let output = Arc::new(Mutex::new(Vec::new()));
    let readers = [
        drain(child.stdout.take().expect("piped stdout"), Arc::clone(&output)),
        drain(child.stderr.take().expect("piped stderr"), Arc::clone(&output)),
    ];
    let status = loop {
        if let Ok(Some(status)) = child.try_wait() {
            break Some(status);
        }
        if started.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(20));
    };
    for reader in readers {
        let _ = reader.join();
    }
    let _ = fs::remove_file(&script);
    let text = output.lock().map(|bytes| shown(&bytes)).unwrap_or_default();
    let text = if text.is_empty() { "(it printed nothing)".to_owned() } else { text };
    Ok(match status {
        None => format!("Stopped after {} seconds.\n{text}", timeout.as_secs()),
        Some(status) if status.success() => text,
        Some(status) => format!("It stopped with an error (exit code {}).\n{text}", status.code().unwrap_or(-1)),
    })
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
