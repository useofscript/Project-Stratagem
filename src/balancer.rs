//! The load balancer: when the server gets busy, it gives the programs that
//! matter (like the Guts & Bolts game server) the CPU first.
//!
//! It is plain rules, not the model: the rules here decide, and Stratagem
//! only reads what they did (`server_stats` part "balancer") and explains it.
//! It is off until the user switches it on, works only inside the limits the
//! user sets on the Server page, and writes every change it makes to
//! `balancer.log` in the app's data folder.
//!
//! What it may do, and nothing else:
//!
//! - lower the priority of the "background" programs the user listed while
//!   the CPU is busy and an "important" program is running, and put it back
//!   when the CPU is calm again;
//! - give the game server's Docker container more or fewer CPUs as games
//!   start and stop, between the user's minimum and maximum.
//!
//! It never stops, starts, kills or restarts anything. Restarts and reboots
//! are server jobs, which always ask in the chat.
//!
//! Players: the Guts & Bolts game server runs each game as its own process
//! (`GutsAndBoltsGameServer --game <id>`) and doesn't publish how many
//! players are on, so the balancer counts running games.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::process::{Command, Stdio};

/// Looks in a row the CPU must be busy before background programs are lowered.
const BUSY_LOOKS: u32 = 2;
/// Looks in a row the CPU must be calm before they're put back.
const CALM_LOOKS: u32 = 3;
/// Seconds between container changes, so it doesn't flip back and forth.
const COOLDOWN_SECS: u64 = 60;
const MAX_LOG: usize = 50;

/// The limits the user sets on the Server page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BalancerSettings {
    pub enabled: bool,
    /// Programs that come first, by name, separated by commas.
    pub important: String,
    /// Programs that may wait when the server is busy.
    pub background: String,
    pub busy_percent: u32,
    pub calm_percent: u32,
    /// The game server's Docker container (empty: no container changes).
    pub game_container: String,
    pub min_cpus: f64,
    pub max_cpus: f64,
    /// Each this many running games gets one more CPU.
    pub games_per_cpu: u32,
}

impl Default for BalancerSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            important: "GutsAndBoltsGameServer".to_owned(),
            background: String::new(),
            busy_percent: 80,
            calm_percent: 50,
            game_container: String::new(),
            min_cpus: 2.0,
            max_cpus: 8.0,
            games_per_cpu: 2,
        }
    }
}

fn names(list: &str) -> Vec<String> {
    list.split(',')
        .map(|name| name.trim().to_lowercase())
        .filter(|name| !name.is_empty())
        .collect()
}

/// Is this program one of the names (ignoring case and a ".exe")?
pub fn matches(list: &str, program: &str) -> bool {
    let program = program.to_lowercase();
    let program = program.trim_end_matches(".exe");
    names(list)
        .iter()
        .any(|name| name.trim_end_matches(".exe") == program)
}

/// One running program, as the balancer sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub pid: u32,
    pub name: String,
    pub command_line: String,
}

/// One look: how busy the CPU is and what's running.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Look {
    pub cpu_busy: Option<f64>,
    pub programs: Vec<Program>,
    pub now_secs: u64,
}

impl Look {
    /// Running Guts & Bolts games: important programs started with `--game`.
    pub fn games(&self, settings: &BalancerSettings) -> u32 {
        self.programs
            .iter()
            .filter(|program| {
                matches(&settings.important, &program.name)
                    && program.command_line.contains("--game")
            })
            .count() as u32
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Lower { pid: u32, name: String },
    Restore { pid: u32, name: String },
    SetCpus { container: String, cpus: f64 },
}

impl Action {
    /// "lowered backup (20)", or with `done` false "lower backup (20)".
    pub fn describe(&self, done: bool) -> String {
        match (self, done) {
            (Action::Lower { name, pid }, true) => {
                format!("lowered {name} ({pid}) so important programs come first")
            }
            (Action::Lower { name, pid }, false) => format!("lower {name} ({pid})"),
            (Action::Restore { name, pid }, _) => format!("put {name} ({pid}) back to normal"),
            (Action::SetCpus { container, cpus }, true) => format!("gave {container} {cpus} CPUs"),
            (Action::SetCpus { container, cpus }, false) => format!("give {container} {cpus} CPUs"),
        }
    }
}

/// What the balancer remembers between looks.
#[derive(Clone, Debug, Default)]
pub struct BalancerState {
    busy_looks: u32,
    calm_looks: u32,
    /// Programs it lowered (pid -> name), to put back later.
    pub lowered: BTreeMap<u32, String>,
    pub container_cpus: Option<f64>,
    last_container_change: u64,
    pub games: u32,
    /// The last failure, so the same one isn't logged every minute.
    last_failure: Option<String>,
    /// The newest changes first, with when they happened.
    pub log: VecDeque<String>,
}

/// CPUs the game container should have for this many games, in half CPUs,
/// never outside the user's limits.
pub fn wanted_cpus(games: u32, settings: &BalancerSettings) -> f64 {
    let per = settings.games_per_cpu.max(1) as f64;
    let low = settings.min_cpus.max(0.5);
    let high = settings.max_cpus.max(low);
    ((low + games as f64 / per) * 2.0)
        .round()
        .clamp(low * 2.0, high * 2.0)
        / 2.0
}

/// The rules: what to change after this look. Changes nothing itself.
pub fn decide(state: &mut BalancerState, look: &Look, settings: &BalancerSettings) -> Vec<Action> {
    let mut actions = Vec::new();
    if !settings.enabled {
        return actions;
    }
    let busy = look.cpu_busy.unwrap_or(0.0);
    let important_running = look
        .programs
        .iter()
        .any(|program| matches(&settings.important, &program.name));
    state.busy_looks = if busy >= settings.busy_percent as f64 {
        state.busy_looks + 1
    } else {
        0
    };
    state.calm_looks = if busy <= settings.calm_percent as f64 || !important_running {
        state.calm_looks + 1
    } else {
        0
    };
    // Forget programs that have stopped by themselves.
    state.lowered.retain(|pid, name| {
        look.programs
            .iter()
            .any(|program| program.pid == *pid && &program.name == name)
    });
    if state.busy_looks >= BUSY_LOOKS && important_running {
        for program in &look.programs {
            let background = matches(&settings.background, &program.name)
                && !matches(&settings.important, &program.name);
            if background && !state.lowered.contains_key(&program.pid) {
                actions.push(Action::Lower {
                    pid: program.pid,
                    name: program.name.clone(),
                });
            }
        }
    } else if state.calm_looks >= CALM_LOOKS {
        for (pid, name) in &state.lowered {
            actions.push(Action::Restore {
                pid: *pid,
                name: name.clone(),
            });
        }
    }
    state.games = look.games(settings);
    let container = settings.game_container.trim();
    if !container.is_empty() && valid_container(container) {
        let want = wanted_cpus(state.games, settings);
        let cooled = look.now_secs >= state.last_container_change + COOLDOWN_SECS
            || state.container_cpus.is_none();
        if state.container_cpus != Some(want) && cooled {
            actions.push(Action::SetCpus {
                container: container.to_owned(),
                cpus: want,
            });
        }
    }
    actions
}

/// A container name docker accepts, and nothing that looks like an option.
pub fn valid_container(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('-')
        && name.len() <= 128
        && name
            .chars()
            .all(|char| char.is_ascii_alphanumeric() || "_.-".contains(char))
}

/// The command for one change (never a shell).
pub fn command_for(action: &Action, windows: bool) -> (String, Vec<String>) {
    match (action, windows) {
        (Action::Lower { pid, .. }, false) => (
            "renice".to_owned(),
            vec!["-n".into(), "10".into(), "-p".into(), pid.to_string()],
        ),
        (Action::Restore { pid, .. }, false) => (
            "renice".to_owned(),
            vec!["-n".into(), "0".into(), "-p".into(), pid.to_string()],
        ),
        (Action::Lower { pid, .. }, true) => (
            "powershell".to_owned(),
            vec![
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-Command".into(),
                format!("(Get-Process -Id {pid}).PriorityClass = 'BelowNormal'"),
            ],
        ),
        (Action::Restore { pid, .. }, true) => (
            "powershell".to_owned(),
            vec![
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-Command".into(),
                format!("(Get-Process -Id {pid}).PriorityClass = 'Normal'"),
            ],
        ),
        (Action::SetCpus { container, cpus }, _) => (
            "docker".to_owned(),
            vec![
                "update".into(),
                "--cpus".into(),
                cpus.to_string(),
                container.clone(),
            ],
        ),
    }
}

fn run(program: &str, args: &[String]) -> Result<(), String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command
        .output()
        .map_err(|error| format!("couldn't start {program}: {error}"))?;
    if output.status.success() {
        Ok(())
    } else {
        let error = String::from_utf8_lossy(&output.stderr)
            .trim()
            .chars()
            .take(120)
            .collect::<String>();
        let plain = error.to_lowercase();
        Err(
            if plain.contains("docker api")
                || plain.contains("docker daemon")
                || plain.contains("docker_engine")
            {
                "Docker isn't running".to_owned()
            } else if plain.contains("no such container") {
                "there's no Docker container with that name".to_owned()
            } else if plain.contains("permission")
                || plain.contains("denied")
                || plain.contains("not permitted")
            {
                "this computer didn't allow it (it needs admin rights)".to_owned()
            } else if error.is_empty() {
                format!("{program} stopped with an error")
            } else {
                error
            },
        )
    }
}

/// Makes the changes, writes each to the log (newest first) and to
/// `log_file`, and remembers what it lowered.
pub fn apply(
    state: &mut BalancerState,
    actions: &[Action],
    now: &str,
    now_secs: u64,
    log_file: Option<&std::path::Path>,
) {
    for action in actions {
        let (program, args) = command_for(action, cfg!(windows));
        let result = run(&program, &args);
        match (&result, action) {
            (Ok(()), Action::Lower { pid, name }) => {
                state.lowered.insert(*pid, name.clone());
            }
            (_, Action::Restore { pid, .. }) => {
                // Put back or not, stop trying: a program that can't be put back stays lower until it restarts.
                state.lowered.remove(pid);
            }
            (Ok(()), Action::SetCpus { cpus, .. }) => {
                state.container_cpus = Some(*cpus);
                state.last_container_change = now_secs;
            }
            (Err(_), Action::SetCpus { .. }) => state.last_container_change = now_secs,
            _ => {}
        }
        let what = match &result {
            Ok(()) => action.describe(true),
            Err(error) => format!("couldn't {} ({error})", action.describe(false)),
        };
        if result.is_err() && state.last_failure.as_deref() == Some(what.as_str()) {
            continue; // already in the log
        }
        state.last_failure = result.is_err().then(|| what.clone());
        let line = format!("{now}: {what}");
        if let Some(path) = log_file {
            use std::io::Write;
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(file, "{line}");
            }
        }
        state.log.push_front(line);
        state.log.truncate(MAX_LOG);
    }
}

/// The balancer's state in a few lines, for the Server page and for
/// `server_stats` part "balancer".
pub fn status(state: &BalancerState, settings: &BalancerSettings) -> String {
    if !settings.enabled {
        return "Balancer: off. Switch it on in Settings > Server.".to_owned();
    }
    let watching: Vec<&str> = settings
        .important
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    let watching = watching.join(", ");
    let mut lines = vec![format!(
        "Balancer: on, putting {watching} first. {} games running.",
        state.games
    )];
    if !state.lowered.is_empty() {
        let lowered: Vec<&str> = state.lowered.values().map(String::as_str).collect();
        lines.push(format!("Waiting while busy: {}.", lowered.join(", ")));
    }
    if let Some(cpus) = state.container_cpus {
        lines.push(format!(
            "{} has {cpus} CPUs (your limits: {} to {}).",
            settings.game_container.trim(),
            settings.min_cpus,
            settings.max_cpus
        ));
    }
    match state.log.front() {
        Some(last) => lines.push(format!("Last change: {last}")),
        None => lines.push("No changes yet.".to_owned()),
    }
    lines.join("\n")
}

/// Every running program with its command line (Linux `/proc`, Windows CIM).
pub fn list_programs() -> Vec<Program> {
    let mut found = Vec::new();
    if cfg!(target_os = "linux") {
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return found;
        };
        for entry in entries.flatten() {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<u32>().ok())
            else {
                continue;
            };
            let command = std::fs::read(entry.path().join("cmdline")).unwrap_or_default();
            let parts: Vec<String> = command
                .split(|byte| *byte == 0)
                .filter(|part| !part.is_empty())
                .map(|part| String::from_utf8_lossy(part).into_owned())
                .collect();
            let comm = std::fs::read_to_string(entry.path().join("comm"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            let name = parts
                .first()
                .and_then(|first| first.rsplit(['/', '\\']).next())
                .filter(|name| name.starts_with(&comm))
                .map(str::to_owned)
                .unwrap_or(comm);
            if !name.is_empty() {
                found.push(Program {
                    pid,
                    name,
                    command_line: parts.join(" "),
                });
            }
        }
    } else if cfg!(windows) {
        let script = "Get-CimInstance Win32_Process | ForEach-Object { @{pid=[uint32]$_.ProcessId; name=$_.Name; cmd=[string]$_.CommandLine} } | ConvertTo-Json -Compress";
        let mut command = Command::new("powershell");
        command
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000);
        }
        if let Ok(output) = command.output() {
            if let Ok(serde_json::Value::Array(items)) =
                serde_json::from_slice::<serde_json::Value>(&output.stdout)
            {
                for item in items {
                    let pid = item
                        .get("pid")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0) as u32;
                    let name = item
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let command_line = item
                        .get("cmd")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    found.push(Program {
                        pid,
                        name,
                        command_line,
                    });
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(pid: u32, name: &str, command_line: &str) -> Program {
        Program {
            pid,
            name: name.into(),
            command_line: command_line.into(),
        }
    }

    fn settings() -> BalancerSettings {
        BalancerSettings {
            enabled: true,
            background: "backup, jellyfin".into(),
            game_container: "gnb".into(),
            ..BalancerSettings::default()
        }
    }

    fn look(busy: f64, games: u32, now: u64) -> Look {
        let mut programs = vec![
            program(
                10,
                "GutsAndBoltsGameServer",
                "GutsAndBoltsGameServer --slots 8",
            ),
            program(20, "backup", "backup --all"),
            program(30, "jellyfin", "jellyfin"),
            program(40, "sshd", "sshd"),
        ];
        for game in 0..games {
            programs.push(program(
                100 + game,
                "GutsAndBoltsGameServer",
                &format!("GutsAndBoltsGameServer --game g{game} --max 12"),
            ));
        }
        Look {
            cpu_busy: Some(busy),
            programs,
            now_secs: now,
        }
    }

    #[test]
    fn off_means_nothing_changes() {
        let mut state = BalancerState::default();
        assert!(decide(&mut state, &look(99.0, 6, 0), &BalancerSettings::default()).is_empty());
        assert_eq!(
            status(&state, &BalancerSettings::default()),
            "Balancer: off. Switch it on in Settings > Server."
        );
    }

    #[test]
    fn busy_lowers_background_programs_and_calm_puts_them_back() {
        let settings = BalancerSettings {
            game_container: String::new(),
            ..settings()
        };
        let mut state = BalancerState::default();
        assert!(
            decide(&mut state, &look(95.0, 2, 0), &settings).is_empty(),
            "one busy look isn't enough"
        );
        let actions = decide(&mut state, &look(95.0, 2, 10), &settings);
        assert_eq!(
            actions,
            [
                Action::Lower {
                    pid: 20,
                    name: "backup".into()
                },
                Action::Lower {
                    pid: 30,
                    name: "jellyfin".into()
                }
            ]
        );
        for action in &actions {
            if let Action::Lower { pid, name } = action {
                state.lowered.insert(*pid, name.clone());
            }
        }
        assert!(
            decide(&mut state, &look(95.0, 2, 20), &settings).is_empty(),
            "already lowered"
        );
        assert!(decide(&mut state, &look(40.0, 2, 30), &settings).is_empty());
        assert!(decide(&mut state, &look(40.0, 2, 40), &settings).is_empty());
        let back = decide(&mut state, &look(40.0, 2, 50), &settings);
        assert_eq!(back.len(), 2);
        assert!(matches!(back[0], Action::Restore { pid: 20, .. }));
        // sshd and the game server are never touched.
        assert!(
            back.iter()
                .chain(actions.iter())
                .all(|action| !action.describe(true).contains("sshd")
                    && !action.describe(true).contains("GutsAndBolts"))
        );
    }

    #[test]
    fn nothing_is_lowered_when_no_important_program_runs() {
        let mut state = BalancerState::default();
        let quiet = Look {
            cpu_busy: Some(99.0),
            programs: vec![program(20, "backup", "backup")],
            now_secs: 0,
        };
        decide(&mut state, &quiet, &settings());
        assert!(
            decide(&mut state, &quiet, &settings())
                .iter()
                .all(|action| !matches!(action, Action::Lower { .. }))
        );
    }

    #[test]
    fn container_cpus_follow_games_inside_the_limits() {
        let settings = settings();
        assert_eq!(wanted_cpus(0, &settings), 2.0);
        assert_eq!(wanted_cpus(3, &settings), 3.5);
        assert_eq!(wanted_cpus(40, &settings), 8.0);
        let mut state = BalancerState::default();
        let first = decide(&mut state, &look(30.0, 4, 1000), &settings);
        assert_eq!(
            first,
            [Action::SetCpus {
                container: "gnb".into(),
                cpus: 4.0
            }]
        );
        state.container_cpus = Some(4.0);
        state.last_container_change = 1000;
        assert!(
            decide(&mut state, &look(30.0, 8, 1030), &settings).is_empty(),
            "cooling down"
        );
        assert_eq!(
            decide(&mut state, &look(30.0, 8, 1061), &settings),
            [Action::SetCpus {
                container: "gnb".into(),
                cpus: 6.0
            }]
        );
        let unsafe_name = BalancerSettings {
            game_container: "--privileged".into(),
            ..settings
        };
        assert!(
            decide(
                &mut BalancerState::default(),
                &look(30.0, 8, 0),
                &unsafe_name
            )
            .is_empty()
        );
    }

    #[test]
    fn commands_are_small_and_never_a_shell() {
        assert_eq!(
            command_for(
                &Action::Lower {
                    pid: 20,
                    name: "backup".into()
                },
                false
            ),
            (
                "renice".into(),
                vec!["-n".into(), "10".into(), "-p".into(), "20".into()]
            )
        );
        assert_eq!(
            command_for(
                &Action::SetCpus {
                    container: "gnb".into(),
                    cpus: 3.5
                },
                false
            )
            .1,
            ["update", "--cpus", "3.5", "gnb"]
        );
        assert!(
            command_for(
                &Action::Restore {
                    pid: 7,
                    name: "x".into()
                },
                true
            )
            .1[3]
                .ends_with("'Normal'")
        );
        assert!(matches(
            "GutsAndBoltsGameServer",
            "GutsAndBoltsGameServer.exe"
        ));
        assert!(!matches("backup", "backups"));
    }

    #[test]
    fn every_change_is_logged() {
        let mut state = BalancerState::default();
        let file =
            std::env::temp_dir().join(format!("stratagem-balancer-{}.log", std::process::id()));
        let _ = std::fs::remove_file(&file);
        // A pid that doesn't exist, so renice fails without touching anything real.
        apply(
            &mut state,
            &[Action::Lower {
                pid: 999_999_99,
                name: "ghost".into(),
            }],
            "14:05",
            0,
            Some(&file),
        );
        let written = std::fs::read_to_string(&file).unwrap_or_default();
        let _ = std::fs::remove_file(&file);
        assert!(state.log[0].starts_with("14:05: "), "{:?}", state.log);
        assert!(written.contains("ghost"));
        assert!(
            state.lowered.is_empty(),
            "a change that failed isn't remembered"
        );
        apply(
            &mut state,
            &[Action::Lower {
                pid: 999_999_99,
                name: "ghost".into(),
            }],
            "14:06",
            0,
            None,
        );
        assert_eq!(state.log.len(), 1, "the same failure isn't logged twice");
        let on = BalancerSettings {
            enabled: true,
            ..BalancerSettings::default()
        };
        assert!(status(&state, &on).contains("Last change: 14:05"));
    }

    #[test]
    fn status_reads_like_the_practice_chats() {
        // The same words as server_practice.balancer_status (model/tests/test_server_practice.py).
        let on = BalancerSettings {
            enabled: true,
            game_container: "gnb".into(),
            ..BalancerSettings::default()
        };
        let mut state = BalancerState {
            games: 3,
            container_cpus: Some(3.5),
            ..BalancerState::default()
        };
        state.lowered.insert(20, "backup".into());
        state
            .log
            .push_front("Dec 29 14:05: gave gnb 3.5 CPUs".into());
        assert_eq!(
            status(&state, &on),
            "Balancer: on, putting GutsAndBoltsGameServer first. 3 games running.\nWaiting while busy: backup.\ngnb has 3.5 CPUs (your limits: 2 to 8).\nLast change: Dec 29 14:05: gave gnb 3.5 CPUs"
        );
        let quiet = BalancerState::default();
        assert_eq!(
            status(&quiet, &on),
            "Balancer: on, putting GutsAndBoltsGameServer first. 0 games running.\nNo changes yet."
        );
    }

    #[test]
    fn this_computers_programs_can_be_listed() {
        if cfg!(target_os = "linux") {
            let programs = list_programs();
            assert!(
                programs
                    .iter()
                    .any(|program| program.pid == std::process::id())
            );
        }
    }
}
