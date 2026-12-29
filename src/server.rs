//! `server_stats`: Stratagem reads the stats of the computer it runs on (a
//! home server such as a Dell PowerEdge, or this PC) and reports them.
//!
//! It only reads, so it runs without asking. Everything stays on this
//! computer: nothing is sent anywhere.
//!
//! - Linux: `/proc` (CPU, memory, uptime, network, software RAID), the
//!   `/sys/class/hwmon` sensors (temperatures, fans), `df` (disks) and
//!   `systemctl` (services).
//! - Windows: one PowerShell command that reads Windows' own counters (CIM).
//!   Windows doesn't show temperatures or fans to normal programs.
//!
//! The answer is a few short lines in the same words the practice chats use
//! (`model/stratagem_model/server_practice.py`); the golden file
//! `model/tests/fixtures/server_stats_golden.json` keeps the two in step.

use crate::mcp::Permission;
use crate::tools::{Source, ToolSpec};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

pub const STATS_TOOL: &str = "server_stats";
/// The parts `server_stats` can report. Anything else gets the summary.
#[cfg_attr(not(test), allow(dead_code))]
pub const PARTS: [&str; 12] = [
    "summary",
    "cpu",
    "memory",
    "disks",
    "raid",
    "temps",
    "fans",
    "power",
    "network",
    "services",
    "uptime",
    "processes",
];
/// Busiest programs kept in one look.
const MAX_PROCESSES: usize = 5;
/// A temperature (C) from here on is called hot.
const HOT: f64 = 80.0;
/// A disk this full (percent) or more is called nearly full.
const NEARLY_FULL: u64 = 90;
const MAX_LISTED: usize = 5;
const COMMAND_TIMEOUT: Duration = Duration::from_secs(8);

/// The tool as `find_tools` lists it.
pub fn stats_spec() -> ToolSpec {
    ToolSpec {
        name: STATS_TOOL.to_owned(),
        description: "Read this server's stats: CPU, memory, disks, temps, fans.".to_owned(),
        arguments: vec!["part".to_owned()],
        source: Source::Server,
        keywords: "server stats status health check cpu processor load memory ram disk disks storage drive raid temperature temp temps heat hot fan fans power watt watts psu uptime network service services process processes program programs running task tasks top usage balancer balance"
            .to_owned(),
        permission: Permission::Allow,
    }
}

/// One sensor reading, with its health where the hardware reports it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sensor {
    pub name: String,
    pub value: f64,
    #[serde(default)]
    pub health: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Disk {
    pub mount: String,
    pub used_kb: u64,
    pub total_kb: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Nic {
    pub name: String,
    pub rx_bytes: u64,
    pub tx_bytes: u64,
}

/// One running program: how much CPU (percent of one core, like `top`)
/// and memory it uses.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Process {
    pub name: String,
    pub pid: u32,
    pub cpu: f64,
    pub memory_kb: u64,
}

/// A RAID set or storage controller: its name, health and a short detail.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Raid {
    pub name: String,
    pub health: String,
    #[serde(default)]
    pub detail: String,
}

/// Everything one look at the server found. Missing parts stay empty.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    pub host: String,
    pub os: String,
    pub cpu_name: String,
    pub cpu_threads: u32,
    pub cpu_busy: Option<f64>,
    pub load: Option<f64>,
    pub memory_used_kb: Option<u64>,
    pub memory_total_kb: Option<u64>,
    pub disks: Vec<Disk>,
    pub raid: Vec<Raid>,
    pub temps: Vec<Sensor>,
    pub fans: Vec<Sensor>,
    pub power_watts: Option<f64>,
    pub psus: Vec<Sensor>,
    pub power_state: String,
    pub health: String,
    pub uptime_secs: Option<u64>,
    pub network: Vec<Nic>,
    pub services_running: Option<u32>,
    pub services_failed: Vec<String>,
    /// The busiest programs, busiest first.
    pub processes: Vec<Process>,
    /// Where the hardware parts came from, like "iDRAC".
    pub hardware_from: String,
}

// --------------------------------------------------------------------------
// The words Stratagem reads (kept in step with server_practice.py)
// --------------------------------------------------------------------------

/// 120 GB, 7.3 TB, 512 MB.
pub fn size(kb: u64) -> String {
    let gb = kb as f64 / (1024.0 * 1024.0);
    if gb >= 1024.0 {
        format!("{:.1} TB", gb / 1024.0)
    } else if gb >= 100.0 {
        format!("{gb:.0} GB")
    } else if gb >= 1.0 {
        format!("{gb:.1} GB")
    } else {
        format!("{:.0} MB", kb as f64 / 1024.0)
    }
}

fn percent(used: u64, total: u64) -> u64 {
    if total == 0 {
        0
    } else {
        (used * 100 + total / 2) / total
    }
}

/// "3 days, 4 hours", "2 hours, 5 minutes", "12 minutes".
pub fn duration(seconds: u64) -> String {
    let (days, hours, minutes) = (
        seconds / 86_400,
        seconds % 86_400 / 3600,
        seconds % 3600 / 60,
    );
    let plural = |n: u64, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
    if days > 0 {
        format!("{}, {}", plural(days, "day"), plural(hours, "hour"))
    } else if hours > 0 {
        format!("{}, {}", plural(hours, "hour"), plural(minutes, "minute"))
    } else {
        plural(minutes, "minute")
    }
}

fn ok(health: &str) -> bool {
    health.is_empty() || health.eq_ignore_ascii_case("ok")
}

fn listed(items: Vec<String>) -> String {
    if items.len() > MAX_LISTED {
        let more = items.len() - MAX_LISTED;
        format!("{}, and {more} more", items[..MAX_LISTED].join(", "))
    } else {
        items.join(", ")
    }
}

fn not_here(what: &str) -> String {
    let them = if what == "Power" { "it" } else { "them" };
    format!("{what}: not available here. Set up iDRAC in Settings > Server to read {them}.")
}

fn cpu_line(stats: &Stats) -> String {
    let mut parts = Vec::new();
    if let Some(busy) = stats.cpu_busy {
        parts.push(format!("{busy:.0}% busy"));
    }
    if let Some(load) = stats.load {
        parts.push(format!("load {load:.2}"));
    }
    if stats.cpu_threads > 0 {
        parts.push(format!("{} threads", stats.cpu_threads));
    }
    if parts.is_empty() {
        return "CPU: couldn't read it.".to_owned();
    }
    let name = if stats.cpu_name.is_empty() {
        String::new()
    } else {
        format!(" ({})", stats.cpu_name)
    };
    format!("CPU: {}{name}", parts.join(", "))
}

fn memory_line(stats: &Stats) -> String {
    match (stats.memory_used_kb, stats.memory_total_kb) {
        (Some(used), Some(total)) if total > 0 => {
            format!(
                "Memory: {} of {} used ({}%)",
                size(used),
                size(total),
                percent(used, total)
            )
        }
        _ => "Memory: couldn't read it.".to_owned(),
    }
}

fn disks_line(stats: &Stats) -> String {
    if stats.disks.is_empty() {
        return "Disks: couldn't read them.".to_owned();
    }
    let items = stats
        .disks
        .iter()
        .map(|disk| {
            format!(
                "{} {} of {} used ({}%)",
                disk.mount,
                size(disk.used_kb),
                size(disk.total_kb),
                percent(disk.used_kb, disk.total_kb)
            )
        })
        .collect();
    format!("Disks: {}", listed(items))
}

fn raid_line(stats: &Stats) -> String {
    if stats.raid.is_empty() {
        return "RAID: none found. Hardware RAID (PERC) shows once iDRAC is set up in Settings > Server.".to_owned();
    }
    let items = stats
        .raid
        .iter()
        .map(|raid| {
            let health = if raid.health.is_empty() {
                "OK"
            } else {
                &raid.health
            };
            if raid.detail.is_empty() {
                format!("{} {health}", raid.name)
            } else {
                format!("{} {health} ({})", raid.name, raid.detail)
            }
        })
        .collect();
    format!("RAID: {}", listed(items))
}

fn temps_line(stats: &Stats) -> String {
    if stats.temps.is_empty() {
        return not_here("Temps");
    }
    let mut temps = stats.temps.clone();
    temps.sort_by(|a, b| b.value.total_cmp(&a.value));
    let items = temps
        .iter()
        .map(|temp| format!("{} {:.0} C", temp.name, temp.value))
        .collect();
    format!("Temps: {}", listed(items))
}

fn fans_line(stats: &Stats) -> String {
    if stats.fans.is_empty() {
        return not_here("Fans");
    }
    let low = stats
        .fans
        .iter()
        .map(|fan| fan.value)
        .fold(f64::INFINITY, f64::min);
    let high = stats.fans.iter().map(|fan| fan.value).fold(0.0, f64::max);
    let bad: Vec<String> = stats
        .fans
        .iter()
        .filter(|fan| !ok(&fan.health))
        .map(|fan| format!("{} {}", fan.name, fan.health))
        .collect();
    let speed = if low == high {
        format!("{low:.0} RPM")
    } else {
        format!("{low:.0} to {high:.0} RPM")
    };
    let count = stats.fans.len();
    let fans = if count == 1 {
        "1 fan".to_owned()
    } else {
        format!("{count} fans")
    };
    let state = if bad.is_empty() {
        "all OK".to_owned()
    } else {
        listed(bad)
    };
    format!("Fans: {fans}, {speed}, {state}")
}

fn power_line(stats: &Stats) -> String {
    let mut parts = Vec::new();
    if let Some(watts) = stats.power_watts {
        parts.push(format!("{watts:.0} W now"));
    }
    for psu in &stats.psus {
        parts.push(format!(
            "{} {}",
            psu.name,
            if psu.health.is_empty() {
                "OK"
            } else {
                &psu.health
            }
        ));
    }
    if !stats.power_state.is_empty() {
        parts.push(format!("server is {}", stats.power_state));
    }
    if parts.is_empty() {
        return not_here("Power");
    }
    format!("Power: {}", parts.join(", "))
}

fn network_line(stats: &Stats) -> String {
    if stats.network.is_empty() {
        return "Network: couldn't read it.".to_owned();
    }
    let items = stats
        .network
        .iter()
        .map(|nic| {
            format!(
                "{} {} in, {} out",
                nic.name,
                size(nic.rx_bytes / 1024),
                size(nic.tx_bytes / 1024)
            )
        })
        .collect();
    format!("Network since start: {}", listed(items))
}

fn services_line(stats: &Stats) -> String {
    let running = stats
        .services_running
        .map(|count| format!("{count} running, "))
        .unwrap_or_default();
    match stats.services_failed.len() {
        0 if stats.services_running.is_none() => "Services: couldn't read them.".to_owned(),
        0 => format!("Services: {running}none failed"),
        count => format!(
            "Services: {running}{count} failed: {}",
            listed(stats.services_failed.clone())
        ),
    }
}

fn processes_line(stats: &Stats) -> String {
    if stats.processes.is_empty() {
        return "Programs: couldn't read them.".to_owned();
    }
    let items: Vec<String> = stats
        .processes
        .iter()
        .take(MAX_LISTED)
        .map(|process| {
            format!(
                "{} {:.0}% CPU, {}",
                process.name,
                process.cpu,
                size(process.memory_kb)
            )
        })
        .collect();
    format!("Busiest programs: {}", items.join("; "))
}

fn uptime_line(stats: &Stats) -> String {
    match stats.uptime_secs {
        Some(seconds) => format!("Up for {}", duration(seconds)),
        None => "Uptime: couldn't read it.".to_owned(),
    }
}

/// Things worth the user's attention, in plain words.
pub fn warnings(stats: &Stats) -> Vec<String> {
    let mut found = Vec::new();
    if !ok(&stats.health) {
        found.push(format!("overall health is {}", stats.health));
    }
    for temp in &stats.temps {
        if temp.value >= HOT || !ok(&temp.health) {
            found.push(format!("{} is hot ({:.0} C)", temp.name, temp.value));
        }
    }
    for fan in stats.fans.iter().filter(|fan| !ok(&fan.health)) {
        found.push(format!("{} is {}", fan.name, fan.health));
    }
    for psu in stats.psus.iter().filter(|psu| !ok(&psu.health)) {
        found.push(format!("{} is {}", psu.name, psu.health));
    }
    for raid in stats.raid.iter().filter(|raid| !ok(&raid.health)) {
        found.push(format!("{} is {}", raid.name, raid.health));
    }
    for disk in &stats.disks {
        let full = percent(disk.used_kb, disk.total_kb);
        if full >= NEARLY_FULL {
            found.push(format!("{} is {full}% full", disk.mount));
        }
    }
    if let (Some(used), Some(total)) = (stats.memory_used_kb, stats.memory_total_kb) {
        if total > 0 && percent(used, total) >= NEARLY_FULL {
            found.push(format!("memory is {}% used", percent(used, total)));
        }
    }
    match stats.services_failed.len() {
        0 => {}
        1 => found.push(format!("1 service failed ({})", stats.services_failed[0])),
        count => found.push(format!("{count} services failed")),
    }
    found
}

fn header(stats: &Stats) -> String {
    match (stats.host.is_empty(), stats.os.is_empty()) {
        (false, false) => format!("Server {} ({}):", stats.host, stats.os),
        (false, true) => format!("Server {}:", stats.host),
        (true, false) => format!("Server ({}):", stats.os),
        (true, true) => "Server:".to_owned(),
    }
}

/// What `server_stats` answers for one part (or the summary).
pub fn report(stats: &Stats, part: &str) -> String {
    let part = part.trim().to_lowercase();
    let line = match part.as_str() {
        "cpu" | "processor" | "load" => Some(cpu_line(stats)),
        "memory" | "ram" => Some(memory_line(stats)),
        "disks" | "disk" | "storage" => Some(disks_line(stats)),
        "raid" => Some(raid_line(stats)),
        "temps" | "temp" | "temperature" | "temperatures" => Some(temps_line(stats)),
        "fans" | "fan" => Some(fans_line(stats)),
        "power" | "psu" => Some(power_line(stats)),
        "network" | "net" => Some(network_line(stats)),
        "services" | "service" => Some(services_line(stats)),
        "uptime" => Some(uptime_line(stats)),
        "processes" | "process" | "programs" | "top" => Some(processes_line(stats)),
        _ => None,
    };
    if let Some(line) = line {
        return line;
    }
    let mut lines = vec![
        header(stats),
        cpu_line(stats),
        memory_line(stats),
        disks_line(stats),
    ];
    if !stats.raid.is_empty() {
        lines.push(raid_line(stats));
    }
    if !stats.temps.is_empty() {
        lines.push(temps_line(stats));
    }
    if !stats.fans.is_empty() {
        lines.push(fans_line(stats));
    }
    if stats.power_watts.is_some() || !stats.psus.is_empty() {
        lines.push(power_line(stats));
    }
    lines.push(uptime_line(stats));
    let found = warnings(stats);
    let read_nothing = stats.cpu_busy.is_none()
        && stats.memory_total_kb.is_none()
        && stats.disks.is_empty()
        && stats.temps.is_empty();
    lines.push(if !found.is_empty() {
        format!("Needs a look: {}.", found.join("; "))
    } else if read_nothing {
        "I couldn't check it for problems.".to_owned()
    } else {
        "Nothing needs a look.".to_owned()
    });
    lines.join("\n")
}

// --------------------------------------------------------------------------
// Reading Linux
// --------------------------------------------------------------------------

/// Used and total memory in KB from `/proc/meminfo`.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| {
        text.lines()
            .find(|line| line.starts_with(name) && line[name.len()..].starts_with(':'))
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|value| value.parse::<u64>().ok())
    };
    let total = field("MemTotal")?;
    let available = field("MemAvailable").or_else(|| {
        Some(field("MemFree")? + field("Buffers").unwrap_or(0) + field("Cached").unwrap_or(0))
    })?;
    Some((total.saturating_sub(available), total))
}

/// (busy, total) time counters from the first line of `/proc/stat`.
pub fn parse_proc_stat(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().find(|line| line.starts_with("cpu "))?;
    let values: Vec<u64> = line
        .split_whitespace()
        .skip(1)
        .filter_map(|value| value.parse().ok())
        .collect();
    if values.len() < 4 {
        return None;
    }
    // user nice system idle iowait irq softirq steal (guest time is already in user).
    let total: u64 = values.iter().take(8).sum();
    let idle = values[3] + values.get(4).copied().unwrap_or(0);
    Some((total - idle, total))
}

/// Busy percent between two `/proc/stat` readings.
pub fn busy_between(before: (u64, u64), after: (u64, u64)) -> Option<f64> {
    let total = after.1.checked_sub(before.1)?;
    let busy = after.0.checked_sub(before.0)?;
    (total > 0).then(|| busy as f64 * 100.0 / total as f64)
}

pub fn parse_loadavg(text: &str) -> Option<f64> {
    text.split_whitespace().next()?.parse().ok()
}

pub fn parse_uptime(text: &str) -> Option<u64> {
    text.split_whitespace()
        .next()?
        .parse::<f64>()
        .ok()
        .map(|seconds| seconds as u64)
}

/// The CPU's name and how many threads it has, from `/proc/cpuinfo`.
pub fn parse_cpuinfo(text: &str) -> (String, u32) {
    let threads = text
        .lines()
        .filter(|line| line.starts_with("processor"))
        .count() as u32;
    let mut names: Vec<String> = Vec::new();
    for line in text.lines().filter(|line| line.starts_with("model name")) {
        let name = line
            .split_once(':')
            .map(|(_, name)| clean_cpu_name(name))
            .unwrap_or_default();
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
    }
    (names.join(" + "), threads)
}

/// "Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz" -> "Intel Xeon Gold 6130".
pub fn clean_cpu_name(name: &str) -> String {
    let name = name
        .replace("(R)", "")
        .replace("(TM)", "")
        .replace("(tm)", "");
    let name = name.split(" @ ").next().unwrap_or("").replace(" CPU", "");
    name.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Mounted file systems from `df -P -k`, without the pretend ones.
pub fn parse_df(text: &str) -> Vec<Disk> {
    let mut disks: Vec<Disk> = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 6 {
            continue;
        }
        let (source, mount) = (fields[0], fields[5..].join(" "));
        let pretend = [
            "tmpfs", "devtmpfs", "overlay", "squashfs", "efivarfs", "none", "udev",
        ]
        .contains(&source)
            || mount.starts_with("/boot")
            || mount.starts_with("/snap")
            || mount.starts_with("/run")
            || mount.starts_with("/dev")
            || mount.starts_with("/sys")
            || mount.starts_with("/proc");
        let (Ok(total), Ok(used)) = (fields[1].parse::<u64>(), fields[2].parse::<u64>()) else {
            continue;
        };
        // Under 1 GB is a helper mount, not a disk.
        if pretend || total < 1024 * 1024 || disks.iter().any(|disk| disk.mount == mount) {
            continue;
        }
        disks.push(Disk {
            mount,
            used_kb: used,
            total_kb: total,
        });
    }
    disks
}

/// Bytes in and out per network card from `/proc/net/dev`, without loopback
/// and Docker's own bridges.
pub fn parse_net_dev(text: &str) -> Vec<Nic> {
    let mut nics: Vec<Nic> = text
        .lines()
        .filter_map(|line| {
            let (name, rest) = line.split_once(':')?;
            let name = name.trim();
            let values: Vec<u64> = rest
                .split_whitespace()
                .filter_map(|value| value.parse().ok())
                .collect();
            if values.len() < 9
                || name == "lo"
                || name.starts_with("veth")
                || name.starts_with("docker")
                || name.starts_with("br-")
            {
                return None;
            }
            Some(Nic {
                name: name.to_owned(),
                rx_bytes: values[0],
                tx_bytes: values[8],
            })
        })
        .filter(|nic| nic.rx_bytes + nic.tx_bytes > 0)
        .collect();
    nics.sort_by(|a, b| (b.rx_bytes + b.tx_bytes).cmp(&(a.rx_bytes + a.tx_bytes)));
    nics.truncate(3);
    nics
}

/// Software RAID sets from `/proc/mdstat`, like "md0 OK (2 of 2 drives)".
pub fn parse_mdstat(text: &str) -> Vec<Raid> {
    let lines: Vec<&str> = text.lines().collect();
    let mut sets = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let Some((name, rest)) = line.split_once(" : ") else {
            continue;
        };
        if !name.starts_with("md") {
            continue;
        }
        let next = lines.get(index + 1).copied().unwrap_or("");
        let counts = next
            .split_whitespace()
            .find(|word| word.starts_with('[') && word.contains('/'));
        let (have, want) = counts
            .and_then(|word| {
                word.trim_matches(|char| char == '[' || char == ']')
                    .split_once('/')
            })
            .and_then(|(want, have)| Some((have.parse::<u32>().ok()?, want.parse::<u32>().ok()?)))
            .unwrap_or((0, 0));
        let busy = lines.iter().skip(index + 1).take(3).find_map(|line| {
            ["recovery", "resync", "reshape", "check"]
                .iter()
                .find(|word| line.contains(&format!("{word} =")))
        });
        let health = if rest.contains("inactive") || have < want {
            "Degraded".to_owned()
        } else if let Some(word) = busy {
            format!("OK, {word} running")
        } else {
            "OK".to_owned()
        };
        let detail = if want > 0 {
            format!("{have} of {want} drives")
        } else {
            String::new()
        };
        sets.push(Raid {
            name: name.trim().to_owned(),
            health,
            detail,
        });
    }
    sets
}

/// Names of failed services from
/// `systemctl list-units --type=service --state=failed --no-legend --plain`.
pub fn parse_failed_units(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| {
            line.split_whitespace()
                .find(|word| *word != "●" && *word != "*")
        })
        .map(|unit| {
            unit.trim_start_matches('●')
                .trim_end_matches(".service")
                .to_owned()
        })
        .filter(|unit| !unit.is_empty())
        .collect()
}

/// One program's name, CPU time (ticks) and memory (KB) from
/// `/proc/<pid>/stat`. The name sits in brackets and may hold spaces.
pub fn parse_pid_stat(text: &str, page_kb: u64) -> Option<(String, u64, u64)> {
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    let name = text.get(open + 1..close)?.to_owned();
    let fields: Vec<&str> = text.get(close + 1..)?.split_whitespace().collect();
    // After the name: state(0) ... utime(11) stime(12) ... rss(21).
    let ticks = fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?;
    let rss = fields.get(21)?.parse::<u64>().ok()?;
    Some((name, ticks, rss * page_kb))
}

fn pid_ticks() -> std::collections::HashMap<u32, (String, u64, u64)> {
    let mut found = std::collections::HashMap::new();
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
        if let Some(mut stat) = std::fs::read_to_string(entry.path().join("stat"))
            .ok()
            .and_then(|text| parse_pid_stat(&text, 4))
        {
            // Linux cuts names at 15 letters; the command line has the whole one.
            if stat.0.len() == 15 {
                let command = std::fs::read(entry.path().join("cmdline")).unwrap_or_default();
                let first = command
                    .split(|byte| *byte == 0)
                    .next()
                    .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
                    .unwrap_or_default();
                let whole = first.rsplit(['/', '\\']).next().unwrap_or("").to_owned();
                if whole.starts_with(&stat.0) {
                    stat.0 = whole;
                }
            }
            found.insert(pid, stat);
        }
    }
    found
}

/// The busiest programs between two looks. `total_ticks` is the change in
/// all CPUs' ticks, so a program using one whole core of 64 shows 100%.
pub fn busiest(
    before: &std::collections::HashMap<u32, (String, u64, u64)>,
    after: &std::collections::HashMap<u32, (String, u64, u64)>,
    total_ticks: u64,
    threads: u32,
) -> Vec<Process> {
    let per_core = total_ticks as f64 / threads.max(1) as f64;
    let mut processes: Vec<Process> = after
        .iter()
        .filter(|(_, (_, _, memory))| *memory > 0)
        .map(|(pid, (name, ticks, memory))| {
            let used = before
                .get(pid)
                .filter(|(old, _, _)| old == name)
                .map_or(0, |(_, old, _)| ticks.saturating_sub(*old));
            let cpu = if per_core > 0.0 {
                used as f64 * 100.0 / per_core
            } else {
                0.0
            };
            Process {
                name: name.clone(),
                pid: *pid,
                cpu,
                memory_kb: *memory,
            }
        })
        .collect();
    processes.sort_by(|a, b| b.cpu.total_cmp(&a.cpu).then(b.memory_kb.cmp(&a.memory_kb)));
    processes.truncate(MAX_PROCESSES);
    processes
}

/// Temperatures and fans from `/sys/class/hwmon`. CPU cores are summed up as
/// each chip's hottest reading, so a 32-core server gives one line, not 32.
pub fn read_hwmon(root: &Path) -> (Vec<Sensor>, Vec<Sensor>) {
    let mut temps: Vec<Sensor> = Vec::new();
    let mut fans: Vec<Sensor> = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return (temps, fans);
    };
    let mut chips: Vec<_> = entries.flatten().map(|entry| entry.path()).collect();
    chips.sort();
    for (chip_index, chip) in chips.iter().enumerate() {
        let read = |name: &str| {
            std::fs::read_to_string(chip.join(name))
                .ok()
                .map(|text| text.trim().to_owned())
        };
        let chip_name = read("name").unwrap_or_else(|| format!("chip{chip_index}"));
        let Ok(files) = std::fs::read_dir(chip) else {
            continue;
        };
        let mut names: Vec<String> = files
            .flatten()
            .filter_map(|file| file.file_name().into_string().ok())
            .collect();
        names.sort();
        let mut core_max: Option<f64> = None;
        for file in &names {
            let Some(stem) = file.strip_suffix("_input") else {
                continue;
            };
            let Some(value) = read(file).and_then(|value| value.parse::<f64>().ok()) else {
                continue;
            };
            let label = read(&format!("{stem}_label"));
            if stem.starts_with("temp") {
                let celsius = value / 1000.0;
                if !(-40.0..=150.0).contains(&celsius) {
                    continue;
                }
                match label {
                    Some(label) if label.starts_with("Core ") => {
                        core_max = Some(core_max.map_or(celsius, |max: f64| max.max(celsius)))
                    }
                    Some(label) => temps.push(Sensor {
                        name: label.replace("Package id ", "CPU"),
                        value: celsius,
                        health: String::new(),
                    }),
                    None => temps.push(Sensor {
                        name: format!("{chip_name} {stem}"),
                        value: celsius,
                        health: String::new(),
                    }),
                }
            } else if stem.starts_with("fan") && value > 0.0 {
                fans.push(Sensor {
                    name: label.unwrap_or_else(|| format!("{chip_name} {stem}")),
                    value,
                    health: String::new(),
                });
            }
        }
        let has_package = temps.iter().any(|temp| temp.name.starts_with("CPU"));
        if let Some(max) = core_max.filter(|_| !has_package) {
            temps.push(Sensor {
                name: format!("{chip_name} cores"),
                value: max,
                health: String::new(),
            });
        }
    }
    (temps, fans)
}

// --------------------------------------------------------------------------
// Reading Windows
// --------------------------------------------------------------------------

/// One PowerShell command that prints Windows' counters as JSON.
pub const WINDOWS_SCRIPT: &str = r#"$ErrorActionPreference='SilentlyContinue'
$os=Get-CimInstance Win32_OperatingSystem
$cpu=@(Get-CimInstance Win32_Processor)
$disks=@(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | ForEach-Object { @{mount=$_.DeviceID; total=[uint64]$_.Size; free=[uint64]$_.FreeSpace} })
$nics=@(Get-NetAdapterStatistics | ForEach-Object { @{name=$_.Name; rx=[uint64]$_.ReceivedBytes; tx=[uint64]$_.SentBytes} })
$running=@(Get-Service | Where-Object Status -eq 'Running').Count
$failed=@(Get-CimInstance Win32_Service -Filter "StartMode='Auto' AND State='Stopped' AND ExitCode<>0" | ForEach-Object { $_.Name })
$procs=@(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | Where-Object { $_.Name -ne '_Total' -and $_.Name -ne 'Idle' } | Sort-Object PercentProcessorTime -Descending | Select-Object -First 5 | ForEach-Object { @{name=$_.Name; pid=[uint32]$_.IDProcess; cpu=[double]$_.PercentProcessorTime; mem=[uint64]$_.WorkingSetPrivate} })
@{host=$env:COMPUTERNAME; os=$os.Caption; cpu_name=$cpu[0].Name; threads=($cpu | Measure-Object NumberOfLogicalProcessors -Sum).Sum; busy=($cpu | Measure-Object LoadPercentage -Average).Average; mem_total_kb=$os.TotalVisibleMemorySize; mem_free_kb=$os.FreePhysicalMemory; uptime=[int64]((Get-Date)-$os.LastBootUpTime).TotalSeconds; disks=$disks; nics=$nics; running=$running; failed=$failed; procs=$procs} | ConvertTo-Json -Compress -Depth 4"#;

/// Stats from WINDOWS_SCRIPT's JSON.
pub fn parse_windows(json: &str) -> Option<Stats> {
    let value: serde_json::Value = serde_json::from_str(json.trim()).ok()?;
    let number = |key: &str| value.get(key).and_then(serde_json::Value::as_f64);
    let text = |key: &str| {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned()
    };
    // ConvertTo-Json writes a one-item list as the item itself.
    let list = |key: &str| match value.get(key) {
        Some(serde_json::Value::Array(items)) => items.clone(),
        Some(serde_json::Value::Null) | None => Vec::new(),
        Some(item) => vec![item.clone()],
    };
    let total = number("mem_total_kb").map(|kb| kb as u64);
    let free = number("mem_free_kb").map(|kb| kb as u64);
    let disks = list("disks")
        .iter()
        .filter_map(|disk| {
            let total = disk.get("total")?.as_u64()?;
            let free = disk.get("free")?.as_u64().unwrap_or(0);
            let mount = disk.get("mount")?.as_str()?.to_owned();
            (total > 0).then(|| Disk {
                mount,
                used_kb: (total - free.min(total)) / 1024,
                total_kb: total / 1024,
            })
        })
        .collect();
    let mut network: Vec<Nic> = list("nics")
        .iter()
        .filter_map(|nic| {
            Some(Nic {
                name: nic.get("name")?.as_str()?.to_owned(),
                rx_bytes: nic.get("rx")?.as_u64()?,
                tx_bytes: nic.get("tx")?.as_u64()?,
            })
        })
        .filter(|nic| nic.rx_bytes + nic.tx_bytes > 0)
        .collect();
    network.sort_by(|a, b| (b.rx_bytes + b.tx_bytes).cmp(&(a.rx_bytes + a.tx_bytes)));
    network.truncate(3);
    Some(Stats {
        host: text("host"),
        os: text("os").trim_start_matches("Microsoft ").to_owned(),
        cpu_name: clean_cpu_name(&text("cpu_name")),
        cpu_threads: number("threads").unwrap_or(0.0) as u32,
        cpu_busy: number("busy"),
        memory_used_kb: total
            .zip(free)
            .map(|(total, free)| total.saturating_sub(free)),
        memory_total_kb: total,
        disks,
        uptime_secs: number("uptime").map(|seconds| seconds as u64),
        network,
        services_running: number("running").map(|count| count as u32),
        services_failed: list("failed")
            .iter()
            .filter_map(|name| name.as_str().map(str::to_owned))
            .collect(),
        processes: list("procs")
            .iter()
            .filter_map(|item| {
                Some(Process {
                    // Windows names a second copy "chrome#1"; keep the program's own name.
                    name: item.get("name")?.as_str()?.split('#').next()?.to_owned(),
                    pid: item
                        .get("pid")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0) as u32,
                    cpu: item
                        .get("cpu")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                    memory_kb: item
                        .get("mem")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0)
                        / 1024,
                })
            })
            .collect(),
        ..Stats::default()
    })
}

// --------------------------------------------------------------------------
// Running it
// --------------------------------------------------------------------------

/// A program's output, or `None` if it's missing, fails or takes too long.
fn output(program: &str, args: &[&str]) -> Option<String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let mut child = command.spawn().ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = thread::spawn(move || {
        let mut text = String::new();
        let _ = stdout.read_to_string(&mut text);
        text
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < COMMAND_TIMEOUT => {
                thread::sleep(Duration::from_millis(50))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    // A failed program that printed nothing (like systemctl without systemd) read nothing.
    reader
        .join()
        .ok()
        .filter(|text| status.success() || !text.trim().is_empty())
}

fn read_linux() -> Stats {
    let read = |path: &str| std::fs::read_to_string(path).unwrap_or_default();
    let before = parse_proc_stat(&read("/proc/stat"));
    let pids_before = pid_ticks();
    thread::sleep(Duration::from_millis(500));
    let after = parse_proc_stat(&read("/proc/stat"));
    let pids_after = pid_ticks();
    let (cpu_name, cpu_threads) = parse_cpuinfo(&read("/proc/cpuinfo"));
    let total_ticks = before
        .zip(after)
        .map_or(0, |(before, after)| after.1.saturating_sub(before.1));
    let memory = parse_meminfo(&read("/proc/meminfo"));
    let (temps, fans) = read_hwmon(Path::new("/sys/class/hwmon"));
    let os = read("/etc/os-release")
        .lines()
        .find_map(|line| {
            line.strip_prefix("PRETTY_NAME=")
                .map(|name| name.trim_matches('"').to_owned())
        })
        .unwrap_or_else(|| "Linux".to_owned());
    let systemctl = |state: &str| {
        output(
            "systemctl",
            &[
                "list-units",
                "--type=service",
                &format!("--state={state}"),
                "--no-legend",
                "--plain",
                "--no-pager",
            ],
        )
    };
    Stats {
        host: read("/proc/sys/kernel/hostname").trim().to_owned(),
        os,
        cpu_name,
        cpu_threads,
        cpu_busy: before
            .zip(after)
            .and_then(|(before, after)| busy_between(before, after)),
        load: parse_loadavg(&read("/proc/loadavg")),
        memory_used_kb: memory.map(|(used, _)| used),
        memory_total_kb: memory.map(|(_, total)| total),
        disks: output("df", &["-P", "-k", "-l"])
            .map(|text| parse_df(&text))
            .unwrap_or_default(),
        raid: parse_mdstat(&read("/proc/mdstat")),
        temps,
        fans,
        uptime_secs: parse_uptime(&read("/proc/uptime")),
        network: parse_net_dev(&read("/proc/net/dev")),
        services_running: systemctl("running")
            .map(|text| text.lines().filter(|line| !line.trim().is_empty()).count() as u32),
        services_failed: systemctl("failed")
            .map(|text| parse_failed_units(&text))
            .unwrap_or_default(),
        processes: busiest(&pids_before, &pids_after, total_ticks, cpu_threads),
        ..Stats::default()
    }
}

/// One look at the computer the app runs on. Takes about half a second on
/// Linux and a few seconds on Windows, so call it off the UI thread.
pub fn read_local() -> Stats {
    if cfg!(windows) {
        output(
            "powershell",
            &["-NoProfile", "-NonInteractive", "-Command", WINDOWS_SCRIPT],
        )
        .and_then(|json| parse_windows(&json))
        .unwrap_or_else(|| Stats {
            os: "Windows".to_owned(),
            ..Stats::default()
        })
    } else if cfg!(target_os = "linux") {
        read_linux()
    } else {
        Stats::default()
    }
}

/// One look at this computer and, when it's set up, at iDRAC too. The
/// second value says why iDRAC couldn't be read.
pub fn read_all(idrac: &crate::idrac::IdracConfig) -> (Stats, Option<String>) {
    if !idrac.is_set_up() {
        return (read_local(), None);
    }
    let remote = {
        let idrac = idrac.clone();
        thread::spawn(move || crate::idrac::read(&idrac))
    };
    let mut stats = read_local();
    match remote
        .join()
        .unwrap_or_else(|_| Err("iDRAC reading stopped".to_owned()))
    {
        Ok(found) => {
            crate::idrac::merge(&mut stats, found);
            (stats, None)
        }
        Err(error) => (stats, Some(error)),
    }
}

/// What the `server_stats` tool answers.
/// `balancer` is the load balancer's status, answered for part "balancer".
pub fn run_stats_tool(arguments: &serde_json::Value, idrac: &crate::idrac::IdracConfig, balancer: &str) -> String {
    let part = arguments
        .get("part")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("summary");
    if matches!(part.trim().to_lowercase().as_str(), "balancer" | "balance" | "load") {
        return balancer.to_owned();
    }
    let (stats, idrac_error) = read_all(idrac);
    let text = report(&stats, part);
    match idrac_error {
        Some(error) => format!("{text}\niDRAC: couldn't read it ({error})."),
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str = "MemTotal:       131687160 kB\nMemFree:         2034412 kB\nMemAvailable:   81266876 kB\nBuffers:          123456 kB\n";
    const STAT_1: &str = "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n";
    const STAT_2: &str = "cpu  160 0 70 900 70 0 0 0 0 0\n";
    const CPUINFO: &str = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz\nprocessor\t: 1\nmodel name\t: Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz\n";
    const DF: &str = "Filesystem     1024-blocks      Used Available Capacity Mounted on\n\
udev              65842064         0  65842064       0% /dev\n\
tmpfs             13168716      2108  13166608       1% /run\n\
/dev/sda2        471859200 125829120 322122547      29% /\n\
/dev/sda1           523248      6220    517028       2% /boot/efi\n\
/dev/md0        7836654592 2254857830 5190000000    31% /data\n\
tmpfs             65843580         0  65843580       0% /dev/shm\n";
    const NET_DEV: &str = "Inter-|   Receive                                                |  Transmit\n \
face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n    \
lo: 5000 10 0 0 0 0 0 0 5000 10 0 0 0 0 0 0\n  \
eno1: 1288490188 900 0 0 0 0 0 0 314572800 800 0 0 0 0 0 0\n  \
eno2: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n\
docker0: 7000 1 0 0 0 0 0 0 7000 1 0 0 0 0 0 0\n";
    const MDSTAT: &str = "Personalities : [raid1]\n\
md0 : active raid1 sdb1[1] sdc1[0]\n      7836654592 blocks super 1.2 [2/2] [UU]\n      \n\
md1 : active raid1 sdd1[0]\n      976630464 blocks super 1.2 [2/1] [U_]\n      [=>...]  recovery = 8.5% (83886080/976630464)\n\
unused devices: <none>\n";

    #[test]
    fn linux_files_are_read() {
        assert_eq!(
            parse_meminfo(MEMINFO),
            Some((131687160 - 81266876, 131687160))
        );
        assert_eq!(
            parse_meminfo("MemTotal: 100 kB\nMemFree: 20 kB\nCached: 30 kB\n"),
            Some((50, 100))
        );
        let busy = busy_between(
            parse_proc_stat(STAT_1).unwrap(),
            parse_proc_stat(STAT_2).unwrap(),
        )
        .unwrap();
        assert_eq!(busy.round(), 40.0); // 80 busy of 200
        assert_eq!(parse_loadavg("1.20 0.98 0.75 2/900 1234"), Some(1.2));
        assert_eq!(parse_uptime("273600.55 900000.00"), Some(273600));
        assert_eq!(
            parse_cpuinfo(CPUINFO),
            ("Intel Xeon Gold 6130".to_owned(), 2)
        );
        let disks = parse_df(DF);
        assert_eq!(
            disks
                .iter()
                .map(|disk| disk.mount.as_str())
                .collect::<Vec<_>>(),
            ["/", "/data"]
        );
        let nics = parse_net_dev(NET_DEV);
        assert_eq!(
            nics,
            [Nic {
                name: "eno1".into(),
                rx_bytes: 1288490188,
                tx_bytes: 314572800
            }]
        );
        let raid = parse_mdstat(MDSTAT);
        assert_eq!(
            raid[0],
            Raid {
                name: "md0".into(),
                health: "OK".into(),
                detail: "2 of 2 drives".into()
            }
        );
        assert_eq!(raid[1].health, "Degraded");
        let stat = "4321 (gnb server) S 1 4321 4321 0 -1 4194560 900 0 0 0 1500 300 0 0 20 0 8 0 100 900000 51200 18446744073709551615";
        assert_eq!(
            parse_pid_stat(stat, 4),
            Some(("gnb server".into(), 1800, 204800))
        );
        let map = |items: &[(u32, &str, u64)]| {
            items
                .iter()
                .map(|(pid, name, ticks)| (*pid, (name.to_string(), *ticks, 1000)))
                .collect()
        };
        let found = busiest(
            &map(&[(1, "a", 100), (2, "b", 0), (3, "old", 5)]),
            &map(&[(1, "a", 150), (2, "b", 300), (3, "new", 10)]),
            1600,
            16,
        );
        // 1600 ticks over 16 threads = 100 ticks per core. A reused pid with a new name starts from 0.
        assert_eq!(
            found
                .iter()
                .map(|process| (process.name.as_str(), process.cpu.round()))
                .collect::<Vec<_>>(),
            [("b", 300.0), ("a", 50.0), ("new", 0.0)]
        );
        assert_eq!(
            parse_failed_units(
                "● nginx.service loaded failed failed A web server\nbackup.service loaded failed failed Backup\n"
            ),
            ["nginx", "backup"]
        );
    }

    #[test]
    fn hwmon_sensors_sum_up_cpu_cores() {
        let root = std::env::temp_dir().join(format!("stratagem-hwmon-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let write = |chip: &str, file: &str, text: &str| {
            std::fs::create_dir_all(root.join(chip)).unwrap();
            std::fs::write(root.join(chip).join(file), text).unwrap();
        };
        write("hwmon0", "name", "coretemp\n");
        write("hwmon0", "temp1_label", "Package id 0\n");
        write("hwmon0", "temp1_input", "52000\n");
        write("hwmon0", "temp2_label", "Core 0\n");
        write("hwmon0", "temp2_input", "50000\n");
        write("hwmon1", "name", "coretemp\n");
        write("hwmon1", "temp2_label", "Core 0\n");
        write("hwmon1", "temp2_input", "61000\n");
        write("hwmon1", "temp3_label", "Core 1\n");
        write("hwmon1", "temp3_input", "63000\n");
        write("hwmon2", "name", "nct6775\n");
        write("hwmon2", "fan1_input", "1200\n");
        write("hwmon2", "fan2_input", "0\n");
        let (temps, fans) = read_hwmon(&root);
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(
            temps
                .iter()
                .map(|temp| (temp.name.as_str(), temp.value))
                .collect::<Vec<_>>(),
            [("CPU0", 52.0)]
        );
        assert_eq!(fans.len(), 1);
        assert_eq!(fans[0].name, "nct6775 fan1");
        let (none, _) = read_hwmon(Path::new("/no/such/folder"));
        assert!(none.is_empty());
    }

    #[test]
    fn windows_counters_are_read() {
        let json = r#"{"host":"R740","os":"Microsoft Windows Server 2022 Standard","cpu_name":"Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz","threads":64,"busy":7.5,"mem_total_kb":134217728,"mem_free_kb":100663296,"uptime":90061,"disks":{"mount":"C:","total":479001600000,"free":379001600000},"nics":[{"name":"Ethernet","rx":2000000000,"tx":100000000}],"running":120,"failed":["Spooler"],"procs":{"name":"chrome#1","pid":42,"cpu":12,"mem":524288000}}"#;
        let stats = parse_windows(json).unwrap();
        assert_eq!(stats.os, "Windows Server 2022 Standard");
        assert_eq!(stats.cpu_name, "Intel Xeon Gold 6130");
        assert_eq!(stats.disks.len(), 1);
        assert_eq!(stats.memory_used_kb, Some(33554432));
        assert_eq!(stats.services_failed, ["Spooler"]);
        assert_eq!(
            stats.processes,
            [Process {
                name: "chrome".into(),
                pid: 42,
                cpu: 12.0,
                memory_kb: 512000
            }]
        );
        assert_eq!(report(&stats, "uptime"), "Up for 1 day, 1 hour");
        assert!(parse_windows("not json").is_none());
    }

    #[test]
    fn reports_match_the_golden_file_the_practice_chats_use() {
        let mut golden: serde_json::Value = serde_json::from_str(include_str!(
            "../model/tests/fixtures/server_stats_golden.json"
        ))
        .unwrap();
        if std::env::var("STRATAGEM_WRITE_GOLDEN").is_ok() {
            for case in golden["cases"].as_array_mut().unwrap() {
                let stats: Stats = serde_json::from_value(case["stats"].clone()).unwrap();
                let reports: serde_json::Map<String, serde_json::Value> = PARTS
                    .iter()
                    .map(|part| (part.to_string(), report(&stats, part).into()))
                    .collect();
                case["reports"] = reports.into();
            }
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/model/tests/fixtures/server_stats_golden.json"
            );
            std::fs::write(path, serde_json::to_string_pretty(&golden).unwrap() + "\n").unwrap();
            return;
        }
        assert!(
            golden["cases"]
                .as_array()
                .unwrap()
                .iter()
                .all(|case| case["reports"].as_object().unwrap().len() == PARTS.len())
        );
        for case in golden["cases"].as_array().unwrap() {
            let stats: Stats = serde_json::from_value(case["stats"].clone()).unwrap();
            for (part, expected) in case["reports"].as_object().unwrap() {
                assert_eq!(
                    report(&stats, part),
                    expected.as_str().unwrap(),
                    "{} / {part}",
                    case["name"]
                );
            }
        }
    }

    #[test]
    fn words_read_plainly() {
        assert_eq!(size(125829120), "120 GB");
        assert_eq!(size(7836654592), "7.3 TB");
        assert_eq!(size(4 * 1024 * 1024 + 300 * 1024), "4.3 GB");
        assert_eq!(size(300 * 1024), "300 MB");
        assert_eq!(duration(273600), "3 days, 4 hours");
        assert_eq!(duration(7500), "2 hours, 5 minutes");
        assert_eq!(duration(60), "1 minute");
        let empty = Stats::default();
        assert_eq!(
            report(&empty, "temps"),
            "Temps: not available here. Set up iDRAC in Settings > Server to read them."
        );
        assert!(report(&empty, "anything").starts_with("Server:\nCPU: couldn't read it."));
        assert!(stats_spec().keywords.contains("temp"));
    }

    #[test]
    fn this_computer_can_be_read() {
        let stats = read_local();
        if cfg!(target_os = "linux") {
            assert!(stats.memory_total_kb.unwrap_or(0) > 0);
            assert!(stats.cpu_threads > 0);
        }
        assert!(
            !run_stats_tool(&serde_json::json!({}), &crate::idrac::IdracConfig::default(), "").is_empty()
                && run_stats_tool(&serde_json::json!({"part": "balancer"}), &crate::idrac::IdracConfig::default(), "Balancer: off.") == "Balancer: off."
        );
    }
}
