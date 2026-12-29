//! `server_job`: Stratagem can ask to do a few jobs that change the server.
//!
//! Every job asks the user first, in the chat, every time. There is no
//! "Always allow" for these, whatever the other tool settings say.
//! Restarting or switching off the whole server needs a second, separate
//! confirm on that card.
//!
//! What it can do: start, stop or restart one service; restart or shut
//! down the server; switch the server on (through iDRAC).
//!
//! Left out on purpose, because one wrong call could lose data or damage
//! the hardware: deleting files or disks, changing RAID, firmware updates,
//! changing fan speeds, killing programs, and forced (not graceful) power
//! offs.

use crate::idrac::IdracConfig;
use crate::mcp::Permission;
use crate::tools::{Source, ToolSpec};
use serde_json::{Value, json};
use std::process::{Command, Stdio};

pub const JOB_TOOL: &str = "server_job";
/// The jobs the model may ask for, as it writes them.
pub const JOBS: [&str; 6] = [
    "restart_service",
    "start_service",
    "stop_service",
    "reboot",
    "shut_down",
    "power_on",
];
pub const SAID_NO: &str = "The user said no to this server job.";

/// The tool as `find_tools` lists it.
pub fn job_spec() -> ToolSpec {
    ToolSpec {
        name: JOB_TOOL.to_owned(),
        description: "Restart a service or the server. Asks the user first.".to_owned(),
        arguments: vec!["job".to_owned(), "name".to_owned()],
        source: Source::ServerJob,
        keywords: "server job restart reboot start stop service services shut down shutdown power on off boot turn"
            .to_owned(),
        permission: Permission::Ask,
    }
}

/// One job, checked and ready to show on the card.
#[derive(Clone, Debug, PartialEq)]
pub enum Job {
    Service { verb: ServiceVerb, name: String },
    Reboot,
    ShutDown,
    PowerOn,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ServiceVerb {
    Restart,
    Start,
    Stop,
}

impl ServiceVerb {
    fn word(self) -> &'static str {
        match self {
            ServiceVerb::Restart => "restart",
            ServiceVerb::Start => "start",
            ServiceVerb::Stop => "stop",
        }
    }

    fn past(self) -> &'static str {
        match self {
            ServiceVerb::Restart => "restarted",
            ServiceVerb::Start => "started",
            ServiceVerb::Stop => "stopped",
        }
    }
}

/// A service name that's safe to hand to systemctl or PowerShell: letters,
/// digits and `@ . _ -` only, never starting with `-`.
pub fn valid_service(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 100
        && !name.starts_with('-')
        && name
            .chars()
            .all(|char| char.is_ascii_alphanumeric() || "@._-".contains(char))
}

/// The job the model asked for, or what's wrong with the call (sent back to
/// the model without asking the user).
pub fn parse(arguments: &Value) -> Result<Job, String> {
    let text = |key: &str| {
        arguments
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned()
    };
    let job = text("job").to_lowercase().replace([' ', '-'], "_");
    let name = text("name").trim_end_matches(".service").to_owned();
    let service = |verb| {
        if valid_service(&name) {
            Ok(Job::Service {
                verb,
                name: name.clone(),
            })
        } else if name.is_empty() {
            Err(
                "say which service, like {\"job\": \"restart_service\", \"name\": \"nginx\"}"
                    .to_owned(),
            )
        } else {
            Err(format!("{name} isn't a service name"))
        }
    };
    match job.as_str() {
        "restart_service" | "restart" => service(ServiceVerb::Restart),
        "start_service" | "start" => service(ServiceVerb::Start),
        "stop_service" | "stop" => service(ServiceVerb::Stop),
        "reboot" | "restart_server" => Ok(Job::Reboot),
        "shut_down" | "shutdown" | "power_off" => Ok(Job::ShutDown),
        "power_on" | "turn_on" => Ok(Job::PowerOn),
        "" => Err(format!("say which job: one of {}", JOBS.join(", "))),
        other => Err(format!(
            "{other} isn't a server job I can do. I can do: {}",
            JOBS.join(", ")
        )),
    }
}

impl Job {
    /// Restarting or switching off the whole server needs a second confirm.
    pub fn needs_second_confirm(&self) -> bool {
        matches!(self, Job::Reboot | Job::ShutDown)
    }

    /// The card's title: "Stratagem wants to restart nginx".
    pub fn title(&self) -> String {
        match self {
            Job::Service { verb, name } => {
                format!("Stratagem wants to {} the {name} service", verb.word())
            }
            Job::Reboot => "Stratagem wants to restart the whole server".to_owned(),
            Job::ShutDown => "Stratagem wants to shut down the whole server".to_owned(),
            Job::PowerOn => "Stratagem wants to switch the server on".to_owned(),
        }
    }

    /// What happens if the user allows it, in plain words.
    pub fn effect(&self, idrac: bool) -> String {
        let route = if idrac {
            "through iDRAC"
        } else {
            "on this computer"
        };
        match self {
            Job::Service {
                verb: ServiceVerb::Stop,
                name,
            } => format!("{name} stops until it's started again. Whatever uses it stops working."),
            Job::Service { name, .. } => format!("{name} may be unavailable for a few seconds."),
            Job::Reboot => format!(
                "The server restarts {route}. Everything on it, Stratagem and games included, stops for a few minutes. Programs are asked to close first."
            ),
            Job::ShutDown => format!(
                "The server shuts down {route} and stays off until someone switches it on. Programs are asked to close first."
            ),
            Job::PowerOn => "The server switches on through iDRAC and starts up.".to_owned(),
        }
    }

    /// The words for the second confirm's tick box.
    pub fn confirm_words(&self) -> &'static str {
        match self {
            Job::Reboot => "Yes, restart the whole server now",
            Job::ShutDown => "Yes, shut the whole server down now",
            _ => "",
        }
    }
}

fn run(program: &str, args: &[&str]) -> Result<String, String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command
        .output()
        .map_err(|error| format!("couldn't start {program}: {error}"))?;
    let words = |bytes: &[u8]| {
        String::from_utf8_lossy(bytes)
            .trim()
            .chars()
            .take(200)
            .collect::<String>()
    };
    if output.status.success() {
        Ok(words(&output.stdout))
    } else {
        let error = words(&output.stderr);
        let plain = error.to_lowercase();
        if plain.contains("access denied")
            || plain.contains("authentication")
            || plain.contains("permission")
            || plain.contains("cannot open")
        {
            Err(format!(
                "this computer didn't allow it: the app needs admin rights for that ({error})"
            ))
        } else if plain.contains("not found")
            || plain.contains("not be found")
            || plain.contains("no such")
            || plain.contains("cannot find")
        {
            Err("there's no service with that name".to_owned())
        } else if error.is_empty() {
            Err(format!("{program} stopped with an error"))
        } else {
            Err(error)
        }
    }
}

/// The commands a job runs on this computer (shown in tests; never a shell).
pub fn local_command(job: &Job, windows: bool) -> Option<(String, Vec<String>)> {
    let owned = |items: &[&str]| {
        items
            .iter()
            .map(|item| item.to_string())
            .collect::<Vec<_>>()
    };
    Some(match (job, windows) {
        (Job::Service { verb, name }, false) => (
            "systemctl".to_owned(),
            owned(&[verb.word(), &format!("{name}.service")]),
        ),
        (Job::Service { verb, name }, true) => {
            let cmdlet = match verb {
                ServiceVerb::Restart => "Restart-Service",
                ServiceVerb::Start => "Start-Service",
                ServiceVerb::Stop => "Stop-Service",
            };
            // The name was checked by valid_service, so it can't break out of the quotes.
            (
                "powershell".to_owned(),
                owned(&[
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    &format!("{cmdlet} -Name '{name}' -ErrorAction Stop"),
                ]),
            )
        }
        (Job::Reboot, false) => ("systemctl".to_owned(), owned(&["reboot"])),
        (Job::Reboot, true) => (
            "shutdown".to_owned(),
            owned(&["/r", "/t", "60", "/c", "Stratagem: restart allowed by you"]),
        ),
        (Job::ShutDown, false) => ("systemctl".to_owned(), owned(&["poweroff"])),
        (Job::ShutDown, true) => (
            "shutdown".to_owned(),
            owned(&[
                "/s",
                "/t",
                "60",
                "/c",
                "Stratagem: shut down allowed by you",
            ]),
        ),
        (Job::PowerOn, _) => return None,
    })
}

/// iDRAC's Redfish reset type for a whole-server job.
pub fn reset_type(job: &Job) -> Option<&'static str> {
    match job {
        Job::Reboot => Some("GracefulRestart"),
        Job::ShutDown => Some("GracefulShutdown"),
        Job::PowerOn => Some("On"),
        Job::Service { .. } => None,
    }
}

/// Does the job, after the user allowed it. Whole-server jobs go through
/// iDRAC when it's set up (it works from another computer too), otherwise
/// through this computer's own commands.
pub fn run_job(job: &Job, idrac: &IdracConfig) -> String {
    let result = match (reset_type(job), idrac.is_set_up()) {
        (Some(reset), true) => crate::idrac::Reader::new(idrac).and_then(|reader| {
            reader.post(
                "/redfish/v1/Systems/System.Embedded.1/Actions/ComputerSystem.Reset",
                &json!({"ResetType": reset}),
            )
        }),
        (Some(_), false) if *job == Job::PowerOn => {
            Err("switching the server on needs iDRAC: set it up in Settings > Server".to_owned())
        }
        _ => match local_command(job, cfg!(windows)) {
            Some((program, args)) => run(
                &program,
                &args.iter().map(String::as_str).collect::<Vec<_>>(),
            )
            .map(|_| ()),
            None => Err("I can't do that here".to_owned()),
        },
    };
    match (result, job) {
        (Ok(()), Job::Service { verb, name }) => format!("Done: {} {name}.", verb.past()),
        (Ok(()), Job::Reboot) => "Done: the server is restarting.".to_owned(),
        (Ok(()), Job::ShutDown) => "Done: the server is shutting down.".to_owned(),
        (Ok(()), Job::PowerOn) => "Done: the server is switching on.".to_owned(),
        (Err(error), _) => format!("Error: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_become_jobs_or_plain_errors() {
        assert_eq!(
            parse(&json!({"job": "restart_service", "name": "nginx.service"})).unwrap(),
            Job::Service {
                verb: ServiceVerb::Restart,
                name: "nginx".into()
            }
        );
        assert_eq!(parse(&json!({"job": "Shut down"})).unwrap(), Job::ShutDown);
        assert_eq!(
            parse(&json!({"job": "reboot", "name": ""})).unwrap(),
            Job::Reboot
        );
        assert!(
            parse(&json!({"job": "restart_service"}))
                .unwrap_err()
                .contains("say which service")
        );
        assert!(
            parse(&json!({"job": "restart_service", "name": "nginx; rm -rf /"}))
                .unwrap_err()
                .contains("isn't a service name")
        );
        assert!(parse(&json!({"job": "stop_service", "name": "--force"})).is_err());
        let error = parse(&json!({"job": "delete_disk", "name": "sda"})).unwrap_err();
        assert!(
            error.contains("isn't a server job") && error.contains("restart_service"),
            "{error}"
        );
        assert!(parse(&json!({"job": "set_fans", "name": "20%"})).is_err());
        assert!(parse(&json!({})).unwrap_err().starts_with("say which job"));
    }

    #[test]
    fn whole_server_jobs_need_a_second_confirm() {
        assert!(Job::Reboot.needs_second_confirm());
        assert!(Job::ShutDown.needs_second_confirm());
        assert!(!Job::PowerOn.needs_second_confirm());
        assert!(
            !Job::Service {
                verb: ServiceVerb::Stop,
                name: "x".into()
            }
            .needs_second_confirm()
        );
        assert!(Job::Reboot.effect(true).contains("through iDRAC"));
        assert_eq!(job_spec().permission, Permission::Ask);
    }

    #[test]
    fn commands_are_graceful_and_never_a_shell() {
        let restart = Job::Service {
            verb: ServiceVerb::Restart,
            name: "gnb-server".into(),
        };
        assert_eq!(
            local_command(&restart, false).unwrap(),
            (
                "systemctl".into(),
                vec!["restart".into(), "gnb-server.service".into()]
            )
        );
        let (program, args) = local_command(&restart, true).unwrap();
        assert_eq!(program, "powershell");
        assert_eq!(
            args[3],
            "Restart-Service -Name 'gnb-server' -ErrorAction Stop"
        );
        assert_eq!(
            local_command(&Job::Reboot, true).unwrap().1[..3],
            ["/r", "/t", "60"]
        );
        assert_eq!(
            local_command(&Job::ShutDown, false).unwrap().1,
            ["poweroff"]
        );
        assert!(local_command(&Job::PowerOn, false).is_none());
        assert_eq!(reset_type(&Job::Reboot), Some("GracefulRestart"));
        assert_eq!(reset_type(&Job::ShutDown), Some("GracefulShutdown"));
    }

    #[test]
    fn power_on_without_idrac_is_refused() {
        assert!(run_job(&Job::PowerOn, &IdracConfig::default()).contains("needs iDRAC"));
    }
}
