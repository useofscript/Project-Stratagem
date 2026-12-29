//! Settings > Server: this computer's stats at a glance, the same ones
//! Stratagem reads with `server_stats`.

use super::*;
use crate::server::{self, Stats};
use std::sync::mpsc;

/// How often the page looks again while it's open.
const REFRESH: Duration = Duration::from_secs(10);

pub(crate) struct ServerUiState {
    pub stats: Option<Stats>,
    pub read_at: Option<Instant>,
    pub pending: Option<mpsc::Receiver<(Stats, Option<String>)>>,
    pub auto_refresh: bool,
    /// Why iDRAC couldn't be read on the last look, if it couldn't.
    pub idrac_error: Option<String>,
    /// Typed into the iDRAC form; saved only with "Save".
    pub password_draft: String,
    pub fingerprint_check: Option<mpsc::Receiver<Result<String, String>>>,
    /// The certificate iDRAC showed, waiting for the user to trust it.
    pub fingerprint_seen: Option<Result<String, String>>,
    pub idrac_message: String,
    /// The load balancer's memory, shared with its background look.
    pub balancer: Arc<Mutex<crate::balancer::BalancerState>>,
    pub balancer_running: Arc<AtomicBool>,
    pub balancer_last: Option<Instant>,
}

impl Default for ServerUiState {
    fn default() -> Self {
        Self {
            stats: None,
            read_at: None,
            pending: None,
            auto_refresh: true,
            idrac_error: None,
            password_draft: String::new(),
            fingerprint_check: None,
            fingerprint_seen: None,
            idrac_message: String::new(),
            balancer: Arc::new(Mutex::new(crate::balancer::BalancerState::default())),
            balancer_running: Arc::new(AtomicBool::new(false)),
            balancer_last: None,
        }
    }
}

/// One row of the stats card: a label, its line and whether it needs a look.
fn stat_row(ui: &mut egui::Ui, label: &str, line: &str, warn: bool) {
    let text = line.split_once(": ").map_or(line, |(_, rest)| rest);
    let missing = ["not available", "couldn't read", "none found"]
        .iter()
        .any(|words| text.contains(words));
    ui.horizontal_wrapped(|ui| {
        status_dot(
            ui,
            if warn {
                AMBER
            } else if missing {
                MUTED
            } else {
                GREEN
            },
        );
        ui.add_sized(
            [90.0, 18.0],
            egui::Label::new(RichText::new(label).strong().color(TEXT)),
        );
        ui.label(RichText::new(text).color(if warn { AMBER } else { MUTED }));
    });
}

/// How often the balancer looks while it's switched on.
const BALANCE_EVERY: Duration = Duration::from_secs(10);

impl StratagemApp {
    /// One balancer look every 10 s while it's on, off the UI thread.
    pub(crate) fn balancer_tick(&mut self, ctx: &egui::Context) {
        if !self.settings.balancer.enabled {
            return;
        }
        ctx.request_repaint_after(BALANCE_EVERY);
        if self
            .server_view
            .balancer_last
            .is_some_and(|at| at.elapsed() < BALANCE_EVERY)
            || self
                .server_view
                .balancer_running
                .swap(true, Ordering::AcqRel)
        {
            return;
        }
        self.server_view.balancer_last = Some(Instant::now());
        let settings = self.settings.balancer.clone();
        let state = Arc::clone(&self.server_view.balancer);
        let running = Arc::clone(&self.server_view.balancer_running);
        let log_file = data_dir().join("logs").join("balancer.log");
        thread::spawn(move || {
            let look = crate::balancer::Look {
                cpu_busy: server::read_local().cpu_busy,
                programs: crate::balancer::list_programs(),
                now_secs: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |time| time.as_secs()),
            };
            if let Ok(mut state) = state.lock() {
                let actions = crate::balancer::decide(&mut state, &look, &settings);
                let now = chrono::Local::now().format("%b %-d %H:%M").to_string();
                crate::balancer::apply(&mut state, &actions, &now, look.now_secs, Some(&log_file));
            }
            running.store(false, Ordering::Release);
        });
    }

    /// The balancer's status in words, for the Server page and the chat.
    pub(crate) fn balancer_status(&self) -> String {
        match self.server_view.balancer.lock() {
            Ok(state) => crate::balancer::status(&state, &self.settings.balancer),
            Err(_) => "Balancer: couldn't read its state.".to_owned(),
        }
    }

    /// The balancer card: the switch, the user's limits and what it did.
    fn balancer_card(&mut self, ui: &mut egui::Ui) {
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("Load balancer").size(15.0).strong().color(TEXT));
                ui.label(RichText::new("When the server is busy, it puts the programs you name first, like the Guts & Bolts game server. It only lowers the priority of the background programs you list (and puts them back when it's calm), and gives the game's Docker container more or fewer CPUs as games start and stop, inside your limits. It never stops, starts or kills anything, and every change goes in logs\\balancer.log. It's plain rules, so it works the same whatever Stratagem says.").size(11.5).color(MUTED));
                let balancer = &mut self.settings.balancer;
                let mut changed = ui.checkbox(&mut balancer.enabled, "Balance the load (off until you switch it on)").changed();
                egui::Grid::new("balancer-form").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("Put first");
                    changed |= ui.add(egui::TextEdit::singleline(&mut balancer.important).hint_text("GutsAndBoltsGameServer").desired_width(320.0)).changed();
                    ui.end_row();
                    ui.label("May wait");
                    changed |= ui.add(egui::TextEdit::singleline(&mut balancer.background).hint_text("backup, jellyfin").desired_width(320.0)).changed();
                    ui.end_row();
                    ui.label("Busy at");
                    changed |= ui.add(egui::Slider::new(&mut balancer.busy_percent, 50..=100).suffix("% CPU")).changed();
                    ui.end_row();
                    ui.label("Calm at");
                    changed |= ui.add(egui::Slider::new(&mut balancer.calm_percent, 10..=90).suffix("% CPU")).changed();
                    ui.end_row();
                    ui.label("Game container");
                    changed |= ui.add(egui::TextEdit::singleline(&mut balancer.game_container).hint_text("empty: no container changes").desired_width(320.0)).changed();
                    ui.end_row();
                    ui.label("CPUs for it");
                    ui.horizontal(|ui| {
                        changed |= ui.add(egui::DragValue::new(&mut balancer.min_cpus).range(0.5..=64.0).speed(0.5).prefix("at least ")).changed();
                        changed |= ui.add(egui::DragValue::new(&mut balancer.max_cpus).range(0.5..=128.0).speed(0.5).prefix("at most ")).changed();
                        changed |= ui.add(egui::DragValue::new(&mut balancer.games_per_cpu).range(1..=20).prefix("+1 CPU per ").suffix(" games")).changed();
                    });
                    ui.end_row();
                });
                if balancer.calm_percent >= balancer.busy_percent {
                    balancer.calm_percent = balancer.busy_percent.saturating_sub(10).max(10);
                }
                if balancer.max_cpus < balancer.min_cpus {
                    balancer.max_cpus = balancer.min_cpus;
                }
                if changed {
                    self.save_settings();
                }
                ui.add_space(4.0);
                let status = self.balancer_status();
                ui.label(RichText::new(status).size(12.0).color(if self.settings.balancer.enabled { TEXT } else { MUTED }));
                let log: Vec<String> = self.server_view.balancer.lock().map(|state| state.log.iter().skip(1).take(6).cloned().collect()).unwrap_or_default();
                for line in log {
                    ui.label(RichText::new(line).size(11.0).color(MUTED));
                }
                ui.label(RichText::new("Putting a program back to normal priority needs admin rights on Linux. Without them it stays lower until it restarts, and the log says so.").size(11.0).color(MUTED));
            });
    }

    fn refresh_server_stats(&mut self, ctx: &egui::Context) {
        if self.server_view.pending.is_some() {
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let wake = ctx.clone();
        let idrac = self.idrac_config();
        thread::spawn(move || {
            let _ = sender.send(server::read_all(&idrac));
            wake.request_repaint();
        });
        self.server_view.pending = Some(receiver);
    }

    /// The iDRAC form: where it is, who to sign in as, and its certificate.
    fn idrac_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if let Some(receiver) = &self.server_view.fingerprint_check {
            if let Ok(found) = receiver.try_recv() {
                self.server_view.fingerprint_seen = Some(found);
                self.server_view.fingerprint_check = None;
            }
        }
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("iDRAC (Dell PowerEdge)").size(15.0).strong().color(TEXT));
                ui.label(RichText::new("iDRAC is the PowerEdge's own management chip. With it, Stratagem can also read temperatures, fans, power, the RAID controller and the server's health, even from another computer on your network. Use an iDRAC user that can only read if you like: reading is all this page does.").size(11.5).color(MUTED));
                ui.add_space(4.0);
                let mut changed = false;
                egui::Grid::new("idrac-form").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("Address");
                    changed |= ui.add(egui::TextEdit::singleline(&mut self.settings.idrac_address).hint_text("192.168.1.120").desired_width(260.0)).changed();
                    ui.end_row();
                    ui.label("User name");
                    changed |= ui.add(egui::TextEdit::singleline(&mut self.settings.idrac_user).hint_text("root").desired_width(260.0)).changed();
                    ui.end_row();
                    ui.label("Password");
                    let hint = if self.idrac_password.is_empty() { "iDRAC password" } else { "saved (type to change)" };
                    ui.add(egui::TextEdit::singleline(&mut self.server_view.password_draft).password(true).hint_text(hint).desired_width(260.0));
                    ui.end_row();
                });
                if changed {
                    // A new address needs its certificate checked again.
                    self.settings.idrac_fingerprint.clear();
                    self.server_view.fingerprint_seen = None;
                }
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() {
                        if !self.server_view.password_draft.is_empty() {
                            let password = std::mem::take(&mut self.server_view.password_draft);
                            match save_idrac_password(&data_dir().join(IDRAC_SECRET), &password) {
                                Ok(()) => {
                                    self.idrac_password = password;
                                    self.server_view.idrac_message = "Saved. The password is kept in its own protected file, not in settings.json.".to_owned();
                                    self.log("iDRAC password saved (not shown).");
                                }
                                Err(error) => self.server_view.idrac_message = format!("Couldn't save the password: {error}"),
                            }
                        } else {
                            self.server_view.idrac_message = "Saved.".to_owned();
                        }
                        self.save_settings();
                        self.refresh_server_stats(ctx);
                    }
                    let checking = self.server_view.fingerprint_check.is_some();
                    if ui.add_enabled(!checking, egui::Button::new(if checking { "Checking..." } else { "Check certificate" })).clicked() {
                        let (sender, receiver) = mpsc::channel();
                        let config = self.idrac_config();
                        let wake = ctx.clone();
                        thread::spawn(move || {
                            let _ = sender.send(crate::idrac::fetch_fingerprint(&config));
                            wake.request_repaint();
                        });
                        self.server_view.fingerprint_check = Some(receiver);
                    }
                    if ui.button("Forget iDRAC").clicked() {
                        let _ = save_idrac_password(&data_dir().join(IDRAC_SECRET), "");
                        self.idrac_password.clear();
                        self.settings.idrac_address.clear();
                        self.settings.idrac_user.clear();
                        self.settings.idrac_fingerprint.clear();
                        self.server_view.fingerprint_seen = None;
                        self.server_view.idrac_message = "iDRAC's address, user, password and certificate are forgotten.".to_owned();
                        self.save_settings();
                    }
                });
                match self.server_view.fingerprint_seen.clone() {
                    Some(Ok(fingerprint)) if fingerprint != self.settings.idrac_fingerprint => {
                        ui.label(RichText::new("iDRAC's certificate fingerprint (SHA-256):").color(TEXT));
                        ui.label(RichText::new(&fingerprint).monospace().size(11.0).color(ACCENT));
                        ui.label(RichText::new("Check it matches what iDRAC itself shows (in iDRAC's web page: iDRAC Settings > Services > Web Server > SSL certificate). Trusting it means the app talks only to this iDRAC and refuses any other.").size(11.5).color(MUTED));
                        if ui.button("Trust this certificate").clicked() {
                            self.settings.idrac_fingerprint = fingerprint;
                            self.server_view.fingerprint_seen = None;
                            self.server_view.idrac_message = "Certificate trusted.".to_owned();
                            self.save_settings();
                            self.refresh_server_stats(ctx);
                        }
                    }
                    Some(Err(error)) => {
                        ui.label(RichText::new(error).color(AMBER));
                    }
                    _ => {}
                }
                let config = self.idrac_config();
                let (dot, line) = if config.is_set_up() {
                    match (&self.server_view.idrac_error, &self.server_view.stats) {
                        (Some(error), _) => (AMBER, format!("Couldn't read iDRAC: {error}")),
                        (None, Some(stats)) if stats.hardware_from.starts_with("iDRAC") => (GREEN, format!("Reading {}.", stats.hardware_from)),
                        _ => (MUTED, "Reading iDRAC...".to_owned()),
                    }
                } else if config.fingerprint.is_empty() && !config.address.trim().is_empty() {
                    (MUTED, "Next: Check certificate, then trust it.".to_owned())
                } else {
                    (MUTED, "Not set up. Type the address, user name and password, Save, then Check certificate.".to_owned())
                };
                ui.horizontal_wrapped(|ui| {
                    status_dot(ui, dot);
                    ui.label(RichText::new(line).size(11.5).color(if dot == AMBER { AMBER } else { MUTED }));
                });
                if !self.server_view.idrac_message.is_empty() {
                    ui.label(RichText::new(&self.server_view.idrac_message).size(11.0).color(MUTED));
                }
            });
    }

    pub(crate) fn server_settings_page(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if let Some(receiver) = &self.server_view.pending {
            if let Ok((stats, idrac_error)) = receiver.try_recv() {
                self.server_view.stats = Some(stats);
                self.server_view.idrac_error = idrac_error;
                self.server_view.read_at = Some(Instant::now());
                self.server_view.pending = None;
            }
        }
        let stale = self
            .server_view
            .read_at
            .is_none_or(|at| at.elapsed() >= REFRESH);
        if self.server_view.stats.is_none() || (self.server_view.auto_refresh && stale) {
            self.refresh_server_stats(&ctx);
        }
        if self.server_view.auto_refresh {
            ctx.request_repaint_after(Duration::from_secs(1));
        }

        egui::Frame::group(ui.style())
            .fill(PANEL)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.label(RichText::new("These are the stats of the computer this app runs on, plus the server's hardware once iDRAC is set up below. Stratagem can read them in the chat too, with its server_stats tool. It only reads: nothing here changes the server, and nothing leaves this computer.").color(TEXT));
                if ui.checkbox(&mut self.settings.server_stats, "Let Stratagem read these stats in the chat").changed() {
                    self.save_settings();
                }
                if ui.checkbox(&mut self.settings.server_jobs, "Let Stratagem ask to do server jobs").changed() {
                    self.save_settings();
                }
                ui.label(RichText::new("Server jobs: start, stop or restart a service, restart or shut down the server, switch it on (with iDRAC). Each one asks you in the chat every time, and restarting or shutting down the whole server needs a second tick. Deleting files or disks, firmware, fan speeds and forced power-offs are left out.").size(11.5).color(MUTED));
            });
        ui.add_space(12.0);

        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let title = match &self.server_view.stats {
                        Some(stats) if !stats.host.is_empty() => {
                            format!("{} ({})", stats.host, stats.os)
                        }
                        _ => "This computer".to_owned(),
                    };
                    ui.label(RichText::new(title).size(15.0).strong().color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let busy = self.server_view.pending.is_some();
                        if ui
                            .add_enabled(
                                !busy,
                                egui::Button::new(if busy { "Reading..." } else { "Refresh" }),
                            )
                            .clicked()
                        {
                            self.refresh_server_stats(&ctx);
                        }
                        ui.checkbox(&mut self.server_view.auto_refresh, "Every 10 s");
                    });
                });
                ui.add_space(6.0);
                let Some(stats) = self.server_view.stats.clone() else {
                    ui.label(RichText::new("Reading the stats...").color(MUTED));
                    return;
                };
                let warnings = server::warnings(&stats);
                let warned = |words: &[&str]| {
                    warnings
                        .iter()
                        .any(|warning| words.iter().any(|word| warning.contains(word)))
                };
                let rows: [(&str, &str, bool); 11] = [
                    ("CPU", "cpu", false),
                    ("Memory", "memory", warned(&["memory is"])),
                    ("Disks", "disks", warned(&["full"])),
                    (
                        "RAID",
                        "raid",
                        stats
                            .raid
                            .iter()
                            .any(|raid| !raid.health.is_empty() && !raid.health.starts_with("OK")),
                    ),
                    ("Temps", "temps", warned(&["is hot"])),
                    (
                        "Fans",
                        "fans",
                        stats
                            .fans
                            .iter()
                            .any(|fan| !fan.health.is_empty() && fan.health != "OK"),
                    ),
                    (
                        "Power",
                        "power",
                        stats
                            .psus
                            .iter()
                            .any(|psu| !psu.health.is_empty() && psu.health != "OK"),
                    ),
                    ("Network", "network", false),
                    ("Services", "services", !stats.services_failed.is_empty()),
                    ("Uptime", "uptime", false),
                    ("Programs", "processes", false),
                ];
                for (label, part, warn) in rows {
                    stat_row(ui, label, &server::report(&stats, part), warn);
                }
                ui.add_space(6.0);
                let summary = if warnings.is_empty() {
                    "Nothing needs a look.".to_owned()
                } else {
                    format!("Needs a look: {}.", warnings.join("; "))
                };
                ui.label(
                    RichText::new(summary)
                        .strong()
                        .color(if warnings.is_empty() { GREEN } else { AMBER }),
                );
                if let Some(at) = self.server_view.read_at {
                    ui.label(
                        RichText::new(format!("Read {} s ago.", at.elapsed().as_secs()))
                            .size(11.0)
                            .color(MUTED),
                    );
                }
            });
        ui.add_space(12.0);
        self.balancer_card(ui);
        ui.add_space(12.0);
        self.idrac_card(ui, &ctx);
    }
}
