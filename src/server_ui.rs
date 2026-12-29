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
    pub pending: Option<mpsc::Receiver<Stats>>,
    pub auto_refresh: bool,
}

impl Default for ServerUiState {
    fn default() -> Self {
        Self {
            stats: None,
            read_at: None,
            pending: None,
            auto_refresh: true,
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

impl StratagemApp {
    fn refresh_server_stats(&mut self, ctx: &egui::Context) {
        if self.server_view.pending.is_some() {
            return;
        }
        let (sender, receiver) = mpsc::channel();
        let wake = ctx.clone();
        thread::spawn(move || {
            let _ = sender.send(server::read_local());
            wake.request_repaint();
        });
        self.server_view.pending = Some(receiver);
    }

    pub(crate) fn server_settings_page(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        if let Some(receiver) = &self.server_view.pending {
            if let Ok(stats) = receiver.try_recv() {
                self.server_view.stats = Some(stats);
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
                ui.label(RichText::new("These are the stats of the computer this app runs on. Stratagem can read them in the chat too, with its server_stats tool. It only reads: nothing here changes the server, and nothing leaves this computer.").color(TEXT));
                if ui.checkbox(&mut self.settings.server_stats, "Let Stratagem read these stats in the chat").changed() {
                    self.save_settings();
                }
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
    }
}
