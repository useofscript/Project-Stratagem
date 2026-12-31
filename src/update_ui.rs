//! Settings > Updates and the "new version" bar above the chat.
//!
//! The app always asks twice: once before it downloads a new version and once
//! before it installs it. See `updates.rs` for where updates come from and how
//! they are checked.

use super::*;
use crate::updates::{self, Status};

/// Where downloads wait until they're installed.
pub(crate) fn downloads_folder() -> PathBuf {
    data_dir().join("updates")
}

fn megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

/// What the buttons asked for, done after drawing.
enum Action {
    Check,
    Download(updates::Release),
    Install(PathBuf),
    NotNow(updates::Version),
}

impl StratagemApp {
    /// Runs once when the app opens: tidies up after an earlier update and,
    /// if Settings allows it, looks for a newer version.
    pub(crate) fn start_updater(&mut self) {
        if let Ok(exe) = env::current_exe() {
            updates::clean_up(&exe, &downloads_folder());
        }
        // Debug builds only: pretend a release was found, for screenshots.
        if cfg!(debug_assertions)
            && let Some(version) = env::var("STRATAGEM_DEMO_UPDATE")
                .ok()
                .and_then(|text| updates::Version::parse(&text))
        {
            let base = format!(
                "https://github.com/{}/releases/download/{version}",
                updates::OWNER_REPO
            );
            self.updater.set(Status::Available(updates::Release {
                tag: version.to_string(),
                version,
                page: format!(
                    "https://github.com/{}/releases/tag/{version}",
                    updates::OWNER_REPO
                ),
                notes: "Demo release notes.".to_owned(),
                exe_url: Some(format!("{base}/{}", updates::EXE_ASSET)),
                exe_size: 9 * 1024 * 1024,
                sums_url: Some(format!("{base}/{}", updates::SUMS_ASSET)),
            }));
            return;
        }
        let demo = env::var_os("STRATAGEM_DEMO_SETTINGS").is_some()
            || env::var_os("STRATAGEM_DEMO_SEND").is_some();
        if self.settings.check_updates_on_start && !demo {
            self.updater.start_check();
        }
    }

    fn run_update_action(&mut self, action: Action, ctx: &egui::Context) {
        match action {
            Action::Check => {
                self.updater.dismissed = None;
                self.updater.start_check();
            }
            Action::Download(release) => {
                self.log(format!(
                    "Downloading Project Stratagem {} from its GitHub release.",
                    release.version
                ));
                self.updater.start_download(release, downloads_folder());
            }
            Action::Install(path) => self.install_update(&path, ctx),
            Action::NotNow(version) => self.updater.dismissed = Some(version),
        }
    }

    /// Swaps in the checked download, then opens the new version and closes this one.
    fn install_update(&mut self, downloaded: &Path, ctx: &egui::Context) {
        if !cfg!(windows) {
            self.updater.set(Status::Failed(
                "Updating itself only works in the Windows app.".to_owned(),
            ));
            return;
        }
        let exe = match env::current_exe() {
            Ok(exe) => exe,
            Err(error) => {
                self.updater.set(Status::Failed(format!(
                    "Couldn't find where the app is: {error}"
                )));
                return;
            }
        };
        if let Err(error) = updates::swap_in(&exe, downloaded) {
            self.log(&error);
            self.updater.set(Status::Failed(error));
            return;
        }
        self.log("Installed the new version. Restarting the app.");
        // The new copy starts the model itself, so stop this copy's services first.
        self.stop_all();
        match Command::new(&exe).spawn() {
            Ok(_) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Err(error) => {
                let message = format!(
                    "The new version is installed but didn't open by itself ({error}). Close this window and open Project Stratagem again."
                );
                self.log(&message);
                self.updater.set(Status::Failed(message));
            }
        }
    }

    /// The bar above the chat when a new version is found or downloaded.
    pub(crate) fn update_banner(&mut self, ui: &mut egui::Ui) {
        let status = self.updater.status();
        let text = match &status {
            Status::Available(release) if self.updater.dismissed != Some(release.version) => {
                format!(
                    "Project Stratagem {} is out (you have {}).",
                    release.version,
                    updates::current_version()
                )
            }
            Status::Downloading(release) => format!(
                "Downloading Project Stratagem {}: {}",
                release.version,
                megabytes(self.updater.progress.load(Ordering::Relaxed))
            ),
            Status::Ready(release, _) if self.updater.dismissed != Some(release.version) => {
                format!(
                    "Project Stratagem {} is downloaded and checked. Install it and restart the app?",
                    release.version
                )
            }
            _ => return,
        };
        let busy = self.streaming();
        let mut action = None;
        egui::Panel::top("app-update")
            .frame(
                egui::Frame::NONE
                    .fill(CARD)
                    .inner_margin(egui::Margin::symmetric(22, 8)),
            )
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(text).size(12.5).color(TEXT));
                    match &status {
                        Status::Available(release) if release.installable() => {
                            if ui.button("Download it").clicked() {
                                action = Some(Action::Download(release.clone()));
                            }
                        }
                        Status::Available(release) => {
                            ui.hyperlink_to("Open its page", &release.page);
                        }
                        Status::Ready(_, path) => {
                            if ui
                                .add_enabled(!busy, egui::Button::new("Install and restart"))
                                .on_disabled_hover_text("Wait for the answer to finish")
                                .clicked()
                            {
                                action = Some(Action::Install(path.clone()));
                            }
                        }
                        _ => {}
                    }
                    if let Status::Available(release) | Status::Ready(release, _) = &status
                        && ui.button("Not now").clicked()
                    {
                        action = Some(Action::NotNow(release.version));
                    }
                });
            });
        if let Some(action) = action {
            self.run_update_action(action, &ui.ctx().clone());
        }
    }

    /// Settings > Updates.
    pub(crate) fn updates_page(&mut self, ui: &mut egui::Ui) {
        let status = self.updater.status();
        let busy = self.streaming();
        let mut action = None;
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (color, headline) = match &status {
                        Status::Idle => (MUTED, "Not checked yet".to_owned()),
                        Status::Checking => (AMBER, "Checking GitHub...".to_owned()),
                        Status::UpToDate => (GREEN, "You have the newest version".to_owned()),
                        Status::Available(release) => (AMBER, format!("Version {} is out", release.version)),
                        Status::Downloading(release) => (AMBER, format!("Downloading version {}...", release.version)),
                        Status::Ready(release, _) => (GREEN, format!("Version {} is downloaded and checked", release.version)),
                        Status::Failed(_) => (RED, "The last try didn't work".to_owned()),
                    };
                    status_dot(ui, color);
                    ui.label(RichText::new(headline).size(16.0).strong());
                });
                ui.label(RichText::new(format!("This copy is version {}.", updates::current_version())).color(MUTED).size(11.5));
                if let Some(when) = self.updater.last_checked.lock().ok().and_then(|when| when.clone()) {
                    ui.label(RichText::new(format!("Last checked {when}.")).color(MUTED).size(11.5));
                }
                ui.add_space(6.0);
                match &status {
                    Status::Available(release) => {
                        if release.installable() {
                            let size = if release.exe_size > 0 { format!(" ({})", megabytes(release.exe_size)) } else { String::new() };
                            ui.label(format!("Download it{size}? Nothing is installed until you say so."));
                        } else {
                            ui.label(RichText::new("This release has no checksum file, so the app won't install it by itself. You can get it from its page.").color(AMBER));
                        }
                        if !release.notes.is_empty() {
                            ui.add_space(4.0);
                            ui.label(RichText::new("What's new").strong());
                            ui.label(RichText::new(&release.notes).size(12.0).color(Color32::from_rgb(200, 205, 212)));
                        }
                    }
                    Status::Downloading(release) => {
                        let done = self.updater.progress.load(Ordering::Relaxed);
                        if release.exe_size > 0 {
                            ui.add(egui::ProgressBar::new((done as f32 / release.exe_size as f32).min(1.0)).text(format!("{} of {}", megabytes(done), megabytes(release.exe_size))));
                        } else {
                            ui.label(megabytes(done));
                        }
                    }
                    Status::Ready(..) => {
                        ui.label("Install it now? The app closes and opens again as the new version. Your chats, settings and models stay as they are.");
                    }
                    Status::Failed(error) => {
                        ui.label(RichText::new(error).color(RED));
                    }
                    _ => {}
                }
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    let checking = self.updater.busy();
                    if ui.add_enabled(!checking, egui::Button::new("Check for updates")).clicked() {
                        action = Some(Action::Check);
                    }
                    match &status {
                        Status::Available(release) => {
                            if release.installable() && ui.button(RichText::new("Download it").strong()).clicked() {
                                action = Some(Action::Download(release.clone()));
                            }
                            ui.hyperlink_to("Open its page", &release.page);
                        }
                        Status::Ready(_, path) => {
                            if ui
                                .add_enabled(!busy, egui::Button::new(RichText::new("Install and restart").strong()))
                                .on_disabled_hover_text("Wait for the answer to finish")
                                .clicked()
                            {
                                action = Some(Action::Install(path.clone()));
                            }
                        }
                        _ => {}
                    }
                });
            });
        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("When to check");
                if ui.checkbox(&mut self.settings.check_updates_on_start, "Check for updates when the app opens").changed() {
                    self.save_settings();
                }
                ui.label(
                    RichText::new(format!(
                        "Updates come only from Stratagem's own GitHub releases ({}). A download is kept only if it matches the checksum file in the same release, and the app always asks before it downloads and again before it installs. Checking sends nothing about you or this PC.",
                        updates::OWNER_REPO
                    ))
                    .color(MUTED)
                    .size(11.0),
                );
            });
        if let Some(action) = action {
            self.run_update_action(action, &ui.ctx().clone());
        }
    }
}
