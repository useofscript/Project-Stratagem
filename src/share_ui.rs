//! Settings > Share with apps: let roleplay front ends (SillyTavern and the
//! like) and sites that take a custom OpenAI-style "proxy" address use
//! Stratagem as their model.
//!
//! The model server opens a second address just for them (see
//! `model/stratagem_model/share.py`). It is off by default, listens on this PC
//! only unless the user also allows their home network, and always needs the
//! key shown here. Reaching it from the internet is the user's own choice and
//! is described in docs/SHARING.md; the app never sets that up.

use super::*;

/// The share address's settings, saved with the rest in settings.json.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ShareSettings {
    pub enabled: bool,
    pub port: u16,
    /// Listen on every network address instead of this PC only.
    pub network: bool,
    pub key: String,
    /// Browser sites allowed to call it: `*` or a comma-separated list.
    pub sites: String,
}

impl Default for ShareSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            port: 11437,
            network: false,
            key: String::new(),
            sites: "*".to_owned(),
        }
    }
}

/// The server refuses shorter keys (share.py MIN_KEY_CHARS).
pub(crate) const MIN_KEY_CHARS: usize = 16;

/// A new random key, like `sk-stratagem-3f9c...` (64 random hex characters).
pub(crate) fn new_key() -> String {
    format!(
        "sk-stratagem-{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

/// The address to paste into other apps.
pub(crate) fn base_url(settings: &ShareSettings) -> String {
    format!("http://127.0.0.1:{}/v1", settings.port)
}

/// Why these settings can't start, if they can't.
pub(crate) fn problem(settings: &ShareSettings, model_port: u16) -> Option<String> {
    if !(1024..=65535).contains(&settings.port) {
        return Some("The share port must be between 1024 and 65535.".to_owned());
    }
    if settings.port == model_port {
        return Some("The share port must differ from the model's own port.".to_owned());
    }
    if settings.key.trim().chars().count() < MIN_KEY_CHARS {
        return Some(format!(
            "The key must be at least {MIN_KEY_CHARS} characters. Press Make a new key."
        ));
    }
    if settings.key.chars().any(char::is_whitespace) {
        return Some("The key can't contain spaces.".to_owned());
    }
    None
}

/// Extra arguments for the model server, and the key to hand it, when
/// sharing is on and the settings are usable.
pub(crate) fn launch_args(
    settings: &ShareSettings,
    model_port: u16,
) -> Option<(Vec<String>, String)> {
    if !settings.enabled || problem(settings, model_port).is_some() {
        return None;
    }
    let host = if settings.network {
        "0.0.0.0"
    } else {
        "127.0.0.1"
    };
    let sites = if settings.sites.trim().is_empty() {
        "*"
    } else {
        settings.sites.trim()
    };
    Some((
        vec![
            "--share-port".to_owned(),
            settings.port.to_string(),
            "--share-host".to_owned(),
            host.to_owned(),
            "--cors-origins".to_owned(),
            sites.to_owned(),
        ],
        settings.key.trim().to_owned(),
    ))
}

impl StratagemApp {
    pub(crate) fn share_settings_page(&mut self, ui: &mut egui::Ui) {
        let model_port = self.settings.native_model_port;
        let open = self.settings.share.enabled && port_is_open(self.settings.share.port);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (colour, text) = match (self.settings.share.enabled, open) {
                        (false, _) => (MUTED, "Sharing is off"),
                        (true, true) => (GREEN, "Other apps can use Stratagem now"),
                        (true, false) => (AMBER, "Sharing is on, but the model isn't running with it yet"),
                    };
                    status_dot(ui, colour);
                    ui.label(RichText::new(text).size(16.0).strong());
                });
                ui.label(
                    RichText::new(
                        "Roleplay front ends (like SillyTavern) and sites that ask for a custom OpenAI-compatible URL, \
                         or a \"proxy\", can use Stratagem as their model. They get the same model as this chat window.",
                    )
                    .color(MUTED)
                    .size(11.0),
                );
            });
        ui.add_space(12.0);

        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Settings");
                if ui.checkbox(&mut self.settings.share.enabled, "Let other apps use Stratagem").changed()
                    && self.settings.share.enabled
                    && self.settings.share.key.trim().is_empty()
                {
                    self.settings.share.key = new_key();
                }
                ui.horizontal(|ui| {
                    ui.label("Port");
                    ui.add(egui::DragValue::new(&mut self.settings.share.port).range(1024..=65535));
                });
                ui.checkbox(&mut self.settings.share.network, "Also allow other devices on my home network");
                if self.settings.share.network {
                    ui.label(
                        RichText::new(
                            "Anyone on your network who has the key can use Stratagem. Windows may ask whether to \
                             allow Python through the firewall.",
                        )
                        .color(AMBER)
                        .size(11.0),
                    );
                }
                ui.add_space(6.0);
                ui.label("Key (other apps send this as their API key)");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.settings.share.key)
                            .password(!self.share_show_key)
                            .desired_width(ui.available_width() - 260.0),
                    );
                    ui.checkbox(&mut self.share_show_key, "Show");
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(self.settings.share.key.trim().to_owned());
                        self.saved_message = "Share key copied".to_owned();
                    }
                    if ui.button("Make a new key").clicked() {
                        self.settings.share.key = new_key();
                        self.saved_message = "New key made. Save to use it; apps with the old key stop working.".to_owned();
                    }
                });
                ui.add_space(6.0);
                ui.label("Browser sites allowed to connect");
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.share.sites)
                        .hint_text("* (any site that has the key), or https://site-one.com, https://site-two.com")
                        .desired_width(ui.available_width()),
                );
                if let Some(problem) = problem(&self.settings.share, model_port)
                    && self.settings.share.enabled {
                        ui.label(RichText::new(problem).color(RED).size(11.0));
                    }
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Save and restart the model").clicked() {
                        self.save_settings();
                        if self.process_running("native-model") {
                            self.stop_native_model();
                        }
                        if self.start_native_model() {
                            self.saved_message = "Saved. The model is restarting with the new share settings.".to_owned();
                        }
                    }
                    if ui.button("Save").clicked() {
                        self.save_settings();
                    }
                });
            });
        ui.add_space(12.0);

        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("What to type into the other app");
                let base = base_url(&self.settings.share);
                egui::Grid::new("stratagem-share-fields").spacing([14.0, 8.0]).show(ui, |ui| {
                    ui.label(RichText::new("API address / proxy URL").color(MUTED));
                    ui.label(RichText::new(&base).monospace());
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(base.clone());
                        self.saved_message = "Address copied".to_owned();
                    }
                    ui.end_row();
                    let chat = format!("{base}/chat/completions");
                    ui.label(RichText::new("Full chat address (if it asks)").color(MUTED));
                    ui.label(RichText::new(&chat).monospace());
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(chat);
                        self.saved_message = "Chat address copied".to_owned();
                    }
                    ui.end_row();
                    ui.label(RichText::new("API key").color(MUTED));
                    ui.label("The key above");
                    ui.end_row();
                    ui.label(RichText::new("Model name").color(MUTED));
                    ui.label(RichText::new("stratagem-native (any name works)").monospace());
                    ui.end_row();
                });
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Temperature, top-p, repetition penalty, max tokens and stop words from the other app are used. \
                         A site on the internet can't reach 127.0.0.1 on your PC; docs/SHARING.md explains the choices \
                         if you want that. The app doesn't set any of it up.",
                    )
                    .color(MUTED)
                    .size(11.0),
                );
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharing_is_off_and_local_by_default() {
        let settings = ShareSettings::default();
        assert!(!settings.enabled && !settings.network);
        assert_eq!(launch_args(&settings, 11436), None);
        assert_eq!(base_url(&settings), "http://127.0.0.1:11437/v1");
    }

    #[test]
    fn new_keys_are_long_and_different() {
        let (first, second) = (new_key(), new_key());
        assert!(first.starts_with("sk-stratagem-") && first.len() == 13 + 64);
        assert_ne!(first, second);
    }

    #[test]
    fn launch_needs_a_usable_key_and_port() {
        let mut settings = ShareSettings {
            enabled: true,
            ..ShareSettings::default()
        };
        assert!(problem(&settings, 11436).unwrap().contains("at least"));
        assert_eq!(launch_args(&settings, 11436), None);
        settings.key = "has spaces in the middle of it".to_owned();
        assert!(problem(&settings, 11436).is_some());
        settings.key = new_key();
        settings.port = 11436;
        assert!(problem(&settings, 11436).unwrap().contains("differ"));
        settings.port = 11437;
        let (args, key) = launch_args(&settings, 11436).expect("usable");
        assert_eq!(key, settings.key);
        assert_eq!(
            args,
            [
                "--share-port",
                "11437",
                "--share-host",
                "127.0.0.1",
                "--cors-origins",
                "*"
            ]
        );
        settings.network = true;
        settings.sites = " https://chat.example.com ".to_owned();
        let (args, _) = launch_args(&settings, 11436).unwrap();
        assert_eq!(&args[3], "0.0.0.0");
        assert_eq!(&args[5], "https://chat.example.com");
    }

    #[test]
    fn old_settings_files_load_with_sharing_off() {
        let loaded: ShareSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(loaded, ShareSettings::default());
    }
}
