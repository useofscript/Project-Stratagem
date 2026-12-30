//! Settings > Tools (MCP): add tool servers, choose what they may do, check them.

use super::*;
use crate::mcp::{self, CheckResult, McpServer, Permission};
use std::sync::mpsc;

#[derive(Default)]
pub(crate) struct McpUiState {
    pub new_id: String,
    pub new_command: String,
    pub new_args: String,
    pub form_error: String,
    pub form_hint: String,
    pub checks: HashMap<String, mpsc::Receiver<Result<CheckResult, String>>>,
    pub status: HashMap<String, String>,
}

fn permission_picker(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, value: &mut Permission) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(value.label())
        .width(170.0)
        .show_ui(ui, |ui| {
            for option in Permission::ALL {
                ui.selectable_value(value, option, option.label());
            }
        });
}

fn tool_picker(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, value: &mut Option<Permission>) {
    let text = value.map(Permission::label).unwrap_or("Same as server");
    egui::ComboBox::from_id_salt(id).selected_text(text).width(150.0).show_ui(ui, |ui| {
        ui.selectable_value(value, None, "Same as server");
        for option in Permission::ALL {
            ui.selectable_value(value, Some(option), option.label());
        }
    });
}

impl StratagemApp {
    /// Writes the MCP files next to settings.json.
    pub(crate) fn save_mcp_files(&mut self) {
        if let Err(error) = mcp::save_files(&data_dir(), &self.settings.mcp_servers) {
            self.log(format!("Could not save MCP tool settings: {error}"));
            self.saved_message = format!("Could not save MCP tool settings: {error}");
        }
    }

    fn poll_mcp_checks(&mut self) {
        let mut finished = Vec::new();
        for (id, receiver) in &self.mcp.checks {
            if let Ok(result) = receiver.try_recv() {
                finished.push((id.clone(), result));
            }
        }
        for (id, result) in finished {
            self.mcp.checks.remove(&id);
            match result {
                Ok(found) => {
                    let count = found.tools.len();
                    let name = if found.server_name.is_empty() { String::new() } else { format!(" ({})", found.server_name) };
                    if let Some(server) = self.settings.mcp_servers.iter_mut().find(|server| server.id == id) {
                        let studio = crate::gnb_studio::is_studio(server) || found.server_name == crate::gnb_studio::SERVER_NAME;
                        let tools = if studio { crate::gnb_studio::short_descriptions(found.tools) } else { found.tools };
                        server.tools = mcp::merge_tools(&server.tools, tools);
                        crate::gnb_studio::apply_starting_permissions(server);
                    }
                    self.mcp.status.insert(id.clone(), format!("Started fine{name} and offers {count} tool{}. Save to keep the list.", if count == 1 { "" } else { "s" }));
                    self.log(format!("MCP server {id} checked: {count} tools."));
                }
                Err(error) => {
                    self.mcp.status.insert(id.clone(), error.clone());
                    self.log(format!("MCP server {id} check failed: {error}"));
                }
            }
        }
    }

    fn start_mcp_check(&mut self, index: usize, ctx: &egui::Context) {
        let server = &self.settings.mcp_servers[index];
        let (sender, receiver) = mpsc::channel();
        let command = server.command.trim().to_owned();
        let args = server.args.clone();
        let wake = ctx.clone();
        thread::spawn(move || {
            let result = mcp::check_server(&command, &args, mcp::check_timeout(&command)).map_err(|error| {
                if mcp::downloads_first(&command) && error.contains("didn't answer in time") {
                    format!("{error} If it was still downloading, press Check & list tools again.")
                } else {
                    error
                }
            });
            let _ = sender.send(result);
            wake.request_repaint();
        });
        let note = if mcp::downloads_first(&server.command) {
            "Starting the server and asking for its tools… The first start can take a minute or two while it downloads."
        } else {
            "Starting the server and asking for its tools…"
        };
        self.mcp.status.insert(server.id.clone(), note.to_owned());
        self.mcp.checks.insert(server.id.clone(), receiver);
    }

    fn add_mcp_server(&mut self) {
        let id = self.mcp.new_id.trim().to_owned();
        let command = self.mcp.new_command.trim().to_owned();
        let result = mcp::validate_new(&self.settings.mcp_servers, &id, &command)
            .and_then(|_| mcp::split_args(&self.mcp.new_args));
        match result {
            Ok(args) => {
                self.settings.mcp_servers.push(McpServer { id, command, args, enabled: true, permission: Permission::Ask, tools: Vec::new() });
                self.mcp.new_id.clear();
                self.mcp.new_command.clear();
                self.mcp.new_args.clear();
                self.mcp.form_error.clear();
                self.mcp.form_hint.clear();
                self.save_settings();
            }
            Err(error) => self.mcp.form_error = error,
        }
    }

    pub(crate) fn tools_settings_page(&mut self, ui: &mut egui::Ui) {
        self.poll_mcp_checks();
        let ctx = ui.ctx().clone();
        egui::Frame::group(ui.style())
            .fill(PANEL)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.label(RichText::new("MCP servers are small programs on this PC that give Stratagem tools, like reading files or searching notes. Only add programs you trust.").color(TEXT));
                ui.label(RichText::new("When Stratagem asks for a tool in the chat, the app checks the permission you pick here before it runs.").size(11.5).color(MUTED));
            });
        ui.add_space(12.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Run code (sandbox)").size(15.0).strong().color(TEXT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let before = self.settings.sandbox_permission;
                        permission_picker(ui, "sandbox-permission", &mut self.settings.sandbox_permission);
                        if before != self.settings.sandbox_permission {
                            self.save_settings();
                        }
                    });
                });
                ui.label(RichText::new("Stratagem can run short Python programs, and shell commands when Docker is set up, in a locked-down folder for each chat. They can't read your other files, and they stop after 10 seconds. Writing files in that folder or going online always asks first, even with Always allow.").size(11.5).color(MUTED));
                ui.add_space(4.0);
                let status = self.chat.docker.lock().ok().and_then(|slot| slot.clone());
                ui.horizontal_wrapped(|ui| {
                    match &status {
                        None => {
                            ui.label(RichText::new("Checking for Docker...").size(11.5).color(MUTED));
                        }
                        Some(found) => {
                            status_dot(ui, if found.ready() { GREEN } else { AMBER });
                            ui.label(RichText::new(found.describe()).size(11.5).color(if found.ready() { TEXT } else { AMBER }));
                        }
                    }
                    if ui.small_button("Check again").clicked() {
                        self.chat.check_docker();
                    }
                });
                if status.as_ref().is_some_and(|found| !found.ready()) {
                    ui.label(RichText::new("How to set up Docker: see docs/SANDBOX.md in the Stratagem repository.").size(11.0).color(MUTED));
                }
            });
        ui.add_space(12.0);

        let mut check = None;
        let mut remove = None;
        let mut changed = false;
        if self.settings.mcp_servers.is_empty() {
            ui.label(RichText::new("No tool servers yet. Add one below.").color(MUTED));
        }
        for (index, server) in self.settings.mcp_servers.iter_mut().enumerate() {
            egui::Frame::group(ui.style())
                .fill(CARD)
                .stroke(Stroke::new(1.0, BORDER))
                .inner_margin(egui::Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&server.id).size(17.0).strong());
                        changed |= ui.checkbox(&mut server.enabled, "Switched on").changed();
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Remove").clicked() {
                                remove = Some(index);
                            }
                            let busy = self.mcp.checks.contains_key(&server.id);
                            if ui.add_enabled(!busy, egui::Button::new(if busy { "Checking…" } else { "Check & list tools" })).clicked() {
                                check = Some(index);
                            }
                        });
                    });
                    let line = format!("{} {}", server.command, mcp::join_args(&server.args));
                    ui.label(RichText::new(line.trim()).monospace().size(12.0).color(MUTED));
                    ui.horizontal(|ui| {
                        ui.label("Can Stratagem use this server's tools?");
                        let before = server.permission;
                        permission_picker(ui, ("mcp-server", index), &mut server.permission);
                        changed |= before != server.permission;
                    });
                    if let Some(status) = self.mcp.status.get(&server.id) {
                        ui.label(RichText::new(status).size(12.0).color(AMBER));
                    }
                    let studio = crate::gnb_studio::is_studio(server);
                    if studio {
                        ui.label(RichText::new("Guts & Bolts Studio: it must be open, with \"Let AI apps use Studio (MCP)\" switched on in its Assistant tab.").size(11.5).color(MUTED));
                    }
                    if !server.tools.is_empty() {
                        ui.add_space(4.0);
                        ui.label(RichText::new(format!("TOOLS ({})", server.tools.len())).size(10.0).strong().color(MUTED));
                        for (tool_index, tool) in server.tools.iter_mut().enumerate() {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.set_width((ui.available_width() - 190.0).max(160.0));
                                    ui.label(RichText::new(&tool.name).monospace().size(12.5));
                                    if !tool.description.is_empty() {
                                        let short: String = tool.description.chars().take(160).collect();
                                        ui.add(egui::Label::new(RichText::new(short).size(11.0).color(MUTED)).wrap());
                                    }
                                });
                                if studio && crate::gnb_studio::ALWAYS_ASK.contains(&tool.name.as_str()) {
                                    ui.label(RichText::new("Always asks").size(11.0).color(AMBER))
                                        .on_hover_text("Saving can write over a game file on this PC, so it asks every time.");
                                }
                                let before = tool.permission;
                                tool_picker(ui, ("mcp-tool", index, tool_index), &mut tool.permission);
                                changed |= before != tool.permission;
                            });
                        }
                    }
                });
            ui.add_space(8.0);
        }
        if let Some(index) = check {
            self.start_mcp_check(index, &ctx);
        }
        if let Some(index) = remove {
            let removed = self.settings.mcp_servers.remove(index);
            self.mcp.status.remove(&removed.id);
            changed = true;
        }
        if changed {
            self.saved_message = "Unsaved changes".to_owned();
        }

        ui.add_space(6.0);
        egui::Frame::group(ui.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0, BORDER))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.heading("Add a tool server");
                egui::Grid::new("mcp-add").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label("Name");
                    ui.add(egui::TextEdit::singleline(&mut self.mcp.new_id).hint_text("for example: files").desired_width(260.0));
                    ui.end_row();
                    ui.label("Program");
                    ui.add(egui::TextEdit::singleline(&mut self.mcp.new_command).hint_text("for example: npx").desired_width(260.0));
                    ui.end_row();
                    ui.label("Arguments");
                    ui.add(egui::TextEdit::singleline(&mut self.mcp.new_args).hint_text("for example: -y @modelcontextprotocol/server-filesystem \"C:\\Users\\you\\Documents\"").desired_width(ui.available_width().min(520.0)));
                    ui.end_row();
                });
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Grey text in a box is only an example.").size(11.0).color(MUTED));
                    if ui.small_button("Fill in the files example").on_hover_text("A server that lets Stratagem read your Documents folder. It needs Node.js.").clicked() {
                        let documents = dirs::document_dir().unwrap_or_else(|| PathBuf::from("Documents"));
                        self.mcp.new_id = "files".to_owned();
                        self.mcp.new_command = "npx".to_owned();
                        self.mcp.new_args = mcp::join_args(&["-y".to_owned(), "@modelcontextprotocol/server-filesystem".to_owned(), documents.to_string_lossy().into_owned()]);
                        self.mcp.form_error.clear();
                        self.mcp.form_hint.clear();
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let hover = "Lets Stratagem build and test games in Guts & Bolts Studio. Studio must be open with \"Let AI apps use Studio (MCP)\" switched on in its Assistant tab.";
                    if ui.small_button("Fill in Guts & Bolts Studio").on_hover_text(hover).clicked() {
                        let found = crate::gnb_studio::find_program();
                        self.mcp.new_id = crate::gnb_studio::SERVER_ID.to_owned();
                        self.mcp.new_command = found
                            .as_ref()
                            .map(|path| path.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        self.mcp.new_args = crate::gnb_studio::BRIDGE_ARG.to_owned();
                        self.mcp.form_error.clear();
                        self.mcp.form_hint = if found.is_some() { String::new() } else { crate::gnb_studio::WHERE_IS_IT.to_owned() };
                    }
                });
                ui.label(RichText::new("Put quotes around anything with spaces in it. Adding a server doesn't start it; Check & list tools starts it for a moment, asks for its tool list, then closes it.").size(11.0).color(MUTED));
                if !self.mcp.form_hint.is_empty() {
                    ui.label(RichText::new(&self.mcp.form_hint).size(11.5).color(AMBER));
                }
                if !self.mcp.form_error.is_empty() {
                    ui.label(RichText::new(&self.mcp.form_error).color(RED));
                }
                if ui.button("Add server").clicked() {
                    self.add_mcp_server();
                }
            });
        ui.add_space(12.0);
        self.save_bar(ui);
        ui.label(RichText::new(format!("Saved to mcp_servers.json and mcp_permissions.json in {}", data_dir().display())).size(11.0).color(MUTED));
    }
}
