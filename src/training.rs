//! Settings > Training: how Stratagem's training is going, read straight from
//! the history files the training sessions write on this PC.
//!
//! Every training session adds a line to `StratagemTraining\logs\sessions.jsonl`
//! (see `model/stratagem_model/session_report.py`), and every report card adds
//! one to `logs\report-card.jsonl` (`report_card.py`). This page only reads
//! those files: nothing is sent anywhere and nothing is changed.

use crate::{ACCENT, AMBER, BORDER, CARD, GREEN, MUTED, RED, TEXT};
use chrono::{DateTime, Local, Utc};
use eframe::egui::{self, Color32, RichText, Stroke, Vec2};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub(crate) const SESSIONS_FILE: &str = "sessions.jsonl";
pub(crate) const CARDS_FILE: &str = "report-card.jsonl";
/// How many sessions the table lists.
const TABLE_ROWS: usize = 15;
/// How many text sessions the error score chart draws.
const CHART_POINTS: usize = 60;
/// Sessions normally finish every half hour or so. After this long without
/// one, the page says the runner may have stopped.
const QUIET_AFTER: Duration = Duration::from_secs(3 * 60 * 60);
const RELOAD_EVERY: Duration = Duration::from_secs(30);
/// How many report cards the right-answers chart draws.
const CARD_POINTS: usize = 30;
const GB: u64 = 1024 * 1024 * 1024;
/// Below this much free space the page warns; below `DISK_URGENT` it says
/// sessions are about to fail. A session's checkpoints and word-piece files
/// take a few GB.
const DISK_LOW: u64 = 20 * GB;
const DISK_URGENT: u64 = 5 * GB;

/// The report card subjects, in the order `report_card.py` lists them.
/// `pictures` is the picture report card (`picture_card.py`).
const SUBJECTS: [(&str, &str); 8] = [
    ("facts", "Facts"),
    ("maths", "Maths"),
    ("code", "Code (Luau and Python)"),
    ("tools", "Picking the right tool"),
    ("chat", "Following instructions"),
    ("files", "Reading files"),
    ("gnb", "Guts & Bolts"),
    ("pictures", "Describing pictures"),
];

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Session {
    pub kind: String,
    pub status: String,
    pub model: Option<String>,
    pub finished: Option<DateTime<Utc>>,
    pub minutes: Option<f64>,
    pub start_step: Option<f64>,
    pub end_step: Option<f64>,
    pub start_loss: Option<f64>,
    pub end_loss: Option<f64>,
    pub heldout_loss: Option<f64>,
    pub word_match: Option<f64>,
    pub note: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Subject {
    pub key: String,
    pub right: Option<f64>,
    pub total: Option<f64>,
    pub loss: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Card {
    pub model: String,
    pub card_sha: String,
    pub finished: Option<DateTime<Utc>>,
    pub step: Option<f64>,
    pub right: Option<f64>,
    pub total: Option<f64>,
    pub loss: Option<f64>,
    pub subjects: Vec<Subject>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TrainingLogs {
    pub dir: PathBuf,
    pub found: bool,
    pub sessions: Vec<Session>,
    pub cards: Vec<Card>,
}

fn number(value: Option<&Value>) -> Option<f64> {
    let number = match value? {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().parse().ok()?,
        _ => return None,
    };
    number.is_finite().then_some(number)
}

fn text(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(text) if !text.trim().is_empty() => Some(text.trim().to_owned()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

/// Reads the times the training scripts write: PowerShell's round-trip
/// format (`2026-12-28T18:20:31.1234567Z`) and Python's isoformat.
pub(crate) fn parse_time(value: Option<&Value>) -> Option<DateTime<Utc>> {
    let raw = value?.as_str()?.trim();
    DateTime::parse_from_rfc3339(raw)
        .ok()
        .map(|time| time.with_timezone(&Utc))
        .or_else(|| {
            // A time with no zone at all is taken as UTC, like the scripts write it.
            chrono::NaiveDateTime::parse_from_str(raw, "%Y-%m-%dT%H:%M:%S%.f")
                .ok()
                .map(|time| time.and_utc())
        })
}

/// One JSON object per line. Broken or half-written lines are skipped, so a
/// session that is writing its line right now never breaks the page.
fn json_lines(content: &str) -> impl Iterator<Item = serde_json::Map<String, Value>> + '_ {
    content
        .lines()
        .filter_map(|line| match serde_json::from_str::<Value>(line.trim()) {
            Ok(Value::Object(map)) => Some(map),
            _ => None,
        })
}

pub(crate) fn parse_sessions(content: &str) -> Vec<Session> {
    json_lines(content)
        .map(|row| Session {
            kind: text(row.get("kind")).unwrap_or_else(|| "text".to_owned()),
            status: text(row.get("status")).unwrap_or_else(|| "unknown".to_owned()),
            model: text(row.get("model")),
            finished: parse_time(row.get("finished")),
            minutes: number(row.get("minutes")),
            start_step: number(row.get("start_step")),
            end_step: number(row.get("end_step")),
            start_loss: number(row.get("start_loss")),
            end_loss: number(row.get("end_loss")),
            heldout_loss: number(row.get("heldout_loss")),
            word_match: number(row.get("word_match")),
            note: text(row.get("note")),
            error: text(row.get("error")),
        })
        .collect()
}

pub(crate) fn parse_cards(content: &str) -> Vec<Card> {
    json_lines(content)
        .map(|row| {
            let mut subjects = Vec::new();
            if let Some(Value::Object(map)) = row.get("subjects") {
                for (key, _) in SUBJECTS {
                    if let Some(Value::Object(subject)) = map.get(key) {
                        subjects.push(Subject {
                            key: key.to_owned(),
                            right: number(subject.get("right")),
                            total: number(subject.get("total")),
                            loss: number(subject.get("loss")),
                        });
                    }
                }
            }
            Card {
                model: text(row.get("model")).unwrap_or_else(|| "book".to_owned()),
                card_sha: text(row.get("card_sha256")).unwrap_or_default(),
                finished: parse_time(row.get("finished")),
                step: number(row.get("step")),
                right: number(row.get("right")),
                total: number(row.get("total")),
                loss: number(row.get("loss")),
                subjects,
            }
        })
        .collect()
}

pub(crate) fn load(dir: &Path) -> TrainingLogs {
    let read = |name: &str| fs::read_to_string(dir.join(name)).ok();
    let sessions = read(SESSIONS_FILE);
    let cards = read(CARDS_FILE);
    TrainingLogs {
        dir: dir.to_path_buf(),
        found: sessions.is_some() || cards.is_some(),
        sessions: sessions.as_deref().map(parse_sessions).unwrap_or_default(),
        cards: cards.as_deref().map(parse_cards).unwrap_or_default(),
    }
}

pub(crate) fn kind_name(kind: &str) -> String {
    match kind {
        "text" => "Text",
        "pictures" => "Pictures",
        "picture-download" => "Picture download",
        "chat" => "Chat",
        "chat-data" => "Chat data",
        "chat-skipped" => "Chat (waited)",
        other => other,
    }
    .to_owned()
}

pub(crate) fn status_name(status: &str) -> String {
    match status {
        "success" | "trained" => "worked",
        "downloading" => "downloaded pictures",
        "failed" => "failed",
        other => other,
    }
    .to_owned()
}

fn subject_name(key: &str) -> &str {
    SUBJECTS
        .iter()
        .find(|(id, _)| *id == key)
        .map(|(_, name)| *name)
        .unwrap_or(key)
}

pub(crate) fn score(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.3}"))
        .unwrap_or_else(|| "-".to_owned())
}

pub(crate) fn count(value: Option<f64>) -> String {
    let Some(value) = value else {
        return "-".to_owned();
    };
    for (limit, suffix) in [(1e9, " billion"), (1e6, " million"), (1e3, " thousand")] {
        if value >= limit {
            return format!("{:.1}{suffix}", value / limit);
        }
    }
    format!("{}", value as i64)
}

fn percent(right: Option<f64>, total: Option<f64>) -> String {
    match (right, total) {
        (Some(right), Some(total)) if total > 0.0 => format!("{:.0}%", right / total * 100.0),
        _ => "-".to_owned(),
    }
}

/// "better", "worse" or "same" for an error score (lower is better).
pub(crate) fn change(before: Option<f64>, after: Option<f64>) -> Option<&'static str> {
    let (before, after) = (before?, after?);
    Some(if (after - before).abs() < 1e-9 {
        "same"
    } else if after < before {
        "better"
    } else {
        "worse"
    })
}

/// How long ago, in plain words.
pub(crate) fn ago(when: DateTime<Utc>, now: DateTime<Utc>) -> String {
    let minutes = (now - when).num_minutes();
    if minutes < 1 {
        "just now".to_owned()
    } else if minutes < 60 {
        format!("{minutes} min ago")
    } else if minutes < 48 * 60 {
        let hours = minutes / 60;
        format!("{hours} hour{} ago", if hours == 1 { "" } else { "s" })
    } else {
        format!("{} days ago", minutes / (24 * 60))
    }
}

fn local_time(when: Option<DateTime<Utc>>) -> String {
    when.map(|when| {
        when.with_timezone(&Local)
            .format("%b %d, %H:%M")
            .to_string()
    })
    .unwrap_or_else(|| "-".to_owned())
}

/// The newest session, by finish time (file order when times are missing).
pub(crate) fn latest_session(sessions: &[Session]) -> Option<&Session> {
    sessions
        .iter()
        .enumerate()
        .max_by_key(|(index, session)| (session.finished, *index))
        .map(|(_, session)| session)
}

/// One sentence on where training stands, for the top of the page.
pub(crate) fn headline(logs: &TrainingLogs, now: DateTime<Utc>) -> String {
    let Some(last) = latest_session(&logs.sessions) else {
        return "No training sessions have finished on this PC yet.".to_owned();
    };
    let when = last
        .finished
        .map(|when| format!(" {}", ago(when, now)))
        .unwrap_or_default();
    let what = format!("{} session", kind_name(&last.kind).to_lowercase());
    if last.status == "failed" {
        let reason = last
            .error
            .as_deref()
            .map(|error| format!(": {}", shorten(error, 140)))
            .unwrap_or_default();
        return format!("The last {what} stopped with an error{when}{reason}");
    }
    match (last.start_loss, last.end_loss) {
        (Some(start), Some(end)) => format!(
            "The last {what} finished{when}. Its error score went from {} to {}{}.",
            score(Some(start)),
            score(Some(end)),
            change(Some(start), Some(end))
                .map(|word| format!(" ({word})"))
                .unwrap_or_default()
        ),
        _ => format!(
            "The last {what} finished{when} ({}).",
            status_name(&last.status)
        ),
    }
}

/// True when no session has finished for a while, which usually means the
/// training PC's runner window was closed.
pub(crate) fn looks_stopped(logs: &TrainingLogs, now: DateTime<Utc>) -> bool {
    latest_session(&logs.sessions)
        .and_then(|session| session.finished)
        .is_some_and(|finished| {
            (now - finished)
                .to_std()
                .is_ok_and(|quiet| quiet > QUIET_AFTER)
        })
}

/// End-of-session error scores of the text model now in training. Only the
/// newest model is drawn: a new model starts from step 0, and its scores
/// don't line up with the old one's.
pub(crate) fn text_scores(sessions: &[Session]) -> (Option<String>, Vec<f64>) {
    let text: Vec<&Session> = sessions
        .iter()
        .filter(|session| session.kind == "text" && session.status == "success")
        .collect();
    let Some(newest) = text.iter().max_by_key(|session| session.finished) else {
        return (None, Vec::new());
    };
    let model = newest.model.clone();
    let scores: Vec<f64> = text
        .iter()
        .filter(|session| session.model == model)
        .filter_map(|session| session.end_loss)
        .collect();
    let skip = scores.len().saturating_sub(CHART_POINTS);
    (model, scores[skip..].to_vec())
}

/// The newest report card for `model`, and the one before it with the same
/// questions (a changed question set isn't compared).
pub(crate) fn card_pair<'a>(
    cards: &'a [Card],
    model: &str,
) -> (Option<&'a Card>, Option<&'a Card>) {
    let mine: Vec<&Card> = cards.iter().filter(|card| card.model == model).collect();
    let Some(last) = mine.last().copied() else {
        return (None, None);
    };
    let before = mine
        .iter()
        .rev()
        .skip(1)
        .find(|card| card.card_sha == last.card_sha)
        .copied();
    (Some(last), before)
}

/// Percent right on each of `model`'s recent report cards that used the same
/// questions as the newest one, oldest first.
pub(crate) fn card_history(cards: &[Card], model: &str) -> Vec<f64> {
    let (Some(last), _) = card_pair(cards, model) else {
        return Vec::new();
    };
    let percents: Vec<f64> = cards
        .iter()
        .filter(|card| card.model == model && card.card_sha == last.card_sha)
        .filter_map(|card| match (card.right, card.total) {
            (Some(right), Some(total)) if total > 0.0 => Some(100.0 * right / total),
            _ => None,
        })
        .collect();
    let skip = percents.len().saturating_sub(CARD_POINTS);
    percents[skip..].to_vec()
}

/// Free space on the drive that holds `path` (or its nearest existing parent).
pub(crate) fn free_space(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|folder| folder.exists())?;
    free_space_at(existing)
}

#[cfg(windows)]
fn free_space_at(folder: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows::{Win32::Storage::FileSystem::GetDiskFreeSpaceExW, core::PCWSTR};
    let wide: Vec<u16> = folder.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut free: u64 = 0;
    unsafe {
        GetDiskFreeSpaceExW(
            PCWSTR(wide.as_ptr()),
            Some(&mut free as *mut u64),
            None,
            None,
        )
    }
    .ok()?;
    Some(free)
}

#[cfg(not(windows))]
fn free_space_at(folder: &Path) -> Option<u64> {
    let output = std::process::Command::new("df")
        .arg("-Pk")
        .arg(folder)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let kb: u64 = text
        .lines()
        .nth(1)?
        .split_whitespace()
        .nth(3)?
        .parse()
        .ok()?;
    Some(kb * 1024)
}

pub(crate) fn gigabytes(bytes: u64) -> String {
    let gb = bytes as f64 / GB as f64;
    if gb < 10.0 {
        format!("{gb:.1} GB")
    } else {
        format!("{gb:.0} GB")
    }
}

/// A warning when the training drive is filling up, and whether it is urgent.
pub(crate) fn disk_warning(free: u64) -> Option<(String, bool)> {
    if free < DISK_URGENT {
        Some((
            format!(
                "Only {} free on the training drive. Training sessions will soon fail. Free up space, \
                 for example by deleting old checkpoint folders you no longer need in StratagemTraining\\checkpoints.",
                gigabytes(free)
            ),
            true,
        ))
    } else if free < DISK_LOW {
        Some((
            format!(
                "{} free on the training drive. Training needs a few GB per session, so free up some space soon.",
                gigabytes(free)
            ),
            false,
        ))
    } else {
        None
    }
}

fn shorten(text: &str, limit: usize) -> String {
    let clean: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= limit {
        return clean;
    }
    format!(
        "{}...",
        clean.chars().take(limit).collect::<String>().trim_end()
    )
}

// ---------------------------------------------------------------- the page

#[derive(Default)]
pub(crate) struct TrainingView {
    logs: Option<TrainingLogs>,
    loaded_at: Option<Instant>,
    free: Option<u64>,
}

impl TrainingView {
    fn refresh_if_due(&mut self, dir: &Path) {
        let due = self.loaded_at.is_none_or(|at| at.elapsed() >= RELOAD_EVERY)
            || self.logs.as_ref().is_none_or(|logs| logs.dir != dir);
        if due {
            self.reload(dir);
        }
    }

    fn reload(&mut self, dir: &Path) {
        self.logs = Some(load(dir));
        // The logs folder sits inside StratagemTraining, on the drive that
        // also holds the checkpoints and word-piece files.
        self.free = free_space(dir);
        self.loaded_at = Some(Instant::now());
    }
}

fn card_frame(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .inner_margin(egui::Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui);
        });
}

/// Draws the page. Returns a folder to open when the button is pressed.
pub(crate) fn show(
    ui: &mut egui::Ui,
    view: &mut TrainingView,
    dir: Option<&Path>,
) -> Option<PathBuf> {
    let Some(dir) = dir else {
        card_frame(ui, |ui| {
            ui.label(
                RichText::new("This PC has no home folder, so the training logs can't be found.")
                    .color(MUTED),
            );
        });
        return None;
    };
    view.refresh_if_due(dir);
    let mut open = None;
    ui.horizontal(|ui| {
        if ui.button("Refresh").clicked() {
            view.reload(dir);
        }
        if ui.button("Open training logs").clicked() {
            open = Some(dir.to_path_buf());
        }
        ui.label(
            RichText::new(dir.display().to_string())
                .monospace()
                .size(11.0)
                .color(MUTED),
        );
    });
    ui.add_space(10.0);
    let Some(logs) = view.logs.as_ref() else {
        return open;
    };
    let now = Utc::now();

    if !logs.found {
        card_frame(ui, |ui| {
            ui.label(
                RichText::new("No training logs on this PC yet")
                    .size(16.0)
                    .strong()
                    .color(TEXT),
            );
            ui.label(
                RichText::new(
                    "Training writes them here after each session. If Stratagem trains on another PC, open this app there to see them, \
                     or look at the Actions tab on GitHub.",
                )
                .color(MUTED)
                .size(12.0),
            );
        });
        return open;
    }

    card_frame(ui, |ui| {
        let failed =
            latest_session(&logs.sessions).is_some_and(|session| session.status == "failed");
        ui.label(
            RichText::new(headline(logs, now))
                .size(15.0)
                .strong()
                .color(if failed { RED } else { TEXT }),
        );
        if looks_stopped(logs, now) {
            ui.add_space(4.0);
            ui.label(
                RichText::new(
                    "No session has finished for over 3 hours. On the training PC, check that the runner window is open \
                     (run ./run.cmd in C:\\actions-runner-stratagem).",
                )
                .size(12.0)
                .color(AMBER),
            );
        }
        if let Some(free) = view.free {
            ui.add_space(4.0);
            match disk_warning(free) {
                Some((warning, urgent)) => {
                    ui.label(RichText::new(warning).size(12.0).color(if urgent {
                        RED
                    } else {
                        AMBER
                    }))
                }
                None => ui.label(
                    RichText::new(format!("{} free on the training drive.", gigabytes(free)))
                        .size(11.0)
                        .color(MUTED),
                ),
            };
        }
    });
    ui.add_space(12.0);

    let (model, scores) = text_scores(&logs.sessions);
    if scores.len() >= 2 {
        card_frame(ui, |ui| {
            let name = model
                .as_deref()
                .map(|model| format!(" ({model})"))
                .unwrap_or_default();
            ui.label(
                RichText::new(format!("Error score of the book-and-code model{name}"))
                    .size(15.0)
                    .strong()
                    .color(TEXT),
            );
            ui.label(
                RichText::new(format!(
                    "Lower is better. The last {} text sessions, oldest on the left.",
                    scores.len()
                ))
                .size(11.0)
                .color(MUTED),
            );
            ui.add_space(6.0);
            chart(ui, &scores, |value| format!("{value:.3}"));
        });
        ui.add_space(12.0);
    }

    for (model, title) in [
        ("chat", "Report card: chat model (the one this app uses)"),
        ("book", "Report card: book-and-code model"),
        ("pictures", "Report card: picture reader (word pieces)"),
        (
            "pictures-letters",
            "Report card: old picture reader (letters)",
        ),
    ] {
        let (last, before) = card_pair(&logs.cards, model);
        let Some(last) = last else { continue };
        let history = card_history(&logs.cards, model);
        card_frame(ui, |ui| {
            report_card(ui, title, last, before);
            if history.len() >= 2 {
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!(
                        "Percent right on the last {} report cards, oldest on the left. Higher is better.",
                        history.len()
                    ))
                    .size(11.0)
                    .color(MUTED),
                );
                ui.add_space(4.0);
                chart(ui, &history, |value| format!("{value:.0}%"));
            }
        });
        ui.add_space(12.0);
    }

    if !logs.sessions.is_empty() {
        card_frame(ui, |ui| {
            let rows = logs.sessions.len().min(TABLE_ROWS);
            ui.label(
                RichText::new(format!("Last {rows} sessions"))
                    .size(15.0)
                    .strong()
                    .color(TEXT),
            );
            ui.add_space(6.0);
            egui::Grid::new("stratagem-training-sessions")
                .striped(true)
                .spacing([18.0, 6.0])
                .show(ui, |ui| {
                    for header in ["Finished", "Kind", "Result", "Steps", "Error score", "Time"] {
                        ui.label(RichText::new(header).size(11.0).strong().color(MUTED));
                    }
                    ui.end_row();
                    for session in logs.sessions.iter().rev().take(TABLE_ROWS) {
                        ui.label(RichText::new(local_time(session.finished)).size(12.0));
                        ui.label(RichText::new(kind_name(&session.kind)).size(12.0));
                        let colour = if session.status == "failed" {
                            RED
                        } else {
                            TEXT
                        };
                        let result = ui.label(
                            RichText::new(status_name(&session.status))
                                .size(12.0)
                                .color(colour),
                        );
                        if let Some(error) = &session.error {
                            result.on_hover_text(shorten(error, 400));
                        } else if let Some(note) = &session.note {
                            result.on_hover_text(shorten(note, 400));
                        }
                        let steps = match session.end_step {
                            Some(end) => {
                                format!("{} to {}", count(session.start_step), count(Some(end)))
                            }
                            None => "-".to_owned(),
                        };
                        ui.label(RichText::new(steps).size(12.0));
                        let loss = match session.end_loss {
                            Some(end) => format!(
                                "{} to {}{}",
                                score(session.start_loss),
                                score(Some(end)),
                                change(session.start_loss, Some(end))
                                    .map(|word| format!(" ({word})"))
                                    .unwrap_or_default()
                            ),
                            None => "-".to_owned(),
                        };
                        ui.label(RichText::new(loss).size(12.0));
                        let minutes = session
                            .minutes
                            .map(|minutes| format!("{minutes:.0} min"))
                            .unwrap_or_else(|| "-".to_owned());
                        ui.label(RichText::new(minutes).size(12.0));
                        ui.end_row();
                    }
                });
        });
    }
    open
}

fn report_card(ui: &mut egui::Ui, title: &str, last: &Card, before: Option<&Card>) {
    ui.label(RichText::new(title).size(15.0).strong().color(TEXT));
    let when = last
        .finished
        .map(|when| ago(when, Utc::now()))
        .unwrap_or_else(|| "-".to_owned());
    let scored_on = if last.model.starts_with("pictures") {
        "the reference captions, per letter"
    } else {
        "the right answers"
    };
    let mut line = format!(
        "{} of {} right ({}). Error score on {scored_on}: {} (lower is better). Taken {when}.",
        count(last.right),
        count(last.total),
        percent(last.right, last.total),
        score(last.loss)
    );
    if let Some(before) = before {
        line.push_str(&format!(
            " Last time: {} of {} right.",
            count(before.right),
            count(before.total)
        ));
    }
    ui.label(RichText::new(line).size(12.0).color(MUTED));
    ui.add_space(6.0);
    egui::Grid::new(("stratagem-report-card", title))
        .striped(true)
        .spacing([18.0, 6.0])
        .show(ui, |ui| {
            for header in ["Subject", "Right", "Last time", "Error score"] {
                ui.label(RichText::new(header).size(11.0).strong().color(MUTED));
            }
            ui.end_row();
            for subject in &last.subjects {
                let earlier =
                    before.and_then(|card| card.subjects.iter().find(|old| old.key == subject.key));
                ui.label(RichText::new(subject_name(&subject.key)).size(12.0));
                ui.label(
                    RichText::new(format!(
                        "{} of {}",
                        count(subject.right),
                        count(subject.total)
                    ))
                    .size(12.0),
                );
                let last_time = earlier
                    .map(|old| format!("{} of {}", count(old.right), count(old.total)))
                    .unwrap_or_else(|| "-".to_owned());
                ui.label(RichText::new(last_time).size(12.0).color(MUTED));
                let word = change(earlier.and_then(|old| old.loss), subject.loss);
                let colour = match word {
                    Some("better") => GREEN,
                    Some("worse") => AMBER,
                    _ => TEXT,
                };
                ui.label(
                    RichText::new(format!(
                        "{}{}",
                        score(subject.loss),
                        word.map(|word| format!(" ({word})")).unwrap_or_default()
                    ))
                    .size(12.0)
                    .color(colour),
                );
                ui.end_row();
            }
        });
}

/// A small line chart, drawn by hand so the app needs no plotting library.
fn chart(ui: &mut egui::Ui, scores: &[f64], label: impl Fn(f64) -> String) {
    let size = Vec2::new(ui.available_width().min(760.0), 150.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgb(8, 12, 18));
    let low = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let high = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (high - low).max(1e-6);
    let inner = rect.shrink2(Vec2::new(52.0, 14.0));
    let inner = egui::Rect::from_min_max(
        egui::pos2(rect.left() + 52.0, inner.top()),
        egui::pos2(rect.right() - 12.0, inner.bottom()),
    );
    let point = |index: usize, value: f64| {
        let x = inner.left() + inner.width() * index as f32 / (scores.len() - 1).max(1) as f32;
        let y = inner.bottom() - inner.height() * ((value - low) / span) as f32;
        egui::pos2(x, y)
    };
    for (value, y) in [(high, inner.top()), (low, inner.bottom())] {
        painter.line_segment(
            [egui::pos2(inner.left(), y), egui::pos2(inner.right(), y)],
            Stroke::new(1.0, BORDER),
        );
        painter.text(
            egui::pos2(rect.left() + 8.0, y),
            egui::Align2::LEFT_CENTER,
            label(value),
            egui::FontId::proportional(11.0),
            MUTED,
        );
    }
    let points: Vec<egui::Pos2> = scores
        .iter()
        .enumerate()
        .map(|(index, value)| point(index, *value))
        .collect();
    painter.add(egui::Shape::line(points.clone(), Stroke::new(2.0, ACCENT)));
    if let Some(last) = points.last() {
        painter.circle_filled(*last, 3.5, ACCENT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(text)
            .unwrap()
            .with_timezone(&Utc)
    }

    const SESSIONS: &str = concat!(
        r#"{"kind": "text", "status": "success", "finished": "2026-12-28T10:00:00.1234567Z", "minutes": 18.2, "start_step": 100, "end_step": 2900, "start_loss": 3.4, "end_loss": 3.1, "model": "stratagem-bpe"}"#,
        "\n",
        "not json at all\n",
        r#"{"kind": "chat", "status": "success", "finished": "2026-12-28T10:30:00+00:00", "start_loss": "1.2", "end_loss": 0.9}"#,
        "\n",
        r#"{"kind": "text", "status": "success", "finished": "2026-12-28T11:00:00Z", "start_loss": 3.1, "end_loss": 2.95, "model": "stratagem-bpe"}"#,
        "\n",
        r#"{"kind": "text", "status": "success", "finished": "2026-12-27T11:00:00Z", "end_loss": 1.0, "model": "stratagem-60m"}"#,
        "\n",
        r#"{"kind": "text", "status": "failed", "finished": "2026-12-28T11:30:00Z", "error": "CUDA out of memory", "model": "stratagem-bpe"}"#,
        "\n",
        r#"{"kind": "text", "status": "su"#,
    );

    #[test]
    fn sessions_are_read_and_broken_lines_skipped() {
        let sessions = parse_sessions(SESSIONS);
        assert_eq!(sessions.len(), 5);
        assert_eq!(
            sessions[0].finished,
            Some(at("2026-12-28T10:00:00.1234567Z"))
        );
        assert_eq!(sessions[0].end_step, Some(2900.0));
        assert_eq!(
            sessions[1].start_loss,
            Some(1.2),
            "numbers written as text are read too"
        );
        assert_eq!(sessions[4].error.as_deref(), Some("CUDA out of memory"));
    }

    #[test]
    fn headline_names_the_newest_session_and_its_result() {
        let mut logs = TrainingLogs {
            sessions: parse_sessions(SESSIONS),
            ..Default::default()
        };
        let now = at("2026-12-28T11:45:00Z");
        assert_eq!(
            headline(&logs, now),
            "The last text session stopped with an error 15 min ago: CUDA out of memory"
        );
        logs.sessions.pop();
        assert_eq!(
            headline(&logs, now),
            "The last text session finished 45 min ago. Its error score went from 3.100 to 2.950 (better)."
        );
        logs.sessions.clear();
        assert_eq!(
            headline(&logs, now),
            "No training sessions have finished on this PC yet."
        );
    }

    #[test]
    fn quiet_runner_is_noticed() {
        let logs = TrainingLogs {
            sessions: parse_sessions(SESSIONS),
            ..Default::default()
        };
        assert!(!looks_stopped(&logs, at("2026-12-28T13:00:00Z")));
        assert!(looks_stopped(&logs, at("2026-12-28T15:00:00Z")));
        assert!(!looks_stopped(
            &TrainingLogs::default(),
            at("2026-12-28T15:00:00Z")
        ));
    }

    #[test]
    fn chart_shows_only_the_model_in_training() {
        let (model, scores) = text_scores(&parse_sessions(SESSIONS));
        assert_eq!(model.as_deref(), Some("stratagem-bpe"));
        assert_eq!(
            scores,
            vec![3.1, 2.95],
            "the old letter model and failed sessions are left out"
        );
    }

    const CARDS: &str = concat!(
        r#"{"finished": "2026-12-28T09:00:00+00:00", "model": "chat", "card_sha256": "a", "right": 3, "total": 40, "loss": 2.1, "subjects": {"maths": {"right": 0, "total": 6, "loss": 2.5}, "facts": {"right": 3, "total": 6, "loss": 1.9}}}"#,
        "\n",
        r#"{"finished": "2026-12-28T09:30:00+00:00", "model": "book", "card_sha256": "a", "right": 1, "total": 40, "loss": 2.4, "subjects": {}}"#,
        "\n",
        r#"{"finished": "2026-12-28T10:00:00+00:00", "model": "chat", "card_sha256": "b", "right": 4, "total": 44, "loss": 2.0, "subjects": {}}"#,
        "\n",
        r#"{"finished": "2026-12-28T11:00:00+00:00", "model": "chat", "card_sha256": "a", "right": 5, "total": 40, "loss": 1.8, "subjects": {"facts": {"right": 4, "total": 6, "loss": 1.7}, "maths": {"right": 1, "total": 6, "loss": 2.6}, "unknown": {"right": 1, "total": 1}}}"#,
        "\n",
    );

    #[test]
    fn report_cards_compare_with_the_same_questions() {
        let cards = parse_cards(CARDS);
        let (last, before) = card_pair(&cards, "chat");
        let (last, before) = (last.unwrap(), before.unwrap());
        assert_eq!(last.right, Some(5.0));
        assert_eq!(
            before.finished,
            Some(at("2026-12-28T09:00:00Z")),
            "the card with other questions is skipped"
        );
        let keys: Vec<&str> = last
            .subjects
            .iter()
            .map(|subject| subject.key.as_str())
            .collect();
        assert_eq!(
            keys,
            vec!["facts", "maths"],
            "subjects keep the report card's order; unknown ones are dropped"
        );
        assert_eq!(card_pair(&cards, "book").1, None);
        assert_eq!(card_pair(&cards, "vision"), (None, None));

        let pictures = parse_cards(
            r#"{"finished": "2026-12-29T09:00:00+00:00", "model": "pictures", "card_sha256": "p", "right": 5, "total": 32, "loss": 1.4, "subjects": {"pictures": {"right": 5, "total": 32, "loss": 1.4}}}"#,
        );
        let (last, _) = card_pair(&pictures, "pictures");
        let last = last.expect("picture card");
        assert_eq!(last.subjects.len(), 1);
        assert_eq!(subject_name(&last.subjects[0].key), "Describing pictures");
    }

    #[test]
    fn words_and_numbers_read_plainly() {
        assert_eq!(count(Some(94072.0)), "94.1 thousand");
        assert_eq!(count(Some(812.0)), "812");
        assert_eq!(count(None), "-");
        assert_eq!(score(Some(0.9)), "0.900");
        assert_eq!(change(Some(1.0), Some(0.8)), Some("better"));
        assert_eq!(change(Some(1.0), Some(1.2)), Some("worse"));
        assert_eq!(change(None, Some(1.2)), None);
        assert_eq!(kind_name("picture-download"), "Picture download");
        assert_eq!(status_name("trained"), "worked");
        let now = at("2026-12-28T12:00:00Z");
        assert_eq!(ago(at("2026-12-28T11:59:40Z"), now), "just now");
        assert_eq!(ago(at("2026-12-28T11:00:00Z"), now), "1 hour ago");
        assert_eq!(ago(at("2026-12-25T12:00:00Z"), now), "3 days ago");
        assert_eq!(shorten("a  b\nc", 10), "a b c");
    }

    #[test]
    fn missing_folder_is_reported_not_an_error() {
        let logs = load(Path::new("/this/folder/does/not/exist"));
        assert!(!logs.found);
        assert!(logs.sessions.is_empty());
    }

    #[test]
    fn real_files_are_read_from_the_logs_folder() {
        let dir =
            std::env::temp_dir().join(format!("stratagem-training-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(SESSIONS_FILE), SESSIONS).unwrap();
        fs::write(dir.join(CARDS_FILE), CARDS).unwrap();
        let logs = load(&dir);
        assert!(logs.found);
        assert_eq!((logs.sessions.len(), logs.cards.len()), (5, 4));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn report_card_history_uses_the_same_questions() {
        let cards = parse_cards(CARDS);
        let history = card_history(&cards, "chat");
        let last = card_pair(&cards, "chat").0.unwrap();
        let same: Vec<&Card> = cards
            .iter()
            .filter(|card| card.model == "chat" && card.card_sha == last.card_sha)
            .collect();
        assert_eq!(history.len(), same.len());
        assert!((history.last().unwrap() - 100.0 * 5.0 / last.total.unwrap()).abs() < 1e-9);
        assert!(card_history(&cards, "vision").is_empty());
    }

    #[test]
    fn low_disk_space_is_warned_about() {
        assert_eq!(disk_warning(100 * GB), None);
        let (low, urgent) = disk_warning(12 * GB).unwrap();
        assert!(!urgent && low.starts_with("12 GB free"), "{low}");
        let (very_low, urgent) = disk_warning(3 * GB + GB / 2).unwrap();
        assert!(
            urgent && very_low.contains("3.5 GB") && very_low.contains("will soon fail"),
            "{very_low}"
        );
        assert!(
            very_low.contains(r"StratagemTraining\checkpoints"),
            "{very_low}"
        );
    }

    #[test]
    fn free_space_reads_the_nearest_existing_folder() {
        let missing = std::env::temp_dir()
            .join("stratagem-no-such-folder")
            .join("logs");
        let free = free_space(&missing).expect("the temp folder's drive has a size");
        assert!(free > 0);
    }
}
