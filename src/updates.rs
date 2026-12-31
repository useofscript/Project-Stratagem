//! Keeping the app itself up to date, from this repo's own GitHub releases.
//!
//! Nothing happens without the user. The app looks for a newer version when
//! it opens (if Settings > Updates allows it) or when "Check for updates" is
//! pressed. It then asks before it downloads, and asks again before it
//! installs.
//!
//! Only releases of `useofscript/Project-Stratagem` count. A download is kept
//! only when its SHA-256 matches the `SHA256SUMS.txt` file published in the
//! same release; anything else is thrown away. Nothing about the user or the
//! PC is sent: one request for GitHub's public list of releases, then the
//! checksum file and the app itself.
//!
//! Chats, settings and models live in the data folder and the training
//! folder, never next to the .exe, so swapping the .exe keeps all of them.

use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::Duration,
};

use sha2::{Digest, Sha256};

/// The only repository the app takes updates from.
pub const OWNER_REPO: &str = "useofscript/Project-Stratagem";
const RELEASES_API: &str =
    "https://api.github.com/repos/useofscript/Project-Stratagem/releases?per_page=30";
/// The release files the updater uses.
pub const EXE_ASSET: &str = "Project-Stratagem.exe";
pub const SUMS_ASSET: &str = "SHA256SUMS.txt";
/// Bigger than any real build; stops a runaway download.
const MAX_DOWNLOAD: u64 = 300 * 1024 * 1024;
const MAX_SUMS: u64 = 64 * 1024;
const MAX_NOTES: usize = 1500;
/// A plain name; GitHub's API needs one. Nothing personal goes in it.
const USER_AGENT: &str = "Project-Stratagem-updater";
/// GitHub sends release downloads on to its file servers. Nowhere else is followed.
const ALLOWED_HOSTS: [&str; 4] = [
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
];

/// A version like 0.5.0 (a leading "v" and a "-beta" style ending are allowed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version(pub u64, pub u64, pub u64);

impl Version {
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim().trim_start_matches(['v', 'V']);
        let core = text.split(['-', '+']).next()?;
        let mut parts = core.split('.');
        let major = parts.next()?.parse().ok()?;
        let minor = parts.next().unwrap_or("0").parse().ok()?;
        let patch = parts.next().unwrap_or("0").parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self(major, minor, patch))
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.0, self.1, self.2)
    }
}

/// The version of this copy of the app.
pub fn current_version() -> Version {
    Version::parse(env!("CARGO_PKG_VERSION")).unwrap_or(Version(0, 0, 0))
}

/// A newer release the app found.
#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub tag: String,
    pub version: Version,
    /// The release's page on GitHub, built here from the tag.
    pub page: String,
    /// What the release says is new (shortened).
    pub notes: String,
    pub exe_url: Option<String>,
    pub exe_size: u64,
    pub sums_url: Option<String>,
}

impl Release {
    /// Can the app install this one by itself? It needs the app and the checksum file.
    pub fn installable(&self) -> bool {
        self.exe_url.is_some() && self.sums_url.is_some()
    }
}

/// Tags are used in addresses and file names, so only plain ones count.
fn plain_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 40
        && !tag.contains("..")
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

/// Is this a download address for a file of this repo's release `tag`?
pub fn asset_url_ok(url: &str, tag: &str) -> bool {
    let want =
        format!("https://github.com/{OWNER_REPO}/releases/download/{tag}/").to_ascii_lowercase();
    let url_lower = url.to_ascii_lowercase();
    url_lower.starts_with(&want)
        && !url[want.len()..].is_empty()
        && !url[want.len()..].contains(['/', '\\', '?', '#'])
        && !url.contains("..")
}

/// The newest release in GitHub's list that is newer than `current`, if any.
/// Drafts and oddly named tags are skipped. Pre-releases count, because every
/// Stratagem release so far is one.
pub fn newest(releases_json: &str, current: Version) -> Result<Option<Release>, String> {
    let list: serde_json::Value = serde_json::from_str(releases_json)
        .map_err(|_| "GitHub's answer wasn't readable.".to_owned())?;
    let Some(items) = list.as_array() else {
        return Err("GitHub's answer wasn't a list of releases.".to_owned());
    };
    let mut best: Option<Release> = None;
    for item in items {
        if item["draft"].as_bool().unwrap_or(false) {
            continue;
        }
        let Some(tag) = item["tag_name"].as_str().filter(|tag| plain_tag(tag)) else {
            continue;
        };
        let Some(version) = Version::parse(tag) else {
            continue;
        };
        if version <= current || best.as_ref().is_some_and(|found| found.version >= version) {
            continue;
        }
        let mut release = Release {
            tag: tag.to_owned(),
            version,
            page: format!("https://github.com/{OWNER_REPO}/releases/tag/{tag}"),
            notes: shorten(item["body"].as_str().unwrap_or("").trim(), MAX_NOTES),
            exe_url: None,
            exe_size: 0,
            sums_url: None,
        };
        for asset in item["assets"].as_array().into_iter().flatten() {
            let name = asset["name"].as_str().unwrap_or("");
            let Some(url) = asset["browser_download_url"]
                .as_str()
                .filter(|url| asset_url_ok(url, tag))
            else {
                continue;
            };
            if name.eq_ignore_ascii_case(EXE_ASSET) {
                release.exe_url = Some(url.to_owned());
                release.exe_size = asset["size"].as_u64().unwrap_or(0);
            } else if name.eq_ignore_ascii_case(SUMS_ASSET) {
                release.sums_url = Some(url.to_owned());
            }
        }
        best = Some(release);
    }
    Ok(best)
}

fn shorten(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_owned();
    }
    let cut: String = text.chars().take(limit).collect();
    format!("{}…", cut.trim_end())
}

/// The SHA-256 that a `sha256sum`-style file lists for `file`, in lower case.
pub fn parse_sums(text: &str, file: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next()?.trim_start_matches('*');
        (hash.len() == 64
            && hash.chars().all(|c| c.is_ascii_hexdigit())
            && name.eq_ignore_ascii_case(file))
        .then(|| hash.to_ascii_lowercase())
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Copies `reader` into `part`, counting into `progress`. Keeps it as `done`
/// only if its SHA-256 is `expected`; otherwise the file is deleted.
pub fn save_checked(
    reader: &mut impl Read,
    part: &Path,
    done: &Path,
    expected: &str,
    max: u64,
    progress: &AtomicU64,
) -> Result<(), String> {
    let result = (|| {
        let mut file = fs::File::create(part)
            .map_err(|error| format!("Couldn't save the download: {error}"))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 64 * 1024];
        let mut total = 0u64;
        loop {
            let read = reader
                .read(&mut buffer)
                .map_err(|error| format!("The download stopped: {error}"))?;
            if read == 0 {
                break;
            }
            total += read as u64;
            if total > max {
                return Err(
                    "The download was far bigger than any Stratagem build, so it was stopped."
                        .to_owned(),
                );
            }
            hasher.update(&buffer[..read]);
            file.write_all(&buffer[..read])
                .map_err(|error| format!("Couldn't save the download: {error}"))?;
            progress.store(total, Ordering::Relaxed);
        }
        file.sync_all()
            .map_err(|error| format!("Couldn't save the download: {error}"))?;
        if hex(&hasher.finalize()) != expected.to_ascii_lowercase() {
            return Err("The download didn't match the release's checksum, so it was thrown away. Try again later.".to_owned());
        }
        Ok(())
    })();
    match result {
        Ok(()) => {
            let _ = fs::remove_file(done);
            fs::rename(part, done).map_err(|error| format!("Couldn't save the download: {error}"))
        }
        Err(error) => {
            let _ = fs::remove_file(part);
            Err(error)
        }
    }
}

fn client(timeout: Duration) -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(15))
        .timeout(timeout)
        .https_only(true)
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            let allowed = attempt.url().scheme() == "https"
                && attempt
                    .url()
                    .host_str()
                    .is_some_and(|host| ALLOWED_HOSTS.contains(&host));
            if attempt.previous().len() > 5 {
                attempt.error("too many redirects")
            } else if allowed {
                attempt.follow()
            } else {
                attempt.stop()
            }
        }))
        .build()
        .map_err(|error| format!("Couldn't start the update check: {error}"))
}

fn friendly(error: reqwest::Error) -> String {
    if error.is_timeout() || error.is_connect() {
        "Couldn't reach GitHub. Check the internet connection and try again.".to_owned()
    } else {
        format!("Couldn't reach GitHub: {error}")
    }
}

/// Asks GitHub for this repo's releases. `Ok(None)` means this copy is the newest.
pub fn check() -> Result<Option<Release>, String> {
    let response = client(Duration::from_secs(30))?
        .get(RELEASES_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .map_err(friendly)?;
    match response.status().as_u16() {
        200 => {}
        403 | 429 => {
            return Err(
                "GitHub says this network has checked too often. Try again in an hour.".to_owned(),
            );
        }
        code => {
            return Err(format!(
                "GitHub answered with code {code}. Try again later."
            ));
        }
    }
    let text = response.text().map_err(friendly)?;
    newest(&text, current_version())
}

/// Downloads the release's app into `folder` and checks it. Returns the checked file.
pub fn download(release: &Release, folder: &Path, progress: &AtomicU64) -> Result<PathBuf, String> {
    let (Some(exe_url), Some(sums_url)) = (&release.exe_url, &release.sums_url) else {
        return Err(
            "This release has no checksum file, so the app won't install it by itself.".to_owned(),
        );
    };
    let client = client(Duration::from_secs(20 * 60))?;
    let sums = client.get(sums_url).send().map_err(friendly)?;
    if !sums.status().is_success() {
        return Err(format!(
            "Couldn't get the checksum file (code {}).",
            sums.status().as_u16()
        ));
    }
    let mut sums_text = String::new();
    sums.take(MAX_SUMS)
        .read_to_string(&mut sums_text)
        .map_err(|error| format!("Couldn't read the checksum file: {error}"))?;
    let Some(expected) = parse_sums(&sums_text, EXE_ASSET) else {
        return Err(
            "The release's checksum file doesn't list the app, so it won't be installed."
                .to_owned(),
        );
    };
    fs::create_dir_all(folder)
        .map_err(|error| format!("Couldn't make the downloads folder: {error}"))?;
    let part = folder.join(format!("Project-Stratagem-{}.exe.part", release.version));
    let done = folder.join(format!("Project-Stratagem-{}.exe", release.version));
    let mut response = client.get(exe_url).send().map_err(friendly)?;
    if !response.status().is_success() {
        return Err(format!(
            "Couldn't download the app (code {}).",
            response.status().as_u16()
        ));
    }
    save_checked(
        &mut response,
        &part,
        &done,
        &expected,
        MAX_DOWNLOAD,
        progress,
    )?;
    Ok(done)
}

/// Where the running copy is kept for a moment while the new one moves in.
fn old_copy(exe: &Path) -> PathBuf {
    let name = exe
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    exe.with_file_name(format!("{name}.old"))
}

/// Puts `new_exe` where `current_exe` is. Windows won't let a running .exe be
/// overwritten but does let it be renamed, so the running one steps aside
/// first and is deleted the next time the app opens. If anything fails, the
/// running copy goes back where it was.
pub fn swap_in(current_exe: &Path, new_exe: &Path) -> Result<(), String> {
    let mut aside = old_copy(current_exe);
    if aside.exists() && fs::remove_file(&aside).is_err() {
        // An earlier copy is still closing; use another name.
        aside = aside.with_extension(format!("old-{}", uuid::Uuid::new_v4().simple()));
    }
    fs::rename(current_exe, &aside).map_err(|error| {
        format!(
            "Windows didn't let the app replace itself in {} ({error}). Move Project-Stratagem.exe to a folder you own, such as Documents, or copy the new one in by hand.",
            current_exe.parent().map(|folder| folder.display().to_string()).unwrap_or_default()
        )
    })?;
    if let Err(error) = fs::copy(new_exe, current_exe) {
        let _ = fs::remove_file(current_exe);
        let _ = fs::rename(&aside, current_exe);
        return Err(format!(
            "Couldn't put the new version in place ({error}). Nothing was changed."
        ));
    }
    Ok(())
}

/// Deletes the copies an earlier update set aside, and leftover downloads.
pub fn clean_up(current_exe: &Path, downloads: &Path) {
    if let (Some(folder), Some(name)) = (current_exe.parent(), current_exe.file_name()) {
        let prefix = format!("{}.old", name.to_string_lossy());
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    let _ = fs::remove_dir_all(downloads);
}

/// Where the updater is, for the screen.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Status {
    #[default]
    Idle,
    Checking,
    UpToDate,
    Available(Release),
    Downloading(Release),
    Ready(Release, PathBuf),
    Failed(String),
}

/// The app's updater. Checks and downloads run on their own threads.
#[derive(Default)]
pub struct Updater {
    status: Arc<Mutex<Status>>,
    pub progress: Arc<AtomicU64>,
    /// "Not now" was pressed for this version, so the chat banner stays hidden.
    pub dismissed: Option<Version>,
    pub last_checked: Arc<Mutex<Option<String>>>,
}

impl Updater {
    pub fn status(&self) -> Status {
        self.status
            .lock()
            .map(|status| status.clone())
            .unwrap_or_default()
    }

    pub fn set(&self, status: Status) {
        if let Ok(mut current) = self.status.lock() {
            *current = status;
        }
    }

    pub fn busy(&self) -> bool {
        matches!(self.status(), Status::Checking | Status::Downloading(_))
    }

    /// Looks for a newer release (nothing is downloaded).
    pub fn start_check(&self) {
        if self.busy() {
            return;
        }
        self.set(Status::Checking);
        let status = Arc::clone(&self.status);
        let last_checked = Arc::clone(&self.last_checked);
        thread::spawn(move || {
            let next = match check() {
                Ok(Some(release)) => Status::Available(release),
                Ok(None) => Status::UpToDate,
                Err(error) => Status::Failed(error),
            };
            if let Ok(mut when) = last_checked.lock() {
                *when = Some(chrono::Local::now().format("%b %-d, %H:%M").to_string());
            }
            if let Ok(mut current) = status.lock() {
                *current = next;
            }
        });
    }

    /// Downloads and checks `release` (it isn't installed yet).
    pub fn start_download(&self, release: Release, folder: PathBuf) {
        if self.busy() {
            return;
        }
        self.progress.store(0, Ordering::Relaxed);
        self.set(Status::Downloading(release.clone()));
        let status = Arc::clone(&self.status);
        let progress = Arc::clone(&self.progress);
        thread::spawn(move || {
            let next = match download(&release, &folder, &progress) {
                Ok(path) => Status::Ready(release, path),
                Err(error) => Status::Failed(error),
            };
            if let Ok(mut current) = status.lock() {
                *current = next;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!(
            "stratagem-update-{name}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&folder).unwrap();
        folder
    }

    fn asset(tag: &str, name: &str) -> serde_json::Value {
        serde_json::json!({
            "name": name,
            "size": 1234,
            "browser_download_url": format!("https://github.com/useofscript/Project-Stratagem/releases/download/{tag}/{name}"),
        })
    }

    #[test]
    fn versions_compare_by_number() {
        assert_eq!(Version::parse("0.5.0"), Some(Version(0, 5, 0)));
        assert_eq!(Version::parse("v0.10.2"), Some(Version(0, 10, 2)));
        assert_eq!(Version::parse("1.2"), Some(Version(1, 2, 0)));
        assert_eq!(Version::parse("0.6.0-beta"), Some(Version(0, 6, 0)));
        assert_eq!(Version::parse("nightly"), None);
        assert_eq!(Version::parse("1.2.3.4"), None);
        assert!(Version(0, 10, 0) > Version(0, 9, 9));
        assert_eq!(Version(0, 5, 1).to_string(), "0.5.1");
        assert!(
            current_version() > Version(0, 0, 0),
            "Cargo.toml's version must read as a version"
        );
    }

    #[test]
    fn newest_picks_the_highest_newer_release() {
        let json = serde_json::json!([
            { "tag_name": "0.4.0", "draft": false, "body": "old", "assets": [asset("0.4.0", EXE_ASSET)] },
            { "tag_name": "0.6.0", "draft": true, "body": "draft", "assets": [] },
            { "tag_name": "0.5.2", "draft": false, "prerelease": true, "body": "New: updates", "assets": [asset("0.5.2", EXE_ASSET), asset("0.5.2", SUMS_ASSET)] },
            { "tag_name": "0.5.1", "draft": false, "body": "", "assets": [] },
            { "tag_name": "../evil", "draft": false, "assets": [] },
        ])
        .to_string();
        let found = newest(&json, Version(0, 5, 0)).unwrap().unwrap();
        assert_eq!(found.version, Version(0, 5, 2));
        assert_eq!(found.notes, "New: updates");
        assert_eq!(
            found.page,
            "https://github.com/useofscript/Project-Stratagem/releases/tag/0.5.2"
        );
        assert!(found.installable());
        assert_eq!(found.exe_size, 1234);
        assert_eq!(
            newest(&json, Version(0, 5, 2)).unwrap(),
            None,
            "the same version is up to date"
        );
        assert_eq!(newest(&json, Version(0, 7, 0)).unwrap(), None);
        assert!(newest("not json", Version(0, 1, 0)).is_err());
        assert!(newest("{}", Version(0, 1, 0)).is_err());
    }

    #[test]
    fn files_from_anywhere_else_are_ignored() {
        let json = serde_json::json!([{
            "tag_name": "0.9.0",
            "draft": false,
            "assets": [
                { "name": EXE_ASSET, "browser_download_url": "https://evil.example/Project-Stratagem.exe" },
                { "name": SUMS_ASSET, "browser_download_url": "https://github.com/someone-else/Project-Stratagem/releases/download/0.9.0/SHA256SUMS.txt" },
            ],
        }])
        .to_string();
        let found = newest(&json, Version(0, 5, 0)).unwrap().unwrap();
        assert_eq!(found.exe_url, None);
        assert_eq!(found.sums_url, None);
        assert!(
            !found.installable(),
            "a release without its own checksum file isn't installed by the app"
        );

        assert!(asset_url_ok(
            "https://github.com/useofscript/project-stratagem/releases/download/0.9.0/Project-Stratagem.exe",
            "0.9.0"
        ));
        assert!(!asset_url_ok(
            "https://github.com/useofscript/Project-Stratagem/releases/download/0.8.0/Project-Stratagem.exe",
            "0.9.0"
        ));
        assert!(!asset_url_ok(
            "http://github.com/useofscript/Project-Stratagem/releases/download/0.9.0/x.exe",
            "0.9.0"
        ));
        assert!(!asset_url_ok(
            "https://github.com/useofscript/Project-Stratagem/releases/download/0.9.0/",
            "0.9.0"
        ));
        assert!(!asset_url_ok(
            "https://github.com/useofscript/Project-Stratagem/releases/download/0.9.0/a/../b.exe",
            "0.9.0"
        ));
        assert!(!asset_url_ok(
            "https://github.com/useofscript/Project-Stratagem/releases/download/0.9.0/x.exe?y=1",
            "0.9.0"
        ));
    }

    #[test]
    fn long_notes_are_shortened() {
        let long = "a".repeat(MAX_NOTES + 50);
        let short = shorten(&long, MAX_NOTES);
        assert_eq!(short.chars().count(), MAX_NOTES + 1);
        assert!(short.ends_with('…'));
        assert_eq!(shorten("short", MAX_NOTES), "short");
    }

    #[test]
    fn checksum_file_is_read_like_sha256sum() {
        let hash = "AB".repeat(32);
        let text = format!(
            "{}  README.txt\n{hash} *Project-Stratagem.exe\n",
            "cd".repeat(32)
        );
        assert_eq!(
            parse_sums(&text, EXE_ASSET),
            Some(hash.to_ascii_lowercase())
        );
        assert_eq!(parse_sums(&text, "README.txt"), Some("cd".repeat(32)));
        assert_eq!(parse_sums(&text, "other.zip"), None);
        assert_eq!(
            parse_sums("abc Project-Stratagem.exe", EXE_ASSET),
            None,
            "too short to be a SHA-256"
        );
        // PowerShell's Get-FileHash gives upper case; the workflow writes it that way.
        let ps = format!("{}  Project-Stratagem.exe\r\n", "EF".repeat(32));
        assert_eq!(parse_sums(&ps, EXE_ASSET), Some("ef".repeat(32)));
    }

    #[test]
    fn a_download_is_kept_only_when_its_checksum_matches() {
        let folder = temp("download");
        let body = b"pretend this is Project-Stratagem.exe".to_vec();
        let good = hex(&Sha256::digest(&body));
        let (part, done) = (folder.join("app.exe.part"), folder.join("app.exe"));
        let progress = AtomicU64::new(0);

        save_checked(
            &mut body.as_slice(),
            &part,
            &done,
            &good.to_ascii_uppercase(),
            1024,
            &progress,
        )
        .unwrap();
        assert_eq!(fs::read(&done).unwrap(), body);
        assert!(!part.exists());
        assert_eq!(progress.load(Ordering::Relaxed), body.len() as u64);

        fs::remove_file(&done).unwrap();
        let error = save_checked(
            &mut body.as_slice(),
            &part,
            &done,
            &"0".repeat(64),
            1024,
            &progress,
        )
        .unwrap_err();
        assert!(error.contains("didn't match"), "{error}");
        assert!(
            !part.exists() && !done.exists(),
            "a bad download is thrown away"
        );

        let error =
            save_checked(&mut body.as_slice(), &part, &done, &good, 10, &progress).unwrap_err();
        assert!(error.contains("bigger"), "{error}");
        assert!(!part.exists() && !done.exists());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn swap_puts_the_new_app_in_place_and_keeps_data() {
        let folder = temp("swap");
        let exe = folder.join("Project-Stratagem.exe");
        let data = folder.join("chats");
        fs::create_dir_all(&data).unwrap();
        fs::write(data.join("chat.json"), "keep me").unwrap();
        fs::write(&exe, "old app").unwrap();
        let new = folder.join("downloaded.exe");
        fs::write(&new, "new app").unwrap();

        swap_in(&exe, &new).unwrap();
        assert_eq!(fs::read_to_string(&exe).unwrap(), "new app");
        assert_eq!(fs::read_to_string(old_copy(&exe)).unwrap(), "old app");
        assert_eq!(
            fs::read_to_string(data.join("chat.json")).unwrap(),
            "keep me"
        );

        // A second update while the first old copy is still there.
        fs::write(&new, "newer app").unwrap();
        swap_in(&exe, &new).unwrap();
        assert_eq!(fs::read_to_string(&exe).unwrap(), "newer app");

        let downloads = folder.join("updates");
        fs::create_dir_all(&downloads).unwrap();
        fs::write(downloads.join("Project-Stratagem-0.5.1.exe"), "x").unwrap();
        clean_up(&exe, &downloads);
        assert!(!old_copy(&exe).exists() && !downloads.exists());
        assert!(exe.exists() && data.join("chat.json").exists() && new.exists());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_failed_swap_leaves_the_running_app_in_place() {
        let folder = temp("swap-fail");
        let exe = folder.join("Project-Stratagem.exe");
        fs::write(&exe, "old app").unwrap();
        let error = swap_in(&exe, &folder.join("missing.exe")).unwrap_err();
        assert!(error.contains("Nothing was changed"), "{error}");
        assert_eq!(fs::read_to_string(&exe).unwrap(), "old app");
        fs::remove_dir_all(folder).unwrap();
    }

    /// Needs the internet, so it only runs when asked:
    /// `cargo test -- --ignored live_check_reads_the_real_release_list`.
    #[test]
    #[ignore]
    fn live_check_reads_the_real_release_list() {
        let body = client(Duration::from_secs(30))
            .unwrap()
            .get(RELEASES_API)
            .header("Accept", "application/vnd.github+json")
            .send()
            .unwrap()
            .text()
            .unwrap();
        let oldest = newest(&body, Version(0, 0, 0))
            .unwrap()
            .expect("the repo has releases");
        assert!(oldest.exe_url.is_some(), "every release has the app");
        println!(
            "newest release: {} installable={}",
            oldest.version,
            oldest.installable()
        );
        println!(
            "check() from {}: {:?}",
            current_version(),
            check().map(|found| found.map(|release| release.version))
        );
    }

    /// Helper for the next test: runs as a second process and waits.
    #[test]
    #[ignore]
    fn helper_stays_running_for_the_swap_test() {
        if std::env::var_os("STRATAGEM_SWAP_HELPER").is_some() {
            thread::sleep(Duration::from_secs(60));
        }
    }

    /// The real Windows case: the .exe being replaced is running right now.
    #[test]
    fn swap_works_while_the_old_app_is_running() {
        let folder = temp("swap-running");
        let exe = folder.join(if cfg!(windows) {
            "Project-Stratagem.exe"
        } else {
            "Project-Stratagem"
        });
        fs::copy(std::env::current_exe().unwrap(), &exe).unwrap();
        let mut running = std::process::Command::new(&exe)
            .args([
                "--ignored",
                "--exact",
                "updates::tests::helper_stays_running_for_the_swap_test",
            ])
            .env("STRATAGEM_SWAP_HELPER", "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        thread::sleep(Duration::from_millis(500));
        assert!(
            running.try_wait().unwrap().is_none(),
            "the old copy should still be running"
        );

        let new = folder.join("downloaded.exe");
        fs::write(&new, "new app").unwrap();
        let result = swap_in(&exe, &new);
        let _ = running.kill();
        let _ = running.wait();
        result.unwrap();
        assert_eq!(fs::read_to_string(&exe).unwrap(), "new app");

        clean_up(&exe, &folder.join("updates"));
        assert!(
            !old_copy(&exe).exists(),
            "the old copy is deleted once it has closed"
        );
        fs::remove_dir_all(folder).unwrap();
    }
}
