//! iDRAC: the Dell PowerEdge's own management chip. Its Redfish API (HTTPS
//! on the network) reports what the operating system can't see well:
//! temperatures, fans, power draw, power supplies, the PERC RAID controller
//! and the server's overall health. It works from any computer on the same
//! network, even when the server is switched off.
//!
//! Safety:
//!
//! - iDRAC ships with its own (self-signed) certificate, so normal HTTPS
//!   checks would fail. Instead of turning checks off, the app pins the
//!   certificate: the user checks its fingerprint once ("Trust this
//!   certificate") and from then on any other certificate is refused before
//!   the user name and password are sent.
//! - The password is kept outside settings.json: encrypted for this Windows
//!   user with DPAPI, or in a file only this user can read on Linux. It is
//!   never written to the log, the chat or the repository.
//! - Reading is all the stats do. The one write, `Reader::post`, is used
//!   only by server jobs, which always ask on the chat's card first.

use crate::server::{Raid, Sensor, Stats};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use serde_json::Value;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SYSTEM: &str = "/redfish/v1/Systems/System.Embedded.1";
const CHASSIS: &str = "/redfish/v1/Chassis/System.Embedded.1";
const TIMEOUT: Duration = Duration::from_secs(10);
const MAX_CONTROLLERS: usize = 4;

/// Where iDRAC is and who to sign in as. `fingerprint` is the SHA-256 of
/// the certificate the user trusted ("" until they do).
#[derive(Clone, Default, PartialEq)]
pub struct IdracConfig {
    pub address: String,
    pub user: String,
    pub password: String,
    pub fingerprint: String,
}

impl std::fmt::Debug for IdracConfig {
    // Never print the password, even in a debug log.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IdracConfig")
            .field("address", &self.address)
            .field("user", &self.user)
            .finish_non_exhaustive()
    }
}

impl IdracConfig {
    pub fn is_set_up(&self) -> bool {
        !self.address.trim().is_empty()
            && !self.user.trim().is_empty()
            && !self.password.is_empty()
            && !self.fingerprint.is_empty()
    }

    /// `https://<address>` with no path, whatever the user typed.
    pub fn base_url(&self) -> Result<String, String> {
        let raw = self.address.trim().trim_end_matches('/');
        if raw.is_empty() {
            return Err("type iDRAC's address first".to_owned());
        }
        if raw.starts_with("http://") {
            return Err("iDRAC needs https, not http".to_owned());
        }
        let with_scheme = if raw.starts_with("https://") {
            raw.to_owned()
        } else {
            format!("https://{raw}")
        };
        let url =
            reqwest::Url::parse(&with_scheme).map_err(|_| format!("{raw} isn't an address"))?;
        if !url.username().is_empty() || url.password().is_some() || url.host_str().is_none() {
            return Err("type only iDRAC's address, without a user name".to_owned());
        }
        Ok(format!(
            "https://{}{}",
            url.host_str().unwrap_or_default(),
            url.port()
                .map(|port| format!(":{port}"))
                .unwrap_or_default()
        ))
    }
}

/// SHA-256 of some bytes, as "AB:CD:...", the way iDRAC's web page shows it.
pub fn sha256_hex(data: &[u8]) -> String {
    let suite = rustls::crypto::aws_lc_rs::cipher_suite::TLS13_AES_128_GCM_SHA256;
    let hash = suite
        .tls13()
        .expect("a TLS 1.3 suite")
        .common
        .hash_provider
        .hash(data);
    hash.as_ref()
        .iter()
        .map(|byte| format!("{byte:02X}"))
        .collect::<Vec<_>>()
        .join(":")
}

fn same_fingerprint(a: &str, b: &str) -> bool {
    let clean = |text: &str| {
        text.chars()
            .filter(char::is_ascii_hexdigit)
            .collect::<String>()
            .to_uppercase()
    };
    let (a, b) = (clean(a), clean(b));
    a.len() == 64 && a == b
}

/// Accepts exactly one certificate: the one the user trusted. Every other
/// certificate is refused during the handshake, before anything is sent.
#[derive(Debug)]
struct PinnedCertificate {
    fingerprint: String,
    seen: Arc<Mutex<Option<String>>>,
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl ServerCertVerifier for PinnedCertificate {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let fingerprint = sha256_hex(end_entity.as_ref());
        if let Ok(mut seen) = self.seen.lock() {
            *seen = Some(fingerprint.clone());
        }
        if same_fingerprint(&fingerprint, &self.fingerprint) {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::General(
                "iDRAC's certificate isn't the one you trusted".to_owned(),
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

fn client(
    fingerprint: &str,
    seen: Arc<Mutex<Option<String>>>,
) -> Result<reqwest::blocking::Client, String> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let verifier = Arc::new(PinnedCertificate {
        fingerprint: fingerprint.to_owned(),
        seen,
        provider: Arc::clone(&provider),
    });
    let tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|error| error.to_string())?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    reqwest::blocking::Client::builder()
        .tls_backend_preconfigured(tls)
        .timeout(TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
        .map_err(|error| error.to_string())
}

/// The fingerprint of the certificate iDRAC shows, for the user to check
/// and trust. Nothing but the handshake is sent: no user name or password.
pub fn fetch_fingerprint(config: &IdracConfig) -> Result<String, String> {
    let base = config.base_url()?;
    let seen = Arc::new(Mutex::new(None));
    // An impossible fingerprint: the handshake always stops after the certificate.
    let client = client("-", Arc::clone(&seen))?;
    let _ = client.get(format!("{base}/redfish/v1")).send();
    let found = seen.lock().ok().and_then(|slot| slot.clone());
    found.ok_or_else(|| format!("couldn't reach iDRAC at {base}. Check the address and that this computer is on the same network."))
}

/// A signed-in Redfish reader for one look.
pub struct Reader {
    base: String,
    user: String,
    password: String,
    client: reqwest::blocking::Client,
}

impl Reader {
    pub fn new(config: &IdracConfig) -> Result<Self, String> {
        if config.fingerprint.is_empty() {
            return Err("trust iDRAC's certificate in Settings > Server first".to_owned());
        }
        Ok(Self {
            base: config.base_url()?,
            user: config.user.trim().to_owned(),
            password: config.password.clone(),
            client: client(&config.fingerprint, Arc::new(Mutex::new(None)))?,
        })
    }

    /// GET one Redfish path (always on iDRAC itself, never a link to elsewhere).
    pub fn get(&self, path: &str) -> Result<Value, String> {
        if !path.starts_with("/redfish/") || path.contains("..") {
            return Err(format!("not a Redfish path: {path}"));
        }
        let response = self
            .client
            .get(format!("{}{path}", self.base))
            .basic_auth(&self.user, Some(&self.password))
            .header("Accept", "application/json")
            .send()
            .map_err(|error| describe_error(&error))?;
        match response.status().as_u16() {
            200 => response
                .json::<Value>()
                .map_err(|_| "iDRAC sent something that isn't JSON".to_owned()),
            401 => Err("iDRAC didn't accept the user name or password".to_owned()),
            403 => Err("that iDRAC user isn't allowed to do this".to_owned()),
            404 => Err(format!("iDRAC has no {path}")),
            code => Err(format!("iDRAC answered {code}")),
        }
    }
}

impl Reader {
    /// POST a Redfish action. Used only by server jobs the user allowed on
    /// the chat's card (see server_jobs.rs).
    pub fn post(&self, path: &str, body: &Value) -> Result<(), String> {
        if !path.starts_with("/redfish/") || path.contains("..") {
            return Err(format!("not a Redfish path: {path}"));
        }
        let response = self
            .client
            .post(format!("{}{path}", self.base))
            .basic_auth(&self.user, Some(&self.password))
            .json(body)
            .send()
            .map_err(|error| describe_error(&error))?;
        match response.status().as_u16() {
            200..=204 => Ok(()),
            401 => Err("iDRAC didn't accept the user name or password".to_owned()),
            403 => Err("that iDRAC user isn't allowed to do this (it needs the Operator or Administrator role)".to_owned()),
            409 => Err("iDRAC says the server is already in that state".to_owned()),
            code => Err(format!("iDRAC answered {code}")),
        }
    }
}

fn describe_error(error: &reqwest::Error) -> String {
    let text = format!("{error:?}");
    if text.contains("isn't the one you trusted") {
        "iDRAC's certificate has changed since you trusted it. Check it again in Settings > Server."
            .to_owned()
    } else if error.is_timeout() {
        "iDRAC didn't answer in time".to_owned()
    } else if error.is_connect() {
        "couldn't reach iDRAC. Check the address and that this computer is on the same network."
            .to_owned()
    } else {
        "couldn't talk to iDRAC".to_owned()
    }
}

// --------------------------------------------------------------------------
// Turning Redfish answers into stats (tested with sample answers)
// --------------------------------------------------------------------------

fn health(item: &Value) -> String {
    item.pointer("/Status/Health")
        .or_else(|| item.pointer("/Status/HealthRollup"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

fn present(item: &Value) -> bool {
    !matches!(
        item.pointer("/Status/State").and_then(Value::as_str),
        Some("Absent") | Some("Disabled") | Some("UnavailableOffline")
    )
}

/// "System Board Inlet Temp" -> "Inlet", "System Board Fan1A" -> "Fan1A".
pub fn short_name(name: &str) -> String {
    let name = name
        .trim()
        .trim_start_matches("System Board ")
        .trim_end_matches(" Temp")
        .trim_end_matches(" Status");
    name.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Temperatures and fans from `Chassis/.../Thermal`.
pub fn parse_thermal(thermal: &Value) -> (Vec<Sensor>, Vec<Sensor>) {
    let list = |key: &str| {
        thermal
            .get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let temps = list("Temperatures")
        .iter()
        .filter(|item| present(item))
        .filter_map(|item| {
            Some(Sensor {
                name: short_name(item.get("Name")?.as_str()?),
                value: item.get("ReadingCelsius")?.as_f64()?,
                health: health(item),
            })
        })
        .collect();
    let fans = list("Fans")
        .iter()
        .filter(|item| present(item))
        .filter_map(|item| {
            let name = item.get("Name").or_else(|| item.get("FanName"))?.as_str()?;
            Some(Sensor {
                name: short_name(name),
                value: item.get("Reading")?.as_f64()?,
                health: health(item),
            })
        })
        .collect();
    (temps, fans)
}

/// Watts in use and the power supplies from `Chassis/.../Power`.
pub fn parse_power(power: &Value) -> (Option<f64>, Vec<Sensor>) {
    let watts = power
        .pointer("/PowerControl/0/PowerConsumedWatts")
        .and_then(Value::as_f64);
    let psus = power
        .get("PowerSupplies")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| present(item))
                .enumerate()
                .map(|(index, item)| {
                    let name = item
                        .get("Name")
                        .and_then(Value::as_str)
                        .map(short_name)
                        .unwrap_or_else(|| format!("PSU{}", index + 1));
                    Sensor {
                        name: name.replace("PS", "PSU").replace("PSUU", "PSU"),
                        value: 0.0,
                        health: health(item),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    (watts, psus)
}

/// One storage controller (PERC) and its drives, from `Systems/.../Storage/<id>`.
pub fn parse_controller(controller: &Value) -> Option<Raid> {
    let name = controller
        .pointer("/StorageControllers/0/Name")
        .or_else(|| controller.get("Name"))
        .and_then(Value::as_str)?
        .to_owned();
    let drives = controller
        .get("Drives")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if drives == 0 && !name.contains("PERC") {
        return None; // empty helper controllers (like the BOSS slot with nothing in it)
    }
    let detail = match drives {
        0 => String::new(),
        1 => "1 drive".to_owned(),
        count => format!("{count} drives"),
    };
    Some(Raid {
        name: name
            .trim_end_matches(" Integrated RAID Controller 1")
            .to_owned(),
        health: health(controller),
        detail,
    })
}

/// Model, power state and overall health from `Systems/System.Embedded.1`.
pub fn parse_system(system: &Value) -> (String, String, String) {
    let text = |pointer: &str| {
        system
            .pointer(pointer)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned()
    };
    let health = if text("/Status/HealthRollup").is_empty() {
        text("/Status/Health")
    } else {
        text("/Status/HealthRollup")
    };
    (text("/Model"), text("/PowerState"), health)
}

/// Everything iDRAC can add to the stats, read with `get`. Parts that fail
/// are left out; if nothing at all can be read, the first error is returned.
pub fn read_with(get: impl Fn(&str) -> Result<Value, String>) -> Result<Stats, String> {
    let mut stats = Stats {
        hardware_from: "iDRAC".to_owned(),
        ..Stats::default()
    };
    let mut first_error = None;
    let mut keep = |result: Result<Value, String>| match result {
        Ok(value) => Some(value),
        Err(error) => {
            first_error.get_or_insert(error);
            None
        }
    };
    let mut read_any = false;
    if let Some(system) = keep(get(SYSTEM)) {
        read_any = true;
        let (model, power_state, health) = parse_system(&system);
        stats.os = model;
        stats.power_state = power_state;
        stats.health = health;
    }
    if let Some(thermal) = keep(get(&format!("{CHASSIS}/Thermal"))) {
        read_any = true;
        (stats.temps, stats.fans) = parse_thermal(&thermal);
    }
    if let Some(power) = keep(get(&format!("{CHASSIS}/Power"))) {
        read_any = true;
        (stats.power_watts, stats.psus) = parse_power(&power);
    }
    if let Some(storage) = keep(get(&format!("{SYSTEM}/Storage"))) {
        read_any = true;
        let members = storage
            .get("Members")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for member in members.iter().take(MAX_CONTROLLERS) {
            let Some(path) = member.get("@odata.id").and_then(Value::as_str) else {
                continue;
            };
            if let Some(controller) = keep(get(path)) {
                stats.raid.extend(parse_controller(&controller));
            }
        }
    }
    if read_any {
        Ok(stats)
    } else {
        Err(first_error.unwrap_or_else(|| "couldn't read iDRAC".to_owned()))
    }
}

/// One look at iDRAC over the network.
pub fn read(config: &IdracConfig) -> Result<Stats, String> {
    let reader = Reader::new(config)?;
    read_with(|path| reader.get(path))
}

/// Adds what iDRAC read to the operating system's stats. iDRAC's sensors
/// replace the operating system's (they're more complete on a PowerEdge).
pub fn merge(local: &mut Stats, idrac: Stats) {
    if !idrac.temps.is_empty() {
        local.temps = idrac.temps;
    }
    if !idrac.fans.is_empty() {
        local.fans = idrac.fans;
    }
    local.power_watts = idrac.power_watts.or(local.power_watts);
    local.psus = idrac.psus;
    local.raid.extend(idrac.raid);
    local.power_state = idrac.power_state;
    local.health = idrac.health;
    local.hardware_from = if idrac.os.is_empty() {
        idrac.hardware_from
    } else {
        format!("{} ({})", idrac.hardware_from, idrac.os)
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Sample answers in the shape iDRAC 9 (on an R740) gives, cut down.
    fn sample(path: &str) -> Result<Value, String> {
        Ok(match path {
            SYSTEM => {
                json!({"Model": "PowerEdge R740", "PowerState": "On", "Status": {"Health": "OK", "HealthRollup": "Warning"}})
            }
            "/redfish/v1/Chassis/System.Embedded.1/Thermal" => json!({
                "Temperatures": [
                    {"Name": "System Board Inlet Temp", "ReadingCelsius": 22, "Status": {"Health": "OK", "State": "Enabled"}},
                    {"Name": "CPU1 Temp", "ReadingCelsius": 52, "Status": {"Health": "OK", "State": "Enabled"}},
                    {"Name": "CPU2 Temp", "ReadingCelsius": null, "Status": {"State": "Absent"}}
                ],
                "Fans": [
                    {"Name": "System Board Fan1A", "Reading": 4800, "ReadingUnits": "RPM", "Status": {"Health": "OK", "State": "Enabled"}},
                    {"FanName": "System Board Fan2A", "Reading": 0, "ReadingUnits": "RPM", "Status": {"Health": "Critical", "State": "Enabled"}}
                ]
            }),
            "/redfish/v1/Chassis/System.Embedded.1/Power" => json!({
                "PowerControl": [{"PowerConsumedWatts": 212}],
                "PowerSupplies": [
                    {"Name": "PS1 Status", "Status": {"Health": "OK", "State": "Enabled"}},
                    {"Name": "PS2 Status", "Status": {"Health": "Critical", "State": "Enabled"}}
                ]
            }),
            "/redfish/v1/Systems/System.Embedded.1/Storage" => json!({"Members": [
                {"@odata.id": "/redfish/v1/Systems/System.Embedded.1/Storage/RAID.Integrated.1-1"},
                {"@odata.id": "/redfish/v1/Systems/System.Embedded.1/Storage/AHCI.Embedded.1-1"}
            ]}),
            "/redfish/v1/Systems/System.Embedded.1/Storage/RAID.Integrated.1-1" => json!({
                "Name": "PERC H730P Mini", "Status": {"Health": "OK", "HealthRollup": "OK"},
                "StorageControllers": [{"Name": "PERC H730P Mini"}],
                "Drives": [{"@odata.id": "a"}, {"@odata.id": "b"}, {"@odata.id": "c"}, {"@odata.id": "d"}]
            }),
            "/redfish/v1/Systems/System.Embedded.1/Storage/AHCI.Embedded.1-1" => {
                json!({"Name": "AHCI", "Drives": []})
            }
            _ => return Err(format!("iDRAC has no {path}")),
        })
    }

    #[test]
    fn redfish_answers_become_stats() {
        let stats = read_with(sample).unwrap();
        assert_eq!(stats.os, "PowerEdge R740");
        assert_eq!(stats.power_state, "On");
        assert_eq!(stats.health, "Warning");
        assert_eq!(
            stats
                .temps
                .iter()
                .map(|temp| (temp.name.as_str(), temp.value))
                .collect::<Vec<_>>(),
            [("Inlet", 22.0), ("CPU1", 52.0)]
        );
        assert_eq!(stats.fans.len(), 2);
        assert_eq!(stats.fans[1].name, "Fan2A");
        assert_eq!(stats.power_watts, Some(212.0));
        assert_eq!(
            stats
                .psus
                .iter()
                .map(|psu| (psu.name.as_str(), psu.health.as_str()))
                .collect::<Vec<_>>(),
            [("PSU1", "OK"), ("PSU2", "Critical")]
        );
        assert_eq!(
            stats.raid,
            [Raid {
                name: "PERC H730P Mini".into(),
                health: "OK".into(),
                detail: "4 drives".into()
            }]
        );
        let mut local = Stats {
            host: "r740".into(),
            temps: vec![Sensor {
                name: "CPU0".into(),
                value: 50.0,
                health: String::new(),
            }],
            ..Stats::default()
        };
        merge(&mut local, stats);
        assert_eq!(local.host, "r740");
        assert_eq!(local.temps.len(), 2);
        let summary = crate::server::report(&local, "summary");
        assert!(
            summary.contains(
                "Needs a look: overall health is Warning; Fan2A is Critical; PSU2 is Critical."
            ),
            "{summary}"
        );
    }

    #[test]
    fn a_dead_idrac_gives_one_plain_error() {
        let error = read_with(|_| Err("couldn't reach iDRAC".to_owned())).unwrap_err();
        assert_eq!(error, "couldn't reach iDRAC");
    }

    #[test]
    fn addresses_are_cleaned_and_http_is_refused() {
        let config = |address: &str| IdracConfig {
            address: address.into(),
            ..IdracConfig::default()
        };
        assert_eq!(
            config("192.168.1.120").base_url().unwrap(),
            "https://192.168.1.120"
        );
        assert_eq!(
            config(" https://idrac.local:8443/ ").base_url().unwrap(),
            "https://idrac.local:8443"
        );
        assert!(config("http://192.168.1.120").base_url().is_err());
        assert!(
            config("https://root:calvin@192.168.1.120")
                .base_url()
                .is_err()
        );
        assert!(config("").base_url().is_err());
    }

    #[test]
    fn only_the_trusted_certificate_is_accepted() {
        // The SHA-256 of "abc", from the standard's own test vectors.
        assert_eq!(
            sha256_hex(b"abc").replace(':', ""),
            "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"
        );
        let trusted = sha256_hex(b"certificate one");
        let seen = Arc::new(Mutex::new(None));
        let verifier = PinnedCertificate {
            fingerprint: trusted.to_lowercase().replace(':', " "),
            seen: Arc::clone(&seen),
            provider: Arc::new(rustls::crypto::aws_lc_rs::default_provider()),
        };
        let name = ServerName::try_from("192.168.1.120").unwrap();
        let check = |der: &[u8]| {
            verifier.verify_server_cert(
                &CertificateDer::from(der.to_vec()),
                &[],
                &name,
                &[],
                UnixTime::now(),
            )
        };
        assert!(check(b"certificate one").is_ok());
        assert!(check(b"certificate two").is_err());
        assert_eq!(
            seen.lock().unwrap().clone().unwrap(),
            sha256_hex(b"certificate two")
        );
        let empty = PinnedCertificate {
            fingerprint: String::new(),
            seen,
            provider: Arc::new(rustls::crypto::aws_lc_rs::default_provider()),
        };
        assert!(
            empty
                .verify_server_cert(
                    &CertificateDer::from(b"x".to_vec()),
                    &[],
                    &name,
                    &[],
                    UnixTime::now()
                )
                .is_err()
        );
    }

    #[test]
    fn the_password_never_shows_in_debug_output() {
        let config = IdracConfig {
            address: "10.0.0.5".into(),
            user: "root".into(),
            password: "hunter2-secret".into(),
            fingerprint: "AA".into(),
        };
        assert!(!format!("{config:?}").contains("hunter2"));
        assert!(!config.is_set_up() || config.fingerprint.len() > 1);
    }

    /// Against a real TLS server with its own certificate, like iDRAC's:
    /// `STRATAGEM_TLS_TEST=127.0.0.1:8443 STRATAGEM_TLS_FINGERPRINT=<openssl's> cargo test real_tls`.
    #[test]
    fn real_tls_server_is_pinned() {
        let (Ok(address), Ok(expected)) = (
            std::env::var("STRATAGEM_TLS_TEST"),
            std::env::var("STRATAGEM_TLS_FINGERPRINT"),
        ) else {
            return;
        };
        let config = IdracConfig {
            address,
            user: "u".into(),
            password: "p".into(),
            ..IdracConfig::default()
        };
        let found = fetch_fingerprint(&config).unwrap();
        assert!(same_fingerprint(&found, &expected), "{found} vs {expected}");
        let trusted = Reader::new(&IdracConfig {
            fingerprint: found,
            ..config.clone()
        })
        .unwrap();
        assert_eq!(
            trusted.get("/redfish/v1").unwrap_err(),
            "iDRAC sent something that isn't JSON"
        );
        let other = Reader::new(&IdracConfig {
            fingerprint: sha256_hex(b"another"),
            ..config
        })
        .unwrap();
        assert!(
            other
                .get("/redfish/v1")
                .unwrap_err()
                .contains("certificate has changed")
        );
    }

    #[test]
    fn nothing_listens_means_no_fingerprint() {
        // Port 9 on this computer: nothing answers there.
        let config = IdracConfig {
            address: "127.0.0.1:9".into(),
            ..IdracConfig::default()
        };
        assert!(fetch_fingerprint(&config).is_err());
        let reader = Reader::new(&IdracConfig {
            fingerprint: "AA".into(),
            ..config
        })
        .unwrap();
        assert!(reader.get("/etc/passwd").is_err());
        assert!(
            reader
                .get("/redfish/v1")
                .unwrap_err()
                .contains("couldn't reach")
        );
    }
}
