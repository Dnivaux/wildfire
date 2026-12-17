//! Client du serveur d'inférence (python/server/firewatch_server.py). Le jeton n'est jamais écrit dans les messages d'erreur.
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;
use std::time::Duration;

/// Serveur local par défaut (python/server/firewatch_server.py --port 8765).
pub const DEFAULT_URL: &str = "http://127.0.0.1:8765";

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct Settings {
    pub server_url: String,
    pub token: String,
    pub python: String,
}

impl Settings {
    pub fn load(dir: &Path) -> Settings {
        let mut s: Settings = std::fs::read(dir.join("settings.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        if s.server_url.trim().is_empty() { s.server_url = DEFAULT_URL.into(); }
        s
    }
    /// Écrit settings.json ; sous Unix le fichier n'est lisible que par l'utilisateur (il contient le jeton).
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("settings.json");
        std::fs::write(&path, serde_json::to_vec_pretty(self)?)?;
        #[cfg(unix)]
        { use std::os::unix::fs::PermissionsExt; std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?; }
        Ok(())
    }
}

/// Seules /health et /v1/... sont joignables, en http(s).
fn check(url: &str, path: &str) -> Result<String> {
    let base = url.trim().trim_end_matches('/');
    if !(base.starts_with("http://") || base.starts_with("https://")) { return Err(anyhow!("l'adresse du serveur doit commencer par http:// ou https://")); }
    if !(path == "/health" || path.starts_with("/v1/")) || path.contains("..") { return Err(anyhow!("chemin non autorisé : {path}")); }
    Ok(format!("{base}{path}"))
}

pub async fn call(method: &str, url: &str, token: &str, path: &str, body: Option<Value>) -> Result<Value> {
    let full = check(url, path)?;
    let client = reqwest::Client::builder().timeout(Duration::from_secs(600)).build()?;
    let mut rq = if method.eq_ignore_ascii_case("POST") { client.post(&full) } else { client.get(&full) };
    if !token.is_empty() { rq = rq.bearer_auth(token); }
    if let Some(b) = body { rq = rq.json(&b); }
    let resp = rq.send().await.map_err(|e| anyhow!("serveur injoignable ({}): {}", url, e.without_url()))?;
    let status = resp.status();
    let text = resp.text().await.context("réponse illisible")?;
    if !status.is_success() {
        let detail = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["detail"].as_str().map(String::from)).unwrap_or_else(|| text.chars().take(200).collect());
        return Err(anyhow!("le serveur répond {status} : {detail}"));
    }
    serde_json::from_str(&text).context("réponse JSON invalide")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_and_scheme_rules() {
        assert!(check("http://10.0.0.5:8765/", "/health").is_ok());
        assert!(check("ftp://x", "/health").is_err());
        assert!(check("http://x", "/etc/passwd").is_err());
        assert!(check("http://x", "/v1/../admin").is_err());
        assert_eq!(check("https://srv:1/", "/v1/jobs/abc").unwrap(), "https://srv:1/v1/jobs/abc");
    }
    #[test]
    fn settings_roundtrip() {
        let d = std::env::temp_dir().join(format!("fw_settings_{}", std::process::id()));
        let s = Settings { server_url: "http://a:1".into(), token: "t0k".into(), python: "python3".into() };
        s.save(&d).unwrap();
        assert_eq!(Settings::load(&d).token, "t0k");
        std::fs::remove_dir_all(d).ok();
    }
}
