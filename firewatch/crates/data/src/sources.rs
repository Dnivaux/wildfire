//! Accès réseau aux sources ouvertes. Aucune clé d'API n'est nécessaire.
use anyhow::{anyhow, Context, Result};
use firewatch_core::raster::Domain;
use serde_json::{json, Value};

pub const CAMERAS_URL: &str = "https://www.data.gouv.fr/api/1/datasets/r/61fb14bf-ca9d-4f66-a7f8-736aa90c5795";
const WFS: &str = "https://data.geopf.fr/wfs/ows";
const ALTI: &str = "https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json";
const OPEN_METEO: &str = "https://archive-api.open-meteo.com/v1/archive";

pub fn client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder().user_agent("firewatch-desktop/0.1").timeout(std::time::Duration::from_secs(300)).build()?)
}

/// Série horaire ERA5 (UTC) à un nœud de la grille 0,25° via l'API d'archive Open-Meteo.
pub async fn era5_node(c: &reqwest::Client, lat: f64, lon: f64, start: &str, end: &str) -> Result<Value> {
    let r = c.get(OPEN_METEO).query(&[
        ("latitude", lat.to_string()), ("longitude", lon.to_string()), ("start_date", start.into()), ("end_date", end.into()),
        ("hourly", "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation".into()),
        ("models", "era5".into()), ("wind_speed_unit", "ms".into()), ("timezone", "UTC".into()),
    ]).send().await.context("Open-Meteo")?;
    if !r.status().is_success() { return Err(anyhow!("Open-Meteo : HTTP {}", r.status())); }
    Ok(r.json().await?)
}

/// Prévision horaire Open-Meteo à un point (modèles ECMWF / Météo-France), avec `past_days` jours passés et `forecast_days` à venir.
pub async fn forecast_point(c: &reqwest::Client, lat: f64, lon: f64, past_days: u32, forecast_days: u32) -> Result<Value> {
    let r = c.get("https://api.open-meteo.com/v1/forecast").query(&[
        ("latitude", lat.to_string()), ("longitude", lon.to_string()), ("past_days", past_days.min(92).to_string()), ("forecast_days", forecast_days.clamp(1, 16).to_string()),
        ("hourly", "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation".into()), ("wind_speed_unit", "ms".into()), ("timezone", "UTC".into()),
    ]).send().await.context("Open-Meteo (prévisions)")?;
    if !r.status().is_success() { return Err(anyhow!("Open-Meteo (prévisions) : HTTP {}", r.status())); }
    Ok(r.json().await?)
}

/// Couche WFS de la Géoplateforme IGN, filtrée par CQL.
pub async fn wfs(c: &reqwest::Client, typename: &str, cql: &str) -> Result<Value> {
    let r = c.get(WFS).query(&[
        ("SERVICE", "WFS"), ("VERSION", "2.0.0"), ("REQUEST", "GetFeature"), ("TYPENAMES", typename),
        ("OUTPUTFORMAT", "application/json"), ("COUNT", "50000"), ("CQL_FILTER", cql),
        // lon/lat garanti : BD Forêt renvoie sinon du Lambert-93 (mètres)
        ("SRSNAME", "urn:ogc:def:crs:OGC:1.3:CRS84"),
    ]).send().await.with_context(|| format!("WFS {typename}"))?;
    if !r.status().is_success() { return Err(anyhow!("WFS {typename} : HTTP {}", r.status())); }
    Ok(r.json().await?)
}

pub async fn cameras_raw(c: &reqwest::Client) -> Result<Vec<u8>> {
    let r = c.get(CAMERAS_URL).send().await.context("data.gouv.fr")?;
    if !r.status().is_success() { return Err(anyhow!("data.gouv.fr : HTTP {}", r.status())); }
    Ok(r.bytes().await?.to_vec())
}

/// Altitudes (RGE ALTI, IGN) aux centres de cellules du domaine, par lots de 4000 points (POST JSON).
pub async fn dem(c: &reqwest::Client, d: &Domain) -> Result<Vec<f32>> {
    use futures::stream::{self, StreamExt};
    let mut pts = Vec::with_capacity(d.len());
    for row in 0..d.ny { for col in 0..d.nx { pts.push(d.lonlat(col, row)); } }
    let chunks: Vec<(usize, Vec<(f64, f64)>)> = pts.chunks(4000).enumerate().map(|(i, c)| (i, c.to_vec())).collect();
    let results: Vec<Result<(usize, Vec<f32>)>> = stream::iter(chunks).map(|(i, ch)| {
        let c = c.clone();
        async move {
            let body = json!({
                "lon": ch.iter().map(|p| format!("{:.5}", p.0)).collect::<Vec<_>>().join("|"),
                "lat": ch.iter().map(|p| format!("{:.5}", p.1)).collect::<Vec<_>>().join("|"),
                "resource": "ign_rge_alti_wld", "zonly": "true",
            });
            let mut last = anyhow!("aucune tentative");
            for attempt in 0..3 {
                match c.post(ALTI).json(&body).send().await {
                    Ok(r) if r.status().is_success() => {
                        let v: Value = r.json().await?;
                        let z: Vec<f32> = v["elevations"].as_array().ok_or_else(|| anyhow!("pas d'altitudes"))?
                            .iter().map(|x| x.as_f64().map(|f| f as f32).unwrap_or(f32::NAN)).collect();
                        if z.len() != ch.len() { return Err(anyhow!("lot {i} : {} valeurs pour {} points", z.len(), ch.len())); }
                        return Ok((i, z));
                    }
                    Ok(r) => last = anyhow!("altimétrie : HTTP {}", r.status()),
                    Err(e) => last = e.into(),
                }
                tokio::time::sleep(std::time::Duration::from_millis(500 * (attempt + 1))).await;
            }
            Err(last)
        }
    }).buffer_unordered(4).collect().await;
    let mut parts: Vec<(usize, Vec<f32>)> = results.into_iter().collect::<Result<_>>()?;
    parts.sort_by_key(|p| p.0);
    let mut z: Vec<f32> = parts.into_iter().flat_map(|p| p.1).collect();
    // valeurs manquantes (hors couverture, -99999) : remplacées par la médiane
    let mut valid: Vec<f32> = z.iter().copied().filter(|v| v.is_finite() && *v > -500.0).collect();
    valid.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = valid.get(valid.len() / 2).copied().ok_or_else(|| anyhow!("MNT vide"))?;
    for v in z.iter_mut() { if !v.is_finite() || *v < -500.0 { *v = med; } }
    Ok(z)
}

/// Appel GET Open-Meteo qui patiente en cas de limite par minute (429) et abandonne proprement sur limite horaire / journalière.
async fn open_meteo_get(c: &reqwest::Client, url: &str, query: &[(&str, String)], wait_log: &(dyn Fn(&str) + Send + Sync)) -> Result<Value> {
    for attempt in 0..12 {
        let r = c.get(url).query(query).send().await.context("Open-Meteo")?;
        let status = r.status();
        let body = r.text().await.unwrap_or_default();
        if status.is_success() { return serde_json::from_str(&body).context("réponse Open-Meteo illisible"); }
        let reason = serde_json::from_str::<Value>(&body).ok().and_then(|v| v["reason"].as_str().map(String::from)).unwrap_or_else(|| body.chars().take(120).collect());
        if status.as_u16() == 429 && reason.to_lowercase().contains("minutely") {
            wait_log(&format!("limite par minute d'Open-Meteo : pause de 65 s (tentative {}/12)", attempt + 1));
            tokio::time::sleep(std::time::Duration::from_secs(65)).await;
            continue;
        }
        return Err(anyhow!("Open-Meteo : HTTP {status} : {reason}"));
    }
    Err(anyhow!("Open-Meteo : limite par minute toujours atteinte après 12 tentatives"))
}

fn as_list(v: Value) -> Vec<Value> { match v { Value::Array(a) => a, o => vec![o] } }
fn join(xs: &[f64]) -> String { xs.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",") }

/// ERA5 horaire (UTC) pour plusieurs points d'un coup.
pub async fn era5_batch(c: &reqwest::Client, lats: &[f64], lons: &[f64], start: &str, end: &str, wait_log: &(dyn Fn(&str) + Send + Sync)) -> Result<Vec<Value>> {
    let v = open_meteo_get(c, OPEN_METEO, &[("latitude", join(lats)), ("longitude", join(lons)), ("start_date", start.into()), ("end_date", end.into()),
        ("hourly", "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation".into()), ("models", "era5".into()),
        ("wind_speed_unit", "ms".into()), ("timezone", "UTC".into())], wait_log).await?;
    Ok(as_list(v))
}

/// Prévisions horaires pour plusieurs points d'un coup.
pub async fn forecast_batch(c: &reqwest::Client, lats: &[f64], lons: &[f64], past_days: u32, forecast_days: u32, wait_log: &(dyn Fn(&str) + Send + Sync)) -> Result<Vec<Value>> {
    let v = open_meteo_get(c, "https://api.open-meteo.com/v1/forecast", &[("latitude", join(lats)), ("longitude", join(lons)), ("past_days", past_days.min(92).to_string()),
        ("forecast_days", forecast_days.clamp(1, 16).to_string()), ("hourly", "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation".into()),
        ("wind_speed_unit", "ms".into()), ("timezone", "UTC".into())], wait_log).await?;
    Ok(as_list(v))
}
