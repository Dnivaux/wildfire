//! Feux cartographiés en France par EFFIS (European Forest Fire Information System, Copernicus) : une entrée par feu,
//! avec date de détection, surface, commune, part de chaque occupation du sol et contour. EFFIS cartographie les surfaces
//! brûlées à partir de MODIS, VIIRS et Sentinel-2 ; les petits feux (moins de quelques dizaines d'hectares) manquent souvent.
//! L'API REST n'envoie pas d'en-tête CORS : la requête passe donc par le moteur Rust, avec un cache disque par année.
use crate::cache::Cache;
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::time::{Duration, SystemTime};

const API: &str = "https://api.effis.emergency.copernicus.eu/rest/2/burntareas/current/";

fn round_coords(v: &Value) -> Value {
    match v {
        Value::Array(a) => Value::Array(a.iter().map(round_coords).collect()),
        Value::Number(n) => n.as_f64().map(|x| json!((x * 1e4).round() / 1e4)).unwrap_or(v.clone()),
        _ => v.clone(),
    }
}

fn pct(r: &Value, keys: &[&str]) -> f64 {
    keys.iter().map(|k| r[*k].as_str().and_then(|s| s.parse::<f64>().ok()).or_else(|| r[*k].as_f64()).unwrap_or(0.0)).sum::<f64>().round()
}

/// Une entrée de l'API -> une entité GeoJSON allégée.
fn feature(r: &Value) -> Option<Value> {
    let date = r["firedate"].as_str()?;
    let geom = if r["shape"].is_object() { round_coords(&r["shape"]) } else { r["centroid"].clone() };
    Some(json!({
        "type": "Feature", "geometry": geom,
        "properties": {
            "id": r["id"], "date": &date[..10], "time": date, "area_ha": r["area_ha"].as_f64().unwrap_or(0.0),
            "commune": r["commune"], "province": r["province"],
            "lon": r["centroid"]["coordinates"][0], "lat": r["centroid"]["coordinates"][1],
            "forest_pct": pct(r, &["broadlea", "conifer", "mixed"]),
            "shrub_pct": pct(r, &["scleroph", "transit", "othernatlc"]),
            "agri_pct": pct(r, &["agriareas"]),
            "natura2000_pct": pct(r, &["percna2k"]),
        }
    }))
}

/// Feux d'une année en France. Années passées : cache permanent ; année en cours : rafraîchi toutes les 6 heures.
pub async fn fires_year(cache: &Cache, year: i32, current_year: i32) -> Result<Value> {
    let name = format!("effis_fr_{year}.json");
    let fresh = cache.read(&name).filter(|_| {
        year < current_year
            || std::fs::metadata(cache.dir().join(&name)).and_then(|m| m.modified()).ok()
                .and_then(|t| SystemTime::now().duration_since(t).ok()).map_or(false, |age| age < Duration::from_secs(6 * 3600))
    });
    if let Some(b) = fresh { return Ok(serde_json::from_slice(&b)?); }

    let c = crate::sources::client()?;
    let mut feats = Vec::new();
    let mut url = format!("{API}?country=FR&firedate__gte={year}-01-01&firedate__lt={}-01-01&limit=1000&ordering=firedate", year + 1);
    for _ in 0..20 {
        let v: Value = c.get(&url).send().await?.error_for_status()?.json().await?;
        for r in v["results"].as_array().ok_or_else(|| anyhow!("réponse EFFIS inattendue"))? { if let Some(f) = feature(r) { feats.push(f); } }
        match v["next"].as_str() { Some(n) => url = n.replacen("http://", "https://", 1), None => break }
    }
    let out = json!({
        "type": "FeatureCollection", "year": year, "count": feats.len(), "features": feats,
        "source": "EFFIS, Copernicus Emergency Management Service (burnt areas, API REST v2)",
        "fetched_utc": firewatch_core::time::date_string(firewatch_core::time::now_hour_utc()),
    });
    // en cas d'échec réseau, l'ancien cache reste utilisable
    let _ = cache.write(&name, &serde_json::to_vec(&out)?);
    Ok(out)
}

/// Lecture du cache seul (hors ligne), même périmé.
pub fn cached(cache: &Cache, year: i32) -> Option<Value> {
    cache.read(&format!("effis_fr_{year}.json")).and_then(|b| serde_json::from_slice(&b).ok())
}
