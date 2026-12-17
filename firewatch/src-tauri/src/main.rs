// Évite l'ouverture d'une console sous Windows en version publiée
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use firewatch_data::national::{CellSeries, National, NationalPayload};
use firewatch_data::region::Region;
use firewatch_data::spectral::SpectralPayload;
use firewatch_data::model::{CalibResponse, EnsResponse, ForecastRequest, ForecastResponse, InitPayload, SimRequest, SimResponse};
use firewatch_remote::Settings;
use firewatch_data::service::{Progress, Service};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use firewatch_vision::{Detections, Detector};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::{Emitter, Manager, State};

#[derive(Default)]
struct AppState { home: Mutex<Option<Arc<Service>>>, svc: Mutex<Option<Arc<Service>>>, national: Mutex<Option<Arc<National>>>, det: Mutex<Option<(String, Arc<Detector>, Option<serde_json::Value>)>> }

/// Dossiers où chercher `models/` ou `tools/` : données de l'application, ressources, dossier courant et parents de l'exécutable.
fn candidate_dirs(app: &tauri::AppHandle, sub: &str) -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = app.path().app_data_dir() { v.push(d.join(sub)); }
    if let Ok(d) = app.path().resource_dir() { v.push(d.join(sub)); v.push(d.join("_up_").join(sub)); }
    if let Ok(c) = std::env::current_dir() { v.push(c.join(sub)); v.push(c.join("..").join(sub)); }
    if let Ok(e) = std::env::current_exe() { for a in e.ancestors().take(7) { v.push(a.join(sub)); } }
    v
}

#[derive(Serialize)]
struct DetectorStatus { loaded: bool, name: String, input: [usize; 2], classes: Vec<String>, searched: Vec<String>, card: Option<serde_json::Value> }

fn status(state: &State<'_, AppState>, searched: Vec<String>) -> DetectorStatus {
    match &*state.det.lock().unwrap() {
        Some((name, d, card)) => DetectorStatus { loaded: true, name: name.clone(), input: [d.input.0, d.input.1], classes: d.names.clone(), searched, card: card.clone() },
        None => DetectorStatus { loaded: false, name: String::new(), input: [0, 0], classes: vec![], searched, card: None },
    }
}

/// État du détecteur YOLO ; au premier appel, charge le premier fichier .onnx trouvé dans `models/`.
#[tauri::command]
async fn detector_status(app: tauri::AppHandle, state: State<'_, AppState>) -> Result<DetectorStatus, String> {
    let dirs = candidate_dirs(&app, "models");
    let searched = dirs.iter().map(|d| d.display().to_string()).collect();
    if state.det.lock().unwrap().is_none() {
        'outer: for d in &dirs {
            let Ok(rd) = std::fs::read_dir(d) else { continue };
            let mut files: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "onnx")).collect();
            files.sort();
            for f in files {
                if let Ok(det) = Detector::from_path(&f) {
                    let card = std::fs::read(f.with_extension("json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
                    *state.det.lock().unwrap() = Some((f.file_name().unwrap().to_string_lossy().into_owned(), Arc::new(det), card));
                    break 'outer;
                }
            }
        }
    }
    Ok(status(&state, searched))
}

/// Importe un modèle .onnx choisi par l'utilisateur (copié dans le dossier de données de l'application).
#[tauri::command]
async fn import_model(app: tauri::AppHandle, state: State<'_, AppState>, name: String, data_b64: String) -> Result<DetectorStatus, String> {
    let bytes = B64.decode(data_b64).map_err(|e| e.to_string())?;
    let det = Detector::from_bytes(&bytes, None).map_err(|e| format!("{e:#}"))?;
    if let Ok(dir) = app.path().app_data_dir() {
        let dir = dir.join("models");
        if std::fs::create_dir_all(&dir).is_ok() {
            let safe: String = name.chars().filter(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | '_')).collect();
            let _ = std::fs::write(dir.join(if safe.is_empty() { "modele.onnx".into() } else { safe }), &bytes);
        }
    }
    *state.det.lock().unwrap() = Some((name, Arc::new(det), None));
    Ok(status(&state, vec![]))
}

#[tauri::command]
async fn detect(state: State<'_, AppState>, image_b64: String, conf: f32, iou: f32) -> Result<Detections, String> {
    let det = state.det.lock().unwrap().as_ref().map(|d| d.1.clone()).ok_or("aucun modèle YOLO chargé : importez un fichier .onnx")?;
    let bytes = B64.decode(image_b64).map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || det.detect(&bytes, conf.clamp(0.01, 0.99), iou.clamp(0.05, 0.95)).map_err(|e| format!("{e:#}")))
        .await.map_err(|e| e.to_string())?
}

fn service(state: &State<'_, AppState>) -> Result<Arc<Service>, String> {
    state.svc.lock().unwrap().clone().ok_or_else(|| "les données ne sont pas encore chargées".to_string())
}

/// Charge (ou recharge depuis le cache disque) le cas d'étude de Fontainebleau et en fait la zone active.
#[tauri::command]
async fn init(app: tauri::AppHandle, state: State<'_, AppState>) -> Result<Arc<InitPayload>, String> {
    if let Some(svc) = state.home.lock().unwrap().clone() { *state.svc.lock().unwrap() = Some(svc.clone()); return Ok(svc.init_payload()); }
    let dir = app.path().app_cache_dir().map_err(|e| e.to_string())?.join("data");
    let handle = app.clone();
    let progress = Arc::new(move |p: Progress| { let _ = handle.emit("init-progress", p); });
    let svc = Arc::new(Service::load(dir, progress, Region::fontainebleau()).await.map_err(|e| format!("{e:#}"))?);
    *state.home.lock().unwrap() = Some(svc.clone());
    *state.svc.lock().unwrap() = Some(svc.clone());
    Ok(svc.init_payload())
}

/// Zone libre : 40 km autour d'un point cliqué, départ de feu à l'heure UTC donnée (« AAAA-MM-JJTHH:00 ») ou maintenant.
/// Météo ERA5 puis prévisions Open-Meteo ; simulation non calibrée.
#[tauri::command]
async fn region_init(app: tauri::AppHandle, state: State<'_, AppState>, lon: f64, lat: f64, t_utc: Option<String>) -> Result<Arc<InitPayload>, String> {
    let t = match t_utc.as_deref().filter(|s| !s.is_empty()) {
        Some(s) => firewatch_core::time::parse_hour(s).ok_or("date illisible (attendu : AAAA-MM-JJTHH:00)")?,
        None => firewatch_core::time::now_hour_utc(),
    };
    let region = Region::free(lon, lat, t).map_err(|e| format!("{e:#}"))?;
    let dir = app.path().app_cache_dir().map_err(|e| e.to_string())?.join("data");
    let handle = app.clone();
    let progress = Arc::new(move |p: Progress| { let _ = handle.emit("init-progress", p); });
    let svc = Arc::new(Service::load(dir, progress, region).await.map_err(|e| format!("{e:#}"))?);
    *state.svc.lock().unwrap() = Some(svc.clone());
    Ok(svc.init_payload())
}

/// Carte nationale du danger (FWI) : charge ou complète le cache, puis renvoie les rasters des 14 jours.
#[tauri::command]
async fn national_load(app: tauri::AppHandle, state: State<'_, AppState>, res_deg: Option<f64>, force: Option<bool>) -> Result<NationalPayload, String> {
    if !force.unwrap_or(false) {
        if let Some(n) = state.national.lock().unwrap().clone() { return Ok(n.payload()); }
    }
    let dir = app.path().app_cache_dir().map_err(|e| e.to_string())?.join("data");
    let handle = app.clone();
    let progress = Arc::new(move |p: Progress| { let _ = handle.emit("national-progress", p); });
    let cache = firewatch_data::cache::Cache::new(dir).map_err(|e| e.to_string())?;
    let nat = Arc::new(National::load(&cache, progress, res_deg.unwrap_or(1.0).clamp(0.25, 2.0)).await.map_err(|e| format!("{e:#}"))?);
    let payload = nat.payload();
    *state.national.lock().unwrap() = Some(nat);
    Ok(payload)
}

/// Cartes des 14 jours autour d'une date (« AAAA-MM-JJ ») : n'importe quel jour de la saison en cache, jusqu'aux prévisions.
#[tauri::command]
fn national_payload(state: State<'_, AppState>, center: String) -> Result<NationalPayload, String> {
    let n = state.national.lock().unwrap().clone().ok_or("carte nationale non chargée")?;
    Ok(if center.is_empty() { n.payload() } else { n.payload_at(&center) })
}

#[tauri::command]
fn national_cell(state: State<'_, AppState>, lon: f64, lat: f64, center: String) -> Result<CellSeries, String> {
    let n = state.national.lock().unwrap().clone().ok_or("carte nationale non chargée")?;
    n.cell_series(lon, lat, &center).ok_or_else(|| "aucun nœud".to_string())
}

#[tauri::command]
async fn simulate(state: State<'_, AppState>, req: SimRequest) -> Result<SimResponse, String> {
    let svc = service(&state)?;
    tauri::async_runtime::spawn_blocking(move || svc.simulate(&req).map_err(|e| format!("{e:#}"))).await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn ensemble(state: State<'_, AppState>, req: SimRequest) -> Result<EnsResponse, String> {
    let svc = service(&state)?;
    tauri::async_runtime::spawn_blocking(move || svc.ensemble(&req).map_err(|e| format!("{e:#}"))).await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn calibrate(state: State<'_, AppState>, req: SimRequest) -> Result<CalibResponse, String> {
    let svc = service(&state)?;
    tauri::async_runtime::spawn_blocking(move || svc.calibrate(&req).map_err(|e| format!("{e:#}"))).await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn forecast(state: State<'_, AppState>, req: ForecastRequest) -> Result<ForecastResponse, String> {
    let svc = service(&state)?;
    tauri::async_runtime::spawn_blocking(move || svc.forecast(&req).map_err(|e| format!("{e:#}"))).await.map_err(|e| e.to_string())?
}

/// Validation de la simulation par la cicatrice Sentinel-2 (grilles produites par python/sentinel2_fire.py).
#[tauri::command]
async fn spectral(app: tauri::AppHandle, state: State<'_, AppState>, threshold: f64) -> Result<SpectralPayload, String> {
    let svc = state.home.lock().unwrap().clone().ok_or("le cas d'étude n'est pas chargé")?;
    let dir = candidate_dirs(&app, "data/spectral").into_iter().find(|d| d.join("meta.json").exists())
        .ok_or("données spectrales absentes : lancez python/sentinel2_fire.py (dossier data/spectral)")?;
    tauri::async_runtime::spawn_blocking(move || svc.spectral(&dir, 200, threshold.clamp(0.0, 1.0)).map_err(|e| format!("{e:#}"))).await.map_err(|e| e.to_string())?
}

#[tauri::command]
fn get_settings(app: tauri::AppHandle) -> Settings {
    app.path().app_data_dir().map(|d| Settings::load(&d)).unwrap_or_default()
}

#[tauri::command]
fn save_settings(app: tauri::AppHandle, settings: Settings) -> Result<(), String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    settings.save(&dir).map_err(|e| e.to_string())
}

/// Appel du serveur d'inférence (PC avec GPU) : seules /health et /v1/... sont joignables.
#[tauri::command]
async fn remote_call(method: String, url: String, token: String, path: String, body: Option<serde_json::Value>) -> Result<serde_json::Value, String> {
    firewatch_remote::call(&method, &url, &token, &path, body).await.map_err(|e| format!("{e:#}"))
}

/// Écrit un export (JSON / CSV) dans le dossier Téléchargements ; renvoie le chemin.
#[tauri::command]
fn export_file(app: tauri::AppHandle, name: String, content: String) -> Result<String, String> {
    let dir = app.path().download_dir().map_err(|e| e.to_string())?;
    let safe: String = name.chars().filter(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | '_')).collect();
    let path = dir.join(if safe.is_empty() { "export.txt".to_string() } else { safe });
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![init, simulate, ensemble, calibrate, forecast, spectral, region_init, national_load, national_payload, national_cell, detector_status, import_model, detect, get_settings, save_settings, remote_call, export_file])
        .run(tauri::generate_context!())
        .expect("erreur au lancement de l'application Tauri");
}
