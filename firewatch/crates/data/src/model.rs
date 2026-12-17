use firewatch_core::spread::{Calibration, EnsConfig, Params};
use firewatch_core::weather::DailyRow;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Serialize, Clone)]
pub struct Event {
    pub id: String, pub kind: String, pub t_min: f64, pub local: String, pub uncertain_time: bool,
    pub lon: Option<f64>, pub lat: Option<f64>, pub label: String, pub note: String, pub area_ha: Option<f64>,
}

#[derive(Serialize, Clone)]
pub struct Reference { pub id: String, pub role: String, pub label: String, pub t_min: f64, pub area_ha: f64, pub note: String }

#[derive(Serialize, Clone)]
pub struct Camera {
    pub id: i64, pub lon: f64, pub lat: f64,
    pub surveillance: Option<String>, pub kind: Option<String>, pub mount: Option<String>,
    /// azimut de visée (°) quand l'étiquette `camera:direction` est exploitable
    pub direction: Option<f64>,
}

#[derive(Serialize, Clone)]
pub struct DataCard {
    pub id: String, pub name: String, pub provider: String, pub license: String, pub time_coverage: String, pub acquisition: String,
    pub crs: String, pub resolution: String, pub variables: String, pub limitations: String, pub url: String,
}

#[derive(Serialize)]
pub struct Raster8 { pub nx: usize, pub ny: usize, pub b64: String }

#[derive(Serialize)]
pub struct DomainInfo { pub lon_min: f64, pub lon_max: f64, pub lat_min: f64, pub lat_max: f64, pub cell_m: f64, pub nx: usize, pub ny: usize }

#[derive(Serialize)]
pub struct WeatherWindow {
    pub temp: Vec<f32>, pub rh: Vec<f32>, pub wind_ms: Vec<f32>, pub wind_dir: Vec<f32>, pub precip: Vec<f32>,
    pub ffmc: Vec<f32>, pub isi: Vec<f32>, pub bui: Vec<f32>, pub fwi: Vec<f32>, pub angstrom: Vec<f32>,
}

#[derive(Serialize)]
pub struct CheckPoint { pub id: String, pub role: String, pub label: String, pub t_min: f64, pub target_ha: f64, pub sim_ha: f64, pub free_ha: f64 }

#[derive(Serialize, Clone)]
pub struct CalibSet { pub k: Calibration, pub supp: Calibration }

#[derive(Serialize, Clone)]
pub struct RegionInfo { pub id: String, pub name: String, pub kind: String, pub calibrated: bool, pub ignition: [f64; 2], pub weather_note: String }

#[derive(Serialize)]
pub struct InitPayload {
    pub region: RegionInfo,
    pub domain: DomainInfo,
    pub origin_utc: String, pub hours: usize, pub utc_offset_h: i64,
    pub events: Vec<Event>, pub references: Vec<Reference>, pub evacuated: Vec<String>,
    pub sources: Vec<(String, String)>,
    pub weather: WeatherWindow, pub daily: Vec<DailyRow>,
    pub grid_point: [f64; 2],
    pub fuel: Raster8, pub fuel_names: Vec<String>, pub fuel_colors: Vec<[u8; 3]>, pub hillshade: Option<Raster8>,
    pub roads: Value, pub communes: Value, pub cameras: Vec<Camera>,
    pub class_thresholds: Vec<f64>, pub class_names: Vec<String>,
    pub default_params: Params, pub calibration: CalibSet, pub checks: Vec<CheckPoint>,
    pub data_cards: Vec<DataCard>,
}

#[derive(Deserialize, Clone)]
pub struct IgnReq { pub lon: f64, pub lat: f64, pub t_min: f64 }

#[derive(Deserialize, Clone, Default)]
pub struct SimRequest {
    pub cell_m: Option<f64>,
    pub ignitions: Vec<IgnReq>,
    pub k: Option<f64>, pub wind_bias_deg: Option<f64>, pub wind_scale: Option<f64>, pub lb_max: Option<f64>,
    pub supp_from_min: Option<f64>, pub supp_factor: Option<f64>, pub fix_min: Option<f64>,
    /// vrai : feu libre (ni lutte ni fixation)
    pub free: Option<bool>,
    pub t_end_h: Option<f64>,
    pub ens: Option<EnsConfig>,
    pub ref_id: Option<String>,
}

#[derive(Serialize)]
pub struct CommuneEta { pub id: u16, pub name: String, pub population: i64, pub eta_min: f32, pub evacuated: bool }

#[derive(Serialize)]
pub struct SimResponse {
    pub nx: usize, pub ny: usize, pub cell_m: f64,
    /// minutes depuis l'origine, u16 little-endian en base64 ; 65535 = non atteint
    pub arrival_b64: String,
    pub area_h: Vec<f32>,
    pub communes: Vec<CommuneEta>,
    pub params: Params, pub burned_ha: f64, pub elapsed_ms: f64,
}

#[derive(Serialize)]
pub struct CommuneProb { pub id: u16, pub name: String, pub population: i64, pub p_touch: f32, pub eta: [f32; 3], pub evacuated: bool }

#[derive(Serialize)]
pub struct EnsResponse {
    pub nx: usize, pub ny: usize, pub n: usize,
    pub layer_min: Vec<f32>, pub layers_b64: Vec<String>,
    pub area_q: Vec<[f32; 3]>, pub communes: Vec<CommuneProb>, pub elapsed_ms: f64,
}

/// Graine issue d'une détection par caméra : direction connue, distance inconnue (pas un point précis).
#[derive(Deserialize, Clone)]
pub struct ObsSeed { pub lon: f64, pub lat: f64, pub az_deg: f64, pub d_min_km: f64, pub d_max_km: f64, pub t_min: f64 }

#[derive(Deserialize, Clone, Default)]
pub struct ForecastRequest {
    pub sim: SimRequest,
    /// instant de l'état observé (minutes depuis l'origine) pour la source « simulation »
    pub t_min: f64,
    pub horizons_h: Option<Vec<f64>>,
    pub obs: Option<ObsSeed>,
}

#[derive(Serialize)]
pub struct ForecastResponse {
    pub nx: usize, pub ny: usize, pub n: usize,
    pub source: String, pub t0_min: f64, pub inside_domain: bool,
    pub horizons_h: Vec<f64>, pub layer_min: Vec<f32>, pub layers_b64: Vec<String>,
    /// surface supplémentaire brûlée (ha) à chaque horizon : p10, p50, p90
    pub new_area_q: Vec<[f32; 3]>, pub observed_ha: f64,
    pub communes: Vec<CommuneProb>, pub elapsed_ms: f64,
}

#[derive(Serialize)]
pub struct CalibResponse { pub calibration: CalibSet, pub checks: Vec<CheckPoint>, pub params: Params, pub elapsed_ms: f64 }

#[cfg(test)]
mod tests {
    use super::*;

    /// Régression : l'interface n'envoie que `ens: { n }` ; les autres champs doivent prendre leur valeur par défaut.
    #[test]
    fn partial_ensemble_request_deserializes() {
        let r: SimRequest = serde_json::from_str(r#"{"ignitions":[{"lon":2.55,"lat":48.38,"t_min":7050}],"cell_m":100,"ens":{"n":50}}"#).unwrap();
        let e = r.ens.unwrap();
        assert_eq!(e.n, 50);
        assert_eq!(e.seed, 1);
        assert!(e.sigma_pos_m > 0.0 && e.sigma_supp > 0.0);
        let none: SimRequest = serde_json::from_str(r#"{"ignitions":[]}"#).unwrap();
        assert!(none.ens.is_none() && none.k.is_none());
    }
}
