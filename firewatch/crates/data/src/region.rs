//! Région d'étude : emprise, point d'allumage, fenêtre temporelle, météo à charger, événements et références.
//! Fontainebleau (cas d'étude calibré) et « zone libre » (n'importe où en France métropolitaine, non calibrée) partagent le même moteur.
use crate::context as ctx;
use crate::model::{Event, Reference};
use anyhow::{anyhow, Result};
use firewatch_core::time::{date_string, fmt_hour, now_hour_utc};

#[derive(Clone)]
pub struct Region {
    pub id: String,
    pub name: String,
    /// "case" (cas d'étude calibré) ou "free" (zone libre, non calibrée)
    pub kind: String,
    pub bbox: [f64; 4],
    pub ignition: (f64, f64),
    /// minute 0 = cette heure UTC (heures depuis l'epoch)
    pub origin_h: i64,
    pub hours: usize,
    pub weather_start: String,
    pub weather_end: String,
    pub calibrated: bool,
    /// suffixe des fichiers de cache (vide pour Fontainebleau : conserve les caches existants)
    pub suffix: String,
    pub events: Vec<Event>,
    pub references: Vec<Reference>,
    pub evacuated: Vec<String>,
    pub main_id: String,
    pub both_ids: Vec<String>,
    pub fix_id: Option<String>,
}

/// Emprise de la France métropolitaine couverte par BD Forêt / BD CARTO (grossière)
pub const FRANCE_BBOX: [f64; 4] = [-5.4, 9.8, 41.2, 51.3];
const HALF_KM: f64 = 20.0;
const BEFORE_H: i64 = 6;
const AFTER_H: i64 = 72;

impl Region {
    pub fn fontainebleau() -> Region {
        Region {
            id: "fontainebleau".into(), name: "Fontainebleau : cas d'étude de juillet 2026".into(), kind: "case".into(),
            bbox: ctx::DOMAIN, ignition: ctx::A6, origin_h: ctx::origin_h(), hours: ctx::WINDOW_HOURS,
            weather_start: ctx::SEASON_START.into(), weather_end: ctx::SEASON_END.into(), calibrated: true, suffix: String::new(),
            events: ctx::events(), references: ctx::references(), evacuated: ctx::evacuated(),
            main_id: "a6".into(), both_ids: vec!["a6".into(), "faisanderie".into()], fix_id: Some("fixation".into()),
        }
    }

    /// Zone de 40 km autour d'un point cliqué, départ de feu à `t_ign_h` (heure UTC). Météo : ERA5 puis prévisions si besoin.
    pub fn free(lon: f64, lat: f64, t_ign_h: i64) -> Result<Region> {
        if !(FRANCE_BBOX[0]..=FRANCE_BBOX[1]).contains(&lon) || !(FRANCE_BBOX[2]..=FRANCE_BBOX[3]).contains(&lat) {
            return Err(anyhow!("point hors de la France métropolitaine (BD Forêt et BD CARTO ne couvrent que la métropole)"));
        }
        let (lon_c, lat_c) = ((lon * 10.0).round() / 10.0, (lat * 10.0).round() / 10.0);   // centre arrondi : les caches se partagent entre clics voisins
        let dlat = HALF_KM / 111.32;
        let dlon = HALF_KM / (111.32 * lat_c.to_radians().cos());
        let origin = t_ign_h - BEFORE_H;
        let horizon_limit = now_hour_utc() + 15 * 24;        // les prévisions Open-Meteo vont jusqu'à 16 jours
        let hours = ((BEFORE_H + AFTER_H).min(horizon_limit - origin)) as i64;
        if hours < 12 { return Err(anyhow!("l'heure demandée est trop loin dans le futur (prévisions limitées à 15 jours)")); }
        let year = &date_string(t_ign_h)[..4];
        let id = format!("z{}_{}", (lon_c * 10.0).round() as i32, (lat_c * 10.0).round() as i32);
        let ev = Event {
            id: "ignition".into(), kind: "main".into(), t_min: (BEFORE_H * 60) as f64, local: fmt_hour(t_ign_h), uncertain_time: false,
            lon: Some(lon), lat: Some(lat), label: "Départ de feu : point choisi".into(),
            note: "Point et heure choisis par l'utilisateur. Simulation non calibrée : aucun fait observé sur cette zone.".into(), area_ha: None,
        };
        Ok(Region {
            name: format!("Zone libre ({lat:.2}°N, {lon:.2}°E)"), kind: "free".into(), id: id.clone(), suffix: format!("_{id}"),
            bbox: [lon_c - dlon, lon_c + dlon, lat_c - dlat, lat_c + dlat], ignition: (lon, lat), origin_h: origin, hours: hours as usize,
            weather_start: format!("{year}-01-01"), weather_end: date_string(origin + hours),
            calibrated: false, events: vec![ev], references: vec![], evacuated: vec![],
            main_id: "ignition".into(), both_ids: vec!["ignition".into()], fix_id: None,
        })
    }

    pub fn fname(&self, base: &str, ext: &str) -> String { format!("{base}{}.{ext}", self.suffix) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn free_region_geometry_and_limits() {
        let now = now_hour_utc();
        let r = Region::free(2.6, 48.4, now).unwrap();
        assert!(r.bbox[0] < 2.6 && 2.6 < r.bbox[1] && r.bbox[2] < 48.4 && 48.4 < r.bbox[3]);
        assert_eq!(r.origin_h, now - 6);
        assert_eq!(r.events[0].t_min, 360.0);
        assert!(!r.calibrated && r.hours >= 12 && r.hours <= 78);
        assert!(Region::free(-61.5, 16.2, now).is_err(), "outre-mer refusé");
        assert!(Region::free(2.6, 48.4, now + 24 * 40).is_err(), "trop loin dans le futur");
        let past = Region::free(2.6, 48.4, firewatch_core::time::parse_hour("2026-07-12T16:00").unwrap()).unwrap();
        assert_eq!(past.weather_start, "2026-01-01");
        assert_eq!(past.hours, 78);
        assert_eq!(Region::free(2.61, 48.41, now).unwrap().id, r.id, "clics voisins : même cache");
    }
    #[test]
    fn case_region_keeps_legacy_cache_names() {
        let f = Region::fontainebleau();
        assert_eq!(f.fname("fuel_polys_v2", "json"), "fuel_polys_v2.json");
        assert!(f.calibrated && f.fix_id.is_some());
    }
}
