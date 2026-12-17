//! Carte nationale du danger d'incendie (FWI du jour et des 7 jours suivants) à partir d'ERA5 + prévisions Open-Meteo.
//! Une grille grossière de nœuds (1° ou 0,5°) porte une série météo complète depuis le début de la saison, ce qui permet de
//! calculer le FWI canadien (DMC et DC s'accumulent sur des mois) ; le résultat est interpolé sur une grille fine de 0,1° masquée par
//! les départements. Les caches sont incrémentaux : l'archive ERA5 n'est téléchargée qu'une fois, puis complétée de quelques jours.
use crate::cache::Cache;
use crate::geojson_util::slim;
use crate::service::{Progress, ProgressFn};
use crate::sources;
use anyhow::{anyhow, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use firewatch_core::fwi;
use firewatch_core::raster::{polys_from_geojson, Poly};
use firewatch_core::time::{add_days, date_string, now_hour_utc, parse_hour};
use firewatch_core::weather::{compute_season, DailyRow, Hourly};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const FRANCE: [f64; 4] = [-5.5, 10.0, 41.0, 51.5];
/// grille fine d'affichage : 0,1° (≈ 8-11 km)
const FINE: f64 = 0.1;
const FINE_LON0: f64 = -5.2;
const FINE_LAT1: f64 = 51.3;
const FINE_NX: usize = 150;
const FINE_NY: usize = 102;

#[derive(Serialize, Clone)]
pub struct GridInfo { pub lon_min: f64, pub lon_max: f64, pub lat_min: f64, pub lat_max: f64, pub nx: usize, pub ny: usize }

#[derive(Serialize)]
pub struct NationalPayload {
    pub grid: GridInfo, pub days: Vec<String>, pub today_idx: i32, pub center_idx: i32, pub season_first: String, pub season_last: String,
    /// un raster par jour : FWI × 2,5 (0-250) ; 255 = hors de France
    pub fwi_b64: Vec<String>,
    /// part de la surface par classe de danger EFFIS (0-5) et FWI maximal, par jour
    pub class_share: Vec<[f32; 6]>, pub max_fwi: Vec<f32>,
    pub departements: Value, pub nodes: usize, pub res_deg: f64, pub updated_utc: String, pub partial: Option<String>, pub note: String,
}

#[derive(Serialize)]
pub struct CellSeries { pub node_lon: f64, pub node_lat: f64, pub dist_km: f64, pub days: Vec<String>, pub rows: Vec<DailyRow> }

struct Node { lon: f64, lat: f64, rows: Vec<DailyRow> }

pub struct National {
    nodes: Vec<Node>, today: String, first: String, last: String, mask: Vec<bool>, dept: Value, res: f64, updated: String, partial: Option<String>,
}

fn inside(polys: &[(Poly, ())], x: f64, y: f64) -> bool {
    let mut n = 0;
    for (p, _) in polys {
        if x < p.bbox[0] || x > p.bbox[2] || y < p.bbox[1] || y > p.bbox[3] { continue; }
        let mut cross = 0;
        for ring in &p.rings {
            let k = ring.len();
            for i in 0..k {
                let (a, b) = (ring[i], ring[(i + 1) % k]);
                if (a[1] <= y) != (b[1] <= y) && x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) { cross += 1; }
            }
        }
        if cross % 2 == 1 { n += 1; }
    }
    n % 2 == 1
}

fn fine_center(col: usize, row: usize) -> (f64, f64) { (FINE_LON0 + (col as f64 + 0.5) * FINE, FINE_LAT1 - (row as f64 + 0.5) * FINE) }

#[derive(Serialize, Deserialize)]
struct ArchMeta { start: String, end: String, coords: Vec<[f64; 2]>, hours: usize }

fn hourly_from_value(v: &Value) -> Result<Hourly> { Hourly::from_open_meteo(v).map_err(|e| anyhow!(e)) }

fn pack(series: &[Hourly]) -> Vec<u8> {
    let mut out = Vec::new();
    for h in series { for v in [&h.temp, &h.rh, &h.wind_ms, &h.wind_dir, &h.precip] { for x in v.iter() { out.extend_from_slice(&(*x as f32).to_le_bytes()); } } }
    out
}
fn unpack(bytes: &[u8], start_h: i64, n: usize, hours: usize) -> Option<Vec<Hourly>> {
    if bytes.len() != n * 5 * hours * 4 { return None; }
    let f = |i: usize| -> f64 { f32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]) as f64 };
    Some((0..n).map(|k| {
        let col = |var: usize| -> Vec<f64> { (0..hours).map(|t| f(((k * 5 + var) * hours) + t)).collect() };
        Hourly { start_h, temp: col(0), rh: col(1), wind_ms: col(2), wind_dir: col(3), precip: col(4) }
    }).collect())
}

/// début de saison : 1er mars (début habituel de la saison des feux), ou 1er janvier avant la mi-mars
fn season_start(today: &str) -> String {
    let (y, m) = (&today[..4], &today[5..7]);
    if m == "01" || m == "02" || (m == "03" && &today[8..10] < "15") { format!("{y}-01-01") } else { format!("{y}-03-01") }
}

impl National {
    pub async fn load(cache: &Cache, progress: ProgressFn, res: f64) -> Result<National> {
        let c = sources::client()?;
        let say = |pct: f32, msg: &str| progress(Progress { step: "national".into(), pct, msg: msg.into() });
        say(1.0, "Départements (BD CARTO)…");
        // 1. départements : masque de la France et contours
        let dept = match cache.read("departements_v1.json").and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
            Some(v) => v,
            None => {
                let raw = sources::wfs(&c, "BDCARTO_V5:departement", &format!("BBOX(geometrie,{},{},{},{},'EPSG:4326')", FRANCE[0], FRANCE[2], FRANCE[1], FRANCE[3])).await?;
                let v = slim(&raw, &[("nom_officiel", "name"), ("code_insee", "code")], 0.01);
                cache.write("departements_v1.json", &serde_json::to_vec(&v)?)?;
                v
            }
        };
        let polys: Vec<(Poly, ())> = polys_from_geojson(&dept, |_| Some(()));
        if polys.is_empty() { return Err(anyhow!("aucun département reçu")); }
        let mask: Vec<bool> = (0..FINE_NX * FINE_NY).map(|i| { let (lo, la) = fine_center(i % FINE_NX, i / FINE_NX); inside(&polys, lo, la) }).collect();

        // 2. nœuds : points de la grille grossière à moins d'une maille d'une cellule de France
        let mut nodes_xy: Vec<(f64, f64)> = Vec::new();
        let (nlon, nlat) = (((FRANCE[1] - FRANCE[0]) / res).ceil() as i32, ((FRANCE[3] - FRANCE[2]) / res).ceil() as i32);
        for j in 0..nlat { for i in 0..nlon {
            let (lo, la) = (((FRANCE[0] + i as f64 * res) * 1000.0).round() / 1000.0, ((FRANCE[2] + j as f64 * res) * 1000.0).round() / 1000.0);
            let near = (0..FINE_NX * FINE_NY).any(|k| mask[k] && { let (x, y) = fine_center(k % FINE_NX, k / FINE_NX); (x - lo).abs() <= res && (y - la).abs() <= res });
            if near { nodes_xy.push((lo, la)); }
        } }

        // 3. météo : archive ERA5 (cache incrémental) puis prévisions
        let today = date_string(now_hour_utc());
        let arch_last = add_days(&today, -6).unwrap();
        let start = season_start(&today);
        let start_h = parse_hour(&format!("{start}T00:00")).unwrap();
        let per_node_weight = (((parse_hour(&format!("{arch_last}T00:00")).unwrap() - start_h) / 24 + 1) as f64 / 14.0).ceil().max(1.0);
        let batch = ((500.0 / per_node_weight).floor() as usize).clamp(1, 60);
        let batches: Vec<&[(f64, f64)]> = nodes_xy.chunks(batch).collect();
        let nb = batches.len();
        let mut nodes: Vec<Node> = Vec::new();
        let mut failures: Vec<String> = Vec::new();
        let waiter = |m: &str| progress(Progress { step: "national".into(), pct: -1.0, msg: m.into() });
        let mut last_heavy = std::time::Instant::now() - std::time::Duration::from_secs(120);
        for (bi, b) in batches.iter().enumerate() {
            let pct = 5.0 + 90.0 * bi as f32 / nb as f32;
            let (lats, lons): (Vec<f64>, Vec<f64>) = (b.iter().map(|p| p.1).collect(), b.iter().map(|p| p.0).collect());
            let tag = format!("{}_{}_{}", (res * 100.0) as i32, &start[..4], bi);
            let (bin_name, meta_name) = (format!("nat_arch_{tag}.bin"), format!("nat_arch_{tag}.json"));
            let coords: Vec<[f64; 2]> = b.iter().map(|p| [p.1, p.0]).collect();
            let result: Result<Vec<Hourly>> = async {
                // cache existant : même jeu de points, même début, fin récente (≤ 40 jours de retard)
                let cached = cache.read(&meta_name).and_then(|m| serde_json::from_slice::<ArchMeta>(&m).ok())
                    .filter(|m| m.start == start && m.coords == coords && cache.read(&bin_name).is_some())
                    .and_then(|m| { let bytes = cache.read(&bin_name)?; unpack(&bytes, start_h, coords.len(), m.hours).map(|s| (m, s)) });
                let arch: Vec<Hourly> = match cached {
                    Some((m, s)) if m.end == arch_last => s,
                    Some((m, mut s)) if (parse_hour(&format!("{arch_last}T00:00")).unwrap() - parse_hour(&format!("{}T00:00", m.end)).unwrap()) / 24 <= 40 => {
                        let from = add_days(&m.end, 1).unwrap();
                        say(pct, &format!("lot {}/{} : complément ERA5 du {from} au {arch_last}", bi + 1, nb));
                        let add = sources::era5_batch(&c, &lats, &lons, &from, &arch_last, &waiter).await?;
                        for (h, v) in s.iter_mut().zip(add.iter()) { let n = hourly_from_value(v)?; h.temp.extend(n.temp); h.rh.extend(n.rh); h.wind_ms.extend(n.wind_ms); h.wind_dir.extend(n.wind_dir); h.precip.extend(n.precip); }
                        let hours = s[0].len();
                        cache.write(&bin_name, &pack(&s))?; cache.write(&meta_name, &serde_json::to_vec(&ArchMeta { start: start.clone(), end: arch_last.clone(), coords: coords.clone(), hours })?)?;
                        s
                    }
                    _ => {
                        let wait = 60u64.saturating_sub(last_heavy.elapsed().as_secs());
                        if wait > 0 && bi > 0 { say(pct, &format!("lot {}/{} : pause de {wait} s (limite d'appels Open-Meteo)", bi + 1, nb)); tokio::time::sleep(std::time::Duration::from_secs(wait)).await; }
                        say(pct, &format!("lot {}/{} : archive ERA5 du {start} au {arch_last} ({} points)", bi + 1, nb, lats.len()));
                        last_heavy = std::time::Instant::now();
                        let vs = sources::era5_batch(&c, &lats, &lons, &start, &arch_last, &waiter).await?;
                        let s: Vec<Hourly> = vs.iter().map(hourly_from_value).collect::<Result<_>>()?;
                        let hours = s[0].len();
                        cache.write(&bin_name, &pack(&s))?; cache.write(&meta_name, &serde_json::to_vec(&ArchMeta { start: start.clone(), end: arch_last.clone(), coords: coords.clone(), hours })?)?;
                        s
                    }
                };
                let fvs = sources::forecast_batch(&c, &lats, &lons, 8, 8, &waiter).await?;
                arch.iter().zip(fvs.iter()).map(|(a, f)| { let fh = hourly_from_value(f)?; Hourly::splice(a, &fh).map_err(|e| anyhow!(e)) }).collect()
            }.await;
            match result {
                Ok(series) => {
                    for (k, h) in series.iter().enumerate() {
                        let season = compute_season(h);
                        nodes.push(Node { lon: b[k].0, lat: b[k].1, rows: season.daily });
                    }
                }
                Err(e) => { let m = format!("lot {} : {e:#}", bi + 1); progress(Progress { step: "national".into(), pct: -1.0, msg: m.clone() }); failures.push(m); }
            }
        }
        if nodes.is_empty() { return Err(anyhow!("aucune donnée météo reçue : {}", failures.join(" ; "))); }
        let first = nodes.iter().filter_map(|n| n.rows.first().map(|r| r.date.clone())).min().unwrap_or_else(|| today.clone());
        let last = nodes.iter().filter_map(|n| n.rows.last().map(|r| r.date.clone())).min().unwrap_or_else(|| today.clone());
        let nat = National { nodes, today, first, last, mask, dept, res, updated: fmt_now(), partial: if failures.is_empty() { None } else { Some(failures.join(" ; ")) } };
        say(100.0, "Carte nationale prête");
        Ok(nat)
    }

    fn row_for<'a>(node: &'a Node, date: &str) -> Option<&'a DailyRow> { node.rows.iter().find(|r| r.date == date) }

    /// Fenêtre de 14 jours (6 avant, 7 après) autour de `center`, limitée aux dates calculées.
    fn window(&self, center: &str) -> Vec<String> {
        (-6..=7).filter_map(|d| add_days(center, d)).filter(|d| d.as_str() >= self.first.as_str() && d.as_str() <= self.last.as_str()).collect()
    }

    pub fn payload(&self) -> NationalPayload { self.payload_at(&self.today) }

    /// Cartes des 14 jours autour de `center` (« AAAA-MM-JJ ») : n'importe quel jour de la saison déjà en cache, jusqu'aux prévisions.
    pub fn payload_at(&self, center: &str) -> NationalPayload {
        let days = self.window(center);
        let radius = self.res * 1.6;
        let mut rasters = Vec::new(); let mut shares = Vec::new(); let mut maxes = Vec::new();
        for d in &days {
            let vals: Vec<(f64, f64, f64)> = self.nodes.iter().filter_map(|n| Self::row_for(n, d).map(|r| (n.lon, n.lat, r.fwi))).collect();
            let mut raster = vec![255u8; FINE_NX * FINE_NY];
            let (mut cnt, mut total, mut mx) = ([0usize; 6], 0usize, 0.0f64);
            for k in 0..FINE_NX * FINE_NY {
                if !self.mask[k] || vals.is_empty() { continue; }
                let (x, y) = fine_center(k % FINE_NX, k / FINE_NX);
                let v = idw(&vals, x, y, radius);
                raster[k] = (v * 2.5).round().clamp(0.0, 250.0) as u8;
                cnt[fwi::danger_class(v) as usize] += 1; total += 1; mx = mx.max(v);
            }
            shares.push(std::array::from_fn(|c| if total > 0 { cnt[c] as f32 / total as f32 } else { 0.0 }));
            maxes.push(mx as f32);
            rasters.push(B64.encode(raster));
        }
        NationalPayload {
            grid: GridInfo { lon_min: FINE_LON0, lon_max: FINE_LON0 + FINE_NX as f64 * FINE, lat_min: FINE_LAT1 - FINE_NY as f64 * FINE, lat_max: FINE_LAT1, nx: FINE_NX, ny: FINE_NY },
            today_idx: days.iter().position(|d| d == &self.today).map(|i| i as i32).unwrap_or(-1), center_idx: days.iter().position(|d| d == center).map(|i| i as i32).unwrap_or(0),
            season_first: self.first.clone(), season_last: self.last.clone(), days, fwi_b64: rasters, class_share: shares, max_fwi: maxes, departements: self.dept.clone(),
            nodes: self.nodes.len(), res_deg: self.res, updated_utc: self.updated.clone(), partial: self.partial.clone(),
            note: "FWI canadien calculé à midi solaire (11 h UTC) à partir d'ERA5 (jusqu'à J-6) puis des prévisions Open-Meteo ; interpolé entre les nœuds de la grille.".into(),
        }
    }

    /// Série journalière du nœud le plus proche (météo et indices FWI).
    pub fn cell_series(&self, lon: f64, lat: f64, center: &str) -> Option<CellSeries> {
        let n = self.nodes.iter().min_by(|a, b| {
            let da = (a.lon - lon).powi(2) + ((a.lat - lat) * 1.5).powi(2); let db = (b.lon - lon).powi(2) + ((b.lat - lat) * 1.5).powi(2);
            da.partial_cmp(&db).unwrap()
        })?;
        let rows: Vec<DailyRow> = self.window(center).iter().filter_map(|d| Self::row_for(n, d).cloned()).collect();
        Some(CellSeries { node_lon: n.lon, node_lat: n.lat, dist_km: firewatch_core::geo::dist_m(lon, lat, n.lon, n.lat) / 1000.0, days: rows.iter().map(|r| r.date.clone()).collect(), rows })
    }
}

/// Interpolation par distance inverse (puissance 2) ; à défaut de voisin dans le rayon, les 3 plus proches.
pub fn idw(vals: &[(f64, f64, f64)], x: f64, y: f64, radius: f64) -> f64 {
    let d2 = |v: &(f64, f64, f64)| (v.0 - x).powi(2) + (v.1 - y).powi(2);
    let mut near: Vec<(f64, f64)> = vals.iter().map(|v| (d2(v), v.2)).filter(|(d, _)| *d <= radius * radius).collect();
    if near.is_empty() { let mut all: Vec<(f64, f64)> = vals.iter().map(|v| (d2(v), v.2)).collect(); all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap()); near = all.into_iter().take(3).collect(); }
    if let Some(e) = near.iter().find(|(d, _)| *d < 1e-12) { return e.1; }
    let (mut num, mut den) = (0.0, 0.0);
    for (d, v) in near { num += v / d; den += 1.0 / d; }
    num / den
}

fn fmt_now() -> String { firewatch_core::time::fmt_hour(now_hour_utc()) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idw_basic() {
        let v = [(0.0, 0.0, 10.0), (1.0, 0.0, 30.0)];
        assert!((idw(&v, 0.0, 0.0, 2.0) - 10.0).abs() < 1e-9);
        assert!((idw(&v, 0.5, 0.0, 2.0) - 20.0).abs() < 1e-9);
        let far = idw(&v, 5.0, 0.0, 0.5);
        assert!(far > 20.0 && far < 30.0, "hors rayon : voisins les plus proches, pondérés : {far}");
    }
    #[test]
    fn season_start_rules() {
        assert_eq!(season_start("2026-12-16"), "2026-03-01");
        assert_eq!(season_start("2026-02-10"), "2026-01-01");
        assert_eq!(season_start("2026-03-10"), "2026-01-01");
        assert_eq!(season_start("2026-03-20"), "2026-03-01");
    }
    #[test]
    fn pack_unpack_roundtrip() {
        let h = Hourly { start_h: 100, temp: vec![1.0, 2.0], rh: vec![50.0, 60.0], wind_ms: vec![3.0, 4.0], wind_dir: vec![90.0, 100.0], precip: vec![0.0, 0.5] };
        let b = pack(&[h.clone(), h.clone()]);
        let u = unpack(&b, 100, 2, 2).unwrap();
        assert_eq!(u[1].rh, vec![50.0, 60.0]);
        assert!(unpack(&b, 100, 2, 3).is_none());
    }
    #[test]
    fn point_in_polygon_with_hole() {
        let outer = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let hole = vec![[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0]];
        let p = vec![(Poly::new(vec![outer, hole]), ())];
        assert!(inside(&p, 2.0, 2.0) && !inside(&p, 5.0, 5.0) && !inside(&p, 11.0, 5.0));
    }
}
