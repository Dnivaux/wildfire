//! Service de haut niveau : charge et met en cache les données, puis expose simulation, calibration et ensembles.
use crate::cache::Cache;
use crate::context as ctx;
use crate::geojson_util::{rdp, slim};
use crate::model::*;
use crate::region::Region;
use crate::sources;
use crate::spectral::{self, Spectral, SpectralPayload, SpectralValidation};
use anyhow::{anyhow, Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use firewatch_core::fuel;
use firewatch_core::fwi;
use firewatch_core::rng::Rng;
use firewatch_core::raster::{polys_from_geojson, rasterize, resample_bilinear, Domain, Poly};
use firewatch_core::spread::{self as sp, Calibration, EnsConfig, Forcing, Grid, HourForcing, IgnSpec, Params, Seed, Tables, NEVER};
use firewatch_core::time::{add_days, date_string, now_hour_utc};
use firewatch_core::weather::{compute_season, Hourly, Season};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Serialize)]
pub struct Progress { pub step: String, pub pct: f32, pub msg: String }
pub type ProgressFn = Arc<dyn Fn(Progress) + Send + Sync>;

struct CommuneMeta { id: u16, name: String, population: i64 }

pub struct Service {
    pub cache: Cache,
    pub region: Region,
    season: Season,
    forcing: Forcing,
    weather: Hourly,
    fuel_polys: Vec<(Poly, u8)>,
    commune_polys: Vec<(Poly, u16)>,
    communes: Vec<CommuneMeta>,
    dem: Option<(Domain, Vec<f32>)>,
    refs: Vec<Reference>,
    events: Vec<Event>,
    grids: Mutex<HashMap<u32, Arc<Grid>>>,
    init: Arc<InitPayload>,
}

fn bbox_cql(col: &str, b: [f64; 4]) -> String {
    format!("BBOX({col},{},{},{},{},'EPSG:4326')", b[0], b[2], b[1], b[3])
}

async fn cached_json<F>(cache: &Cache, name: &str, fetch: F) -> Result<Value>
where F: std::future::Future<Output = Result<Value>> {
    if let Some(b) = cache.read(name) { if let Ok(v) = serde_json::from_slice(&b) { return Ok(v); } }
    let v = fetch.await?;
    cache.write(name, &serde_json::to_vec(&v)?)?;
    Ok(v)
}

/// Météo horaire (UTC) au point d'allumage : ERA5 (4 nœuds interpolés) jusqu'au dernier jour disponible, puis prévisions Open-Meteo
/// si la fenêtre demandée va plus loin (ERA5 a ~5 jours de retard).
async fn load_weather(c: &reqwest::Client, cache: &Cache, region: &Region) -> Result<Hourly> {
    let (lon, lat) = region.ignition;
    let today = date_string(now_hour_utc());
    let archive_last = add_days(&today, -6).ok_or_else(|| anyhow!("date système illisible"))?;
    let end_arch = if region.weather_end.as_str() <= archive_last.as_str() { region.weather_end.clone() } else { archive_last.clone() };
    let (start, end_a) = (region.weather_start.clone(), end_arch.clone());
    let (la0, lo0) = ((lat / 0.25).floor() * 0.25, (lon / 0.25).floor() * 0.25);
    let (tl, tn) = ((lat - la0) / 0.25, (lon - lo0) / 0.25);
    let nodes = [(la0, lo0, (1.0 - tl) * (1.0 - tn)), (la0, lo0 + 0.25, (1.0 - tl) * tn), (la0 + 0.25, lo0, tl * (1.0 - tn)), (la0 + 0.25, lo0 + 0.25, tl * tn)];
    let futs = nodes.iter().map(|&(la, lo, _)| { let (start, end_a) = (start.clone(), end_a.clone()); async move {
        let name = format!("era5_{la:.2}_{lo:.2}_{start}_{end_a}.json");
        let v = cached_json(cache, &name, sources::era5_node(c, la, lo, &start, &end_a)).await?;
        Hourly::from_open_meteo(&v).map_err(|e| anyhow!(e))
    } });
    let series: Vec<Hourly> = futures::future::try_join_all(futs).await?;
    let parts: Vec<(f64, &Hourly)> = nodes.iter().zip(series.iter()).map(|(n, s)| (n.2, s)).collect();
    let archive = Hourly::blend(&parts).map_err(|e| anyhow!(e))?;
    if region.weather_end.as_str() <= end_arch.as_str() { return Ok(archive); }
    // prévisions : du lendemain du dernier jour d'archive jusqu'à la fin de la fenêtre
    let days_ago = |d: &str| -> i64 { (firewatch_core::time::parse_hour(&format!("{today}T00:00")).unwrap() - firewatch_core::time::parse_hour(&format!("{d}T00:00")).unwrap()) / 24 };
    let past_days = (days_ago(&end_arch) + 1).clamp(1, 92) as u32;
    let forecast_days = ((firewatch_core::time::parse_hour(&format!("{}T00:00", region.weather_end)).unwrap() - firewatch_core::time::parse_hour(&format!("{today}T00:00")).unwrap()) / 24 + 1).clamp(1, 16) as u32;
    let v = sources::forecast_point(c, lat, lon, past_days, forecast_days).await?;
    let fc = Hourly::from_open_meteo(&v).map_err(|e| anyhow!(e))?;
    Hourly::splice(&archive, &fc).map_err(|e| anyhow!(e))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct FuelItem { c: u8, r: Vec<Vec<[f64; 2]>> }

async fn load_fuel(c: &reqwest::Client, cache: &Cache, region: &Region) -> Result<Vec<(Poly, u8)>> {
    let name = region.fname("fuel_polys_v2", "json");
    if let Some(b) = cache.read(&name) {
        if let Ok(items) = serde_json::from_slice::<Vec<FuelItem>>(&b) {
            return Ok(items.into_iter().map(|i| (Poly::new(i.r), i.c)).collect());
        }
    }
    let (q_carto, q_forest) = (bbox_cql("geometrie", region.bbox), bbox_cql("geom", region.bbox));
    let (carto, forest) = tokio::try_join!(
        sources::wfs(c, "BDCARTO_V5:occupation_du_sol", &q_carto),
        sources::wfs(c, "LANDCOVER.FORESTINVENTORY.V2:formation_vegetale", &q_forest),
    )?;
    let mut items: Vec<(Poly, u8)> = polys_from_geojson(&carto, |p| fuel::from_bdcarto(p["nature"].as_str()?));
    items.extend(polys_from_geojson(&forest, |p| Some(fuel::from_bdforet(p["tfv"].as_str().unwrap_or(""), p["essence"].as_str().unwrap_or("")))));
    let simplified: Vec<FuelItem> = items.iter().map(|(p, c)| FuelItem { c: *c, r: p.rings.iter().map(|r| {
        let mut s = rdp(r, 0.00003);
        if s.len() < 4 { s = r.clone(); }
        s.iter().map(|q| [(q[0] * 1e6).round() / 1e6, (q[1] * 1e6).round() / 1e6]).collect()
    }).collect() }).collect();
    cache.write(&name, &serde_json::to_vec(&simplified)?)?;
    Ok(simplified.into_iter().map(|i| (Poly::new(i.r), i.c)).collect())
}

async fn load_communes(c: &reqwest::Client, cache: &Cache, region: &Region) -> Result<Value> {
    cached_json(cache, &region.fname("communes_v1", "json"), async {
        let raw = sources::wfs(c, "BDCARTO_V5:commune", &bbox_cql("geometrie", region.bbox)).await?;
        let mut fc = slim(&raw, &[("nom_officiel", "name"), ("population", "population"), ("code_insee", "insee")], 0.00008);
        if let Some(fs) = fc["features"].as_array_mut() {
            for (i, f) in fs.iter_mut().enumerate() { f["properties"]["id"] = json!(i + 1); }
        }
        Ok(fc)
    }).await
}

async fn load_roads(c: &reqwest::Client, cache: &Cache, region: &Region) -> Result<Value> {
    cached_json(cache, &region.fname("roads_v1", "json"), async {
        let raw = sources::wfs(c, "BDCARTO_V5:troncon_de_route", &format!("importance IN ('1','2') AND {}", bbox_cql("geometrie", region.bbox))).await?;
        Ok(slim(&raw, &[("cpx_numero", "num"), ("nature", "nature")], 0.00005))
    }).await
}

fn parse_direction(s: &str) -> Option<f64> {
    let t = s.trim().to_uppercase();
    const C: [(&str, f64); 16] = [("N", 0.0), ("NNE", 22.5), ("NE", 45.0), ("ENE", 67.5), ("E", 90.0), ("ESE", 112.5), ("SE", 135.0), ("SSE", 157.5),
        ("S", 180.0), ("SSW", 202.5), ("SW", 225.0), ("WSW", 247.5), ("W", 270.0), ("WNW", 292.5), ("NW", 315.0), ("NNW", 337.5)];
    if let Some((_, d)) = C.iter().find(|(k, _)| *k == t) { return Some(*d); }
    let num: String = t.chars().take_while(|ch| ch.is_ascii_digit() || *ch == '.').collect();
    num.parse::<f64>().ok().filter(|d| (0.0..=360.0).contains(d)).map(|d| d % 360.0)
}

async fn load_cameras(c: &reqwest::Client, cache: &Cache, region: &Region) -> Result<Vec<Camera>> {
    // Fontainebleau : ancien cache (emprise seule) ; ailleurs : liste nationale filtrée par l'emprise de la zone
    let national = !region.suffix.is_empty();
    let name = if national { "cameras_fr_v1.json" } else { "cameras_v1.json" };
    let b = region.bbox;
    let inside = |x: f64, y: f64| x >= b[0] && x <= b[1] && y >= b[2] && y <= b[3];
    if let Some(bytes) = cache.read(name) {
        if let Ok(v) = serde_json::from_slice::<Vec<CameraCache>>(&bytes) { return Ok(v.into_iter().filter(|c| inside(c.lon, c.lat)).map(Into::into).collect()); }
    }
    let raw = sources::cameras_raw(c).await?;
    let v: Value = serde_json::from_slice(&raw).context("GeoJSON des caméras illisible")?;
    let keep = if national { FRANCE_BBOX_CAMS } else { b };
    let mut out = Vec::new();
    for f in v["features"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        let (Some(x), Some(y)) = (f["geometry"]["coordinates"][0].as_f64(), f["geometry"]["coordinates"][1].as_f64()) else { continue };
        if x < keep[0] || x > keep[1] || y < keep[2] || y > keep[3] { continue; }
        let t = &f["properties"]["tags"];
        let s = |k: &str| t.get(k).and_then(|v| v.as_str()).map(|s| s.to_string());
        out.push(CameraCache { id: f["properties"]["id"].as_i64().unwrap_or(0), lon: x, lat: y, surveillance: s("surveillance"), kind: s("camera:type"),
            mount: s("camera:mount"), direction: s("camera:direction").and_then(|d| parse_direction(&d)) });
    }
    cache.write(name, &serde_json::to_vec(&out)?)?;
    Ok(out.into_iter().filter(|c| inside(c.lon, c.lat)).map(Into::into).collect())
}
const FRANCE_BBOX_CAMS: [f64; 4] = [-5.5, 10.0, 41.0, 51.5];

#[derive(serde::Serialize, serde::Deserialize)]
struct CameraCache { id: i64, lon: f64, lat: f64, surveillance: Option<String>, kind: Option<String>, mount: Option<String>, direction: Option<f64> }
impl From<CameraCache> for Camera {
    fn from(c: CameraCache) -> Camera { Camera { id: c.id, lon: c.lon, lat: c.lat, surveillance: c.surveillance, kind: c.kind, mount: c.mount, direction: c.direction } }
}

async fn load_dem(c: &reqwest::Client, cache: &Cache, region: &Region) -> Result<(Domain, Vec<f32>)> {
    let b = region.bbox;
    let d = Domain::new(b[0], b[1], b[2], b[3], 200.0);
    let name = region.fname("dem_200m_v1", "f32");
    if let Some(bytes) = cache.read(&name) {
        if bytes.len() == d.len() * 4 {
            return Ok((d, bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()));
        }
    }
    let z = sources::dem(c, &d).await?;
    cache.write(&name, &z.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok((d, z))
}

/// Ombrage du relief (Horn), 0-255, soleil au nord-ouest à 45°.
fn hillshade(z: &[f32], d: &Domain) -> Vec<u8> {
    let (nx, ny) = (d.nx, d.ny);
    let (az, alt) = (315f64.to_radians(), 45f64.to_radians());
    let mut out = vec![200u8; z.len()];
    for r in 1..ny - 1 { for c in 1..nx - 1 {
        let g = |dc: i32, dr: i32| z[((r as i32 + dr) as usize) * nx + (c as i32 + dc) as usize] as f64;
        let dzdx = ((g(1, -1) + 2.0 * g(1, 0) + g(1, 1)) - (g(-1, -1) + 2.0 * g(-1, 0) + g(-1, 1))) / (8.0 * d.cell_m);
        let dzdy = ((g(-1, 1) + 2.0 * g(0, 1) + g(1, 1)) - (g(-1, -1) + 2.0 * g(0, -1) + g(1, -1))) / (8.0 * d.cell_m);
        let slope = (3.0 * (dzdx * dzdx + dzdy * dzdy).sqrt()).atan(); // exagération verticale ×3
        let aspect = dzdy.atan2(-dzdx);
        let v = (alt.sin() * slope.cos() + alt.cos() * slope.sin() * (az - aspect).cos()).clamp(0.0, 1.0);
        out[r * nx + c] = (v * 255.0) as u8;
    } }
    out
}

fn raster8(nx: usize, ny: usize, v: &[u8]) -> Raster8 { Raster8 { nx, ny, b64: B64.encode(v) } }
fn r1(x: f64) -> f32 { ((x * 100.0).round() / 100.0) as f32 }

impl Service {
    pub async fn load(cache_dir: impl Into<std::path::PathBuf>, progress: ProgressFn, region: Region) -> Result<Service> {
        let cache = Cache::new(cache_dir.into())?;
        let c = sources::client()?;
        let done = Arc::new(AtomicUsize::new(0));
        let total = 6.0f32;
        let report = {
            let (progress, done) = (progress.clone(), done.clone());
            move |step: &str, msg: &str| {
                let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                progress(Progress { step: step.into(), pct: n as f32 / total * 92.0, msg: msg.into() });
            }
        };
        progress(Progress { step: "start".into(), pct: 1.0, msg: "Téléchargement des données ouvertes (première fois seulement)…".into() });
        let (weather, fuel_polys, communes_fc, roads, cameras, dem) = tokio::try_join!(
            async { let r = load_weather(&c, &cache, &region).await.context("météo ERA5")?; report("era5", "ERA5 : séries horaires de la saison"); anyhow::Ok(r) },
            async { let r = load_fuel(&c, &cache, &region).await.context("combustibles (BD Forêt, BD CARTO)")?; report("fuel", "BD Forêt V2 et occupation du sol"); anyhow::Ok(r) },
            async { let r = load_communes(&c, &cache, &region).await.context("communes")?; report("communes", "BD CARTO : communes"); anyhow::Ok(r) },
            async { let r = load_roads(&c, &cache, &region).await.context("routes")?; report("roads", "BD CARTO : routes principales"); anyhow::Ok(r) },
            async { let r = load_cameras(&c, &cache, &region).await.context("caméras")?; report("cameras", "Caméras de surveillance (data.gouv.fr)"); anyhow::Ok(r) },
            async { let r = match load_dem(&c, &cache, &region).await { Ok(d) => Some(d), Err(e) => { eprintln!("MNT indisponible : {e:#}"); None } }; report("dem", "RGE ALTI : relief"); anyhow::Ok(r) },
        )?;
        progress(Progress { step: "build".into(), pct: 94.0, msg: "Indices forêt-météo, grilles, calibration…".into() });

        let season = compute_season(&weather);
        let origin = region.origin_h;
        if origin < weather.start_h { return Err(anyhow!("la série météo commence après le début de la fenêtre")); }
        let i0 = (origin - weather.start_h) as usize;
        if i0 + region.hours > weather.len() { return Err(anyhow!("la série météo ne couvre pas la fenêtre d'étude ({} h manquantes)", i0 + region.hours - weather.len())); }
        let forcing = Forcing { t0_h: origin, hours: (0..region.hours).map(|h| HourForcing {
            ffmc: season.hourly.ffmc[i0 + h], bui: season.hourly.bui[i0 + h],
            wind_kmh: (weather.wind_ms[i0 + h] * 3.6) as f32, wind_from: weather.wind_dir[i0 + h] as f32 }).collect() };

        let commune_polys = polys_from_geojson(&communes_fc, |p| Some(p["id"].as_u64()? as u16));
        let communes: Vec<CommuneMeta> = communes_fc["features"].as_array().map(|a| a.iter().map(|f| CommuneMeta {
            id: f["properties"]["id"].as_u64().unwrap_or(0) as u16,
            name: f["properties"]["name"].as_str().unwrap_or("?").to_string(),
            population: f["properties"]["population"].as_i64().or_else(|| f["properties"]["population"].as_str().and_then(|s| s.parse().ok())).unwrap_or(0),
        }).collect()).unwrap_or_default();

        let placeholder = Arc::new(InitPayload::empty());
        let mut svc = Service { cache, refs: region.references.clone(), events: region.events.clone(), region, season, forcing, weather, fuel_polys, commune_polys, communes, dem,
            grids: Mutex::new(HashMap::new()), init: placeholder };
        svc.init = Arc::new(svc.build_init(roads, communes_fc, cameras));
        progress(Progress { step: "done".into(), pct: 100.0, msg: "Prêt".into() });
        Ok(svc)
    }

    pub fn init_payload(&self) -> Arc<InitPayload> { self.init.clone() }

    /// Grille (combustibles BD Forêt, communes, relief) à la résolution demandée ; mise en cache.
    pub fn grid(&self, cell_m: f64) -> Arc<Grid> {
        let key = cell_m.round() as u32;
        if let Some(g) = self.grids.lock().unwrap().get(&key) { return g.clone(); }
        let b = self.region.bbox;
        let d = Domain::new(b[0], b[1], b[2], b[3], key as f64);
        let mut fuel = vec![8u8; d.len()];
        rasterize(&d, &self.fuel_polys, &mut fuel);
        let mut commune = vec![0u16; d.len()];
        rasterize(&d, &self.commune_polys, &mut commune);
        let elev = self.dem.as_ref().map(|(dd, z)| resample_bilinear(z, dd, &d));
        let g = Arc::new(Grid { d, fuel, elev, commune });
        self.grids.lock().unwrap().insert(key, g.clone());
        g
    }

    fn main_ignition(&self) -> IgnSpec {
        let e = self.events.iter().find(|e| e.id == self.region.main_id).unwrap();
        IgnSpec { lon: e.lon.unwrap(), lat: e.lat.unwrap(), t_min: e.t_min }
    }
    fn specs(&self, r: &SimRequest) -> Vec<IgnSpec> {
        if r.ignitions.is_empty() { vec![self.main_ignition()] } else { r.ignitions.iter().map(|i| IgnSpec { lon: i.lon, lat: i.lat, t_min: i.t_min }).collect() }
    }
    fn params_of(&self, r: &SimRequest) -> Params {
        let d = &self.init.default_params;
        let mut p = Params {
            k: r.k.unwrap_or(d.k), wind_bias_deg: r.wind_bias_deg.unwrap_or(0.0), wind_scale: r.wind_scale.unwrap_or(1.0), lb_max: r.lb_max.unwrap_or(d.lb_max),
            supp_from_min: r.supp_from_min.unwrap_or(d.supp_from_min), supp_factor: r.supp_factor.unwrap_or(d.supp_factor), fix_min: r.fix_min.unwrap_or(d.fix_min),
        };
        if r.free.unwrap_or(false) { p.supp_from_min = NEVER; p.supp_factor = 1.0; p.fix_min = NEVER; }
        p
    }
    fn cell_of(&self, r: &SimRequest) -> f64 { r.cell_m.unwrap_or(ctx::BASE_CELL_M).clamp(40.0, 250.0) }

    pub fn simulate(&self, r: &SimRequest) -> Result<SimResponse> {
        let t0 = Instant::now();
        let g = self.grid(self.cell_of(r));
        let p = self.params_of(r);
        let igns = sp::to_igns(&g, &self.specs(r));
        if igns.is_empty() { return Err(anyhow!("point d'allumage hors de la zone ou sur une surface non combustible")); }
        let t_end = (r.t_end_h.unwrap_or(168.0).clamp(1.0, self.region.hours as f64) * 60.0) as f32;
        let arr = sp::simulate(&g, &Tables::build(&self.forcing, &p), &igns, t_end);
        let hours = self.forcing.hours.len();
        let area_h: Vec<f32> = sp::area_curve(&arr, g.d.cell_ha(), hours).iter().map(|&x| x as f32).collect();
        let mut bytes = Vec::with_capacity(arr.len() * 2);
        for &t in &arr { bytes.extend_from_slice(&(if t.is_finite() { t.min(65534.0) as u16 } else { u16::MAX }).to_le_bytes()); }
        let mut first = vec![f32::INFINITY; self.communes.len() + 1];
        for (i, &t) in arr.iter().enumerate() { let id = g.commune[i] as usize; if id > 0 && t < first[id] { first[id] = t; } }
        let evac = self.region.evacuated.clone();
        let mut communes: Vec<CommuneEta> = self.communes.iter().filter(|c| first[c.id as usize].is_finite()).map(|c| CommuneEta {
            id: c.id, name: c.name.clone(), population: c.population, eta_min: first[c.id as usize], evacuated: evac.contains(&c.name) }).collect();
        communes.sort_by(|a, b| a.eta_min.partial_cmp(&b.eta_min).unwrap());
        Ok(SimResponse { nx: g.d.nx, ny: g.d.ny, cell_m: g.d.cell_m, arrival_b64: B64.encode(bytes), burned_ha: *area_h.last().unwrap_or(&0.0) as f64,
            area_h, communes, params: p, elapsed_ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    fn reference(&self, role: &str) -> &Reference { self.refs.iter().find(|r| r.role == role).expect("référence manquante") }
    fn fix_min(&self) -> f64 { self.region.fix_id.as_ref().and_then(|id| self.events.iter().find(|e| &e.id == id)).map(|e| e.t_min).unwrap_or(NEVER) }
    fn both_ignitions(&self) -> Vec<IgnSpec> {
        self.events.iter().filter(|e| self.region.both_ids.contains(&e.id) && e.lon.is_some()).map(|e| IgnSpec { lon: e.lon.unwrap(), lat: e.lat.unwrap(), t_min: e.t_min }).collect()
    }

    /// Calage en deux temps : k sur la phase de feu libre, puis facteur de lutte sur le lendemain.
    fn fit(&self, g: &Grid, base: &Params, specs: &[IgnSpec]) -> (Params, CalibSet) {
        let (r1, r2) = (self.reference("calage-1"), self.reference("calage-2"));
        let free = Params { supp_from_min: NEVER, supp_factor: 1.0, fix_min: NEVER, ..*base };
        let ck = sp::calibrate_by(g, &self.forcing, specs, r1.t_min as f32, r1.area_ha, 0.02, 40.0, |k| Params { k, ..free });
        let cs = sp::calibrate_by(g, &self.forcing, specs, r2.t_min as f32, r2.area_ha, 0.003, 1.0,
            |f| Params { k: ck.value, supp_from_min: r1.t_min, supp_factor: f, fix_min: NEVER, ..free });
        let p = Params { k: ck.value, supp_from_min: r1.t_min, supp_factor: cs.value, fix_min: self.fix_min(), ..free };
        (p, CalibSet { k: ck, supp: cs })
    }

    fn checks(&self, g: &Grid, p: &Params, main: &[IgnSpec]) -> Vec<CheckPoint> {
        let tmax = self.refs.iter().map(|x| x.t_min).fold(0.0, f64::max) as f32;
        let free = Params { supp_from_min: NEVER, supp_factor: 1.0, fix_min: NEVER, ..*p };
        let run = |pp: &Params, specs: &[IgnSpec]| sp::simulate(g, &Tables::build(&self.forcing, pp), &sp::to_igns(g, specs), tmax);
        let (main_s, main_f) = (run(p, main), run(&free, main));
        let both = self.both_ignitions();
        let (both_s, both_f) = (run(p, &both), run(&free, &both));
        self.refs.iter().map(|x| {
            let (s, f) = if x.role == "validation" { (&both_s, &both_f) } else { (&main_s, &main_f) };
            CheckPoint { id: x.id.clone(), role: x.role.clone(), label: x.label.clone(), t_min: x.t_min, target_ha: x.area_ha,
                sim_ha: sp::area_at(s, g.d.cell_ha(), x.t_min as f32), free_ha: sp::area_at(f, g.d.cell_ha(), x.t_min as f32) }
        }).collect()
    }

    pub fn calibrate(&self, r: &SimRequest) -> Result<CalibResponse> {
        let t0 = Instant::now();
        let g = self.grid(self.cell_of(r));
        let mut base = self.params_of(r);
        base.free_reset();
        let specs = vec![self.main_ignition()];
        let (params, cal) = self.fit(&g, &base, &specs);
        let checks = self.checks(&g, &params, &specs);
        Ok(CalibResponse { calibration: cal, checks, params, elapsed_ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    pub fn ensemble(&self, r: &SimRequest) -> Result<EnsResponse> {
        let t0 = Instant::now();
        let g = self.grid(self.cell_of(r));
        let p = self.params_of(r);
        let specs = self.specs(r);
        let mut cfg: EnsConfig = r.ens.unwrap_or_default();
        cfg.n = cfg.n.clamp(8, 2000);
        let t_end = (r.t_end_h.unwrap_or(168.0).clamp(1.0, self.region.hours as f64) * 60.0) as f32;
        let t_first = specs.iter().map(|s| s.t_min).fold(f64::MAX, f64::min) as f32;
        let layer_min: Vec<f32> = [3.0f32, 6.0, 9.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0].iter().map(|h| t_first + h * 60.0).filter(|&t| t <= t_end).collect();
        if layer_min.is_empty() { return Err(anyhow!("horizon trop court")); }
        let out = sp::ensemble(&g, &self.forcing, &p, &specs, &cfg, t_end, &layer_min);
        let evac = self.region.evacuated.clone();
        let mut communes: Vec<CommuneProb> = out.communes.iter().filter_map(|s| {
            let m = self.communes.iter().find(|m| m.id == s.id)?;
            Some(CommuneProb { id: s.id, name: m.name.clone(), population: m.population, p_touch: s.p_touch, eta: s.eta, evacuated: evac.contains(&m.name) })
        }).collect();
        communes.sort_by(|a, b| a.eta[1].partial_cmp(&b.eta[1]).unwrap());
        Ok(EnsResponse { nx: g.d.nx, ny: g.d.ny, n: cfg.n, layer_min: out.layer_min, layers_b64: out.prob.iter().map(|l| B64.encode(l)).collect(),
            area_q: out.area_q, communes, elapsed_ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// Prévision à 1 / 3 / 6 h (par défaut) : probabilité que chaque cellule soit touchée. Source « simulation » : l'état
    /// à l'instant `t_min` est figé et seuls vent, vitesse et lutte varient. Source « obs » : graine en rayon issue d'une
    /// caméra (direction connue, distance inconnue) : la carte reflète cette incertitude.
    pub fn forecast(&self, r: &ForecastRequest) -> Result<ForecastResponse> {
        let t0 = Instant::now();
        let g = self.grid(self.cell_of(&r.sim));
        let p = self.params_of(&r.sim);
        let mut cfg: EnsConfig = r.sim.ens.unwrap_or_default();
        cfg.n = cfg.n.clamp(8, 2000);
        let hs = r.horizons_h.clone().unwrap_or_else(|| vec![1.0, 3.0, 6.0]);
        let limit = (self.region.hours as f32) * 60.0;
        let (source, start, inside) = match &r.obs {
            Some(o) => {
                let nominal = Seed::Ray { lon: o.lon, lat: o.lat, az_deg: o.az_deg, d_min_km: o.d_min_km, d_max_km: o.d_max_km, t_min: o.t_min }.nominal();
                ("obs".to_string(), o.t_min as f32, g.d.cell_of(nominal.lon, nominal.lat).is_some())
            }
            None => ("sim".to_string(), r.t_min as f32, true),
        };
        let kept: Vec<(f64, f32)> = hs.iter().map(|h| (*h, start + (*h as f32) * 60.0)).filter(|(_, m)| *m <= limit && *m > start).collect();
        if kept.is_empty() { return Err(anyhow!("horizon hors de la fenêtre d'étude (8-16 juillet 2026)")); }
        let layers: Vec<f32> = kept.iter().map(|k| k.1).collect();
        let t_end = *layers.last().unwrap();
        let (out, observed_ha) = match &r.obs {
            Some(o) => {
                let seed = Seed::Ray { lon: o.lon, lat: o.lat, az_deg: o.az_deg, d_min_km: o.d_min_km.max(0.1), d_max_km: o.d_max_km.max(o.d_min_km + 0.1), t_min: o.t_min };
                (sp::ensemble_seeds(&g, &self.forcing, &p, &[seed], &cfg, t_end, &layers), 0.0)
            }
            None => {
                let igns = sp::to_igns(&g, &self.specs(&r.sim));
                if igns.is_empty() { return Err(anyhow!("point d'allumage hors de la zone ou sur une surface non combustible")); }
                let state = sp::simulate(&g, &Tables::build(&self.forcing, &p), &igns, start);
                let observed = sp::area_at(&state, g.d.cell_ha(), start);
                (sp::ensemble_from_state(&g, &self.forcing, &p, &state, start, &cfg, t_end, &layers), observed)
            }
        };
        let new_area_q: Vec<[f32; 3]> = layers.iter().map(|m| {
            let q = out.area_q.get((*m / 60.0).ceil() as usize).copied().unwrap_or([0.0; 3]);
            [(q[0] - observed_ha as f32).max(0.0), (q[1] - observed_ha as f32).max(0.0), (q[2] - observed_ha as f32).max(0.0)]
        }).collect();
        let evac = self.region.evacuated.clone();
        let mut communes: Vec<CommuneProb> = out.communes.iter().filter_map(|s| {
            let m = self.communes.iter().find(|m| m.id == s.id)?;
            Some(CommuneProb { id: s.id, name: m.name.clone(), population: m.population, p_touch: s.p_touch, eta: s.eta, evacuated: evac.contains(&m.name) })
        }).collect();
        communes.sort_by(|a, b| b.p_touch.partial_cmp(&a.p_touch).unwrap());
        Ok(ForecastResponse { nx: g.d.nx, ny: g.d.ny, n: cfg.n, source, t0_min: start as f64, inside_domain: inside,
            horizons_h: kept.iter().map(|k| k.0).collect(), layer_min: out.layer_min, layers_b64: out.prob.iter().map(|l| B64.encode(l)).collect(),
            new_area_q, observed_ha, communes, elapsed_ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// Exemples d'apprentissage pour le modèle de propagation (consigne : « construire des exemples aux instants t »).
    /// Pour chaque réalisation « vérité » (paramètres perturbés) et chaque instant d'observation t : l'état observé = cellules
    /// brûlées à t ; prédicteurs = ce qui est connu à t (distance au front, vent ERA5 projeté, ISI/BUI/FFMC, combustible, pente…) ;
    /// cibles = cellule touchée avant t+1 h, t+3 h, t+6 h. La probabilité du modèle physique (ensemble) est jointe pour comparaison.
    /// Les étiquettes sont SYNTHÉTIQUES (issues du simulateur) tant qu'on n'y met pas de vrais périmètres datés.
    pub fn export_examples(&self, n_truth: usize, n_ens: usize, seed: u64) -> Result<String> {
        let g = self.grid(ctx::BASE_CELL_M);
        let nominal = self.init.default_params;
        let main = self.main_ignition();
        let nominal_igns = vec![main];
        let obs_after_h = [2.0, 3.0, 4.0, 6.0, 10.0, 18.0, 24.0, 36.0];
        let t_last = main.t_min + 36.0 * 60.0 + 360.0;
        let cfg = EnsConfig { n: n_ens, ..Default::default() };
        let mut csv = String::from("truth_id,t_obs_min,cell,lon,lat,d_front_m,bearing_from_front_deg,wind_ms,wind_along_ms,ffmc,isi,bui,fuel_class,ros_head_mmin,slope_pct,elev_m,hour_of_day,hours_since_ignition,burned_ha,p_phys_1h,p_phys_3h,p_phys_6h,y_1h,y_3h,y_6h\n");
        for r in 0..n_truth {
            let mut rng = Rng::new(seed.wrapping_add(r as u64 * 7919));
            let truth = Params {
                k: nominal.k * (0.25 * rng.normal()).exp(), wind_bias_deg: 12.0 * rng.normal(), wind_scale: (0.15 * rng.normal()).exp(),
                supp_factor: (nominal.supp_factor * (0.3 * rng.normal()).exp()).min(1.0), ..nominal };
            let jig = IgnSpec { lon: main.lon + 500.0 * rng.normal() / firewatch_core::geo::m_per_deg_lon(main.lat), lat: main.lat + 500.0 * rng.normal() / firewatch_core::geo::M_PER_DEG_LAT, t_min: main.t_min + 30.0 * rng.normal() };
            let arr = sp::simulate(&g, &Tables::build(&self.forcing, &truth), &sp::to_igns(&g, &[jig]), t_last as f32);
            let _ = &nominal_igns;
            for ah in obs_after_h {
                let t = main.t_min + ah * 60.0;
                let burned: Vec<bool> = arr.iter().map(|&a| a <= t as f32).collect();
                let nb = burned.iter().filter(|&&b| b).count();
                if nb < 30 { continue; }
                let (dist, src) = sp::nearest_burned(&g, &burned);
                let mut cand: Vec<usize> = (0..g.d.len()).filter(|&i| !burned[i] && dist[i] <= 6000.0 && g.fuel[i] != 0).collect();
                for i in (1..cand.len()).rev() { let j = (rng.uniform() * (i + 1) as f64) as usize; cand.swap(i, j.min(i)); }
                cand.truncate(2500);
                let layers = [t as f32 + 60.0, t as f32 + 180.0, t as f32 + 360.0];
                let state: Vec<f32> = arr.iter().map(|&a| if a <= t as f32 { a } else { f32::INFINITY }).collect();
                let ens = sp::ensemble_from_state(&g, &self.forcing, &nominal, &state, t as f32, &cfg, layers[2], &layers);
                let h = ((t / 60.0) as usize).min(self.forcing.hours.len() - 1);
                let hf = self.forcing.hours[h];
                let (ws, wto) = (hf.wind_kmh as f64 / 3.6, (hf.wind_from as f64 + 180.0).to_radians());
                let isi = fwi::isi(hf.ffmc as f64, hf.wind_kmh as f64);
                let ha = nb as f64 * g.d.cell_ha();
                for i in cand {
                    let s0 = src[i] as usize;
                    let (dc, dr) = ((i % g.d.nx) as f64 - (s0 % g.d.nx) as f64, (i / g.d.nx) as f64 - (s0 / g.d.nx) as f64);
                    let brg = dc.atan2(-dr);
                    let along = ws * (wto - brg).cos();
                    let slope = g.elev.as_ref().map(|z| (z[i] - z[s0]) as f64 / (dist[i] as f64).max(1.0) * 100.0).unwrap_or(0.0);
                    let elev = g.elev.as_ref().map(|z| z[i]).unwrap_or(0.0);
                    let (c, rr) = (i % g.d.nx, i / g.d.nx);
                    let (lon, lat) = g.d.lonlat(c, rr);
                    csv.push_str(&format!("{r},{:.0},{i},{lon:.5},{lat:.5},{:.0},{:.1},{ws:.2},{along:.2},{:.1},{isi:.1},{:.1},{},{:.2},{slope:.2},{elev:.0},{:.2},{:.2},{ha:.0},{:.3},{:.3},{:.3},{},{},{}\n",
                        t, dist[i], brg.to_degrees().rem_euclid(360.0), hf.ffmc, hf.bui, g.fuel[i], fuel::head_ros(g.fuel[i], isi, hf.bui as f64), (t / 60.0) % 24.0, (t - main.t_min) / 60.0,
                        ens.prob[0][i] as f64 / 100.0, ens.prob[1][i] as f64 / 100.0, ens.prob[2][i] as f64 / 100.0,
                        (arr[i] <= layers[0]) as u8, (arr[i] <= layers[1]) as u8, (arr[i] <= layers[2]) as u8));
                }
            }
        }
        Ok(csv)
    }

    /// Valide la simulation (deux foyers, lutte, fixation) contre la cicatrice Sentinel-2 (dNBR) aux deux dates : 13/07 à 10:57 UTC
    /// (feu en cours) et 20/07 (final). Restreint aux cellules forestières ; l'ensemble donne AUC et Brier de la probabilité.
    pub fn spectral(&self, dir: &std::path::Path, n_members: usize, threshold: f64) -> Result<SpectralPayload> {
        let g = self.grid(ctx::BASE_CELL_M);
        let sp_data = Spectral::load(dir, g.d.nx, g.d.ny)?;
        let origin_min = self.region.origin_h * 60;
        let utc_min = |key: &str| -> Result<f64> {
            let dt = sp_data.meta[key]["datetime"].as_str().ok_or_else(|| anyhow!("date absente de meta.json"))?;
            Ok((firewatch_core::time::parse_minute(&dt[..16]).ok_or_else(|| anyhow!("date illisible"))? - origin_min) as f64)
        };
        // la cicatrice est recalculée à partir du dNBR avec le seuil demandé (0 = invalide : nuage, ombre, eau)
        let (lo, hi) = (sp_data.meta["ranges"]["dnbr"][0].as_f64().unwrap_or(-0.5), sp_data.meta["ranges"]["dnbr"][1].as_f64().unwrap_or(1.5));
        let mask = |dn: &[u8]| -> Vec<u8> { dn.iter().map(|&b| if b == 0 { 0 } else if lo + (b as f64 - 1.0) / 253.0 * (hi - lo) > threshold { 2 } else { 1 }).collect() };
        let (burnt_mid, burnt_post) = (mask(&sp_data.dnbr_mid), mask(&sp_data.dnbr_post));
        let (t_mid, t_post) = (utc_min("mid")?, self.fix_min());
        let params = self.init.default_params;
        let specs = self.both_ignitions();
        let igns = sp::to_igns(&g, &specs);
        let arr = sp::simulate(&g, &Tables::build(&self.forcing, &params), &igns, t_post as f32);
        let cfg = EnsConfig { n: n_members.clamp(8, 1000), ..Default::default() };
        let ens = sp::ensemble(&g, &self.forcing, &params, &specs, &cfg, t_post as f32, &[t_mid as f32, t_post as f32]);
        let forest: Vec<bool> = g.fuel.iter().map(|&f| matches!(f, 1 | 2 | 3 | 4 | 5 | 6 | 9)).collect();
        let sim_at = |t: f64| -> Vec<bool> { arr.iter().map(|&a| a <= t as f32).collect() };
        let prob = |l: usize| -> Vec<f32> { ens.prob[l].iter().map(|&p| p as f32 / 100.0).collect() };
        let ha = g.d.cell_ha();
        let (mid, agree_mid) = spectral::score(&burnt_mid, &forest, &sim_at(t_mid), &prob(0), ha);
        let (post, agree_post) = spectral::score(&burnt_post, &forest, &sim_at(t_post), &prob(1), ha);
        let (nx, ny) = (g.d.nx, g.d.ny);
        Ok(SpectralPayload {
            meta: sp_data.meta.clone(), validation: SpectralValidation { t_mid_min: t_mid, t_post_min: t_post, mid, post, n_members: cfg.n, threshold },
            ndvi: spectral::raster(nx, ny, &sp_data.ndvi), ndmi: spectral::raster(nx, ny, &sp_data.ndmi),
            dnbr_mid: spectral::raster(nx, ny, &sp_data.dnbr_mid), dnbr_post: spectral::raster(nx, ny, &sp_data.dnbr_post),
            burnt_mid: spectral::raster(nx, ny, &burnt_mid), burnt_post: spectral::raster(nx, ny, &burnt_post),
            agree_mid: spectral::raster(nx, ny, &agree_mid), agree_post: spectral::raster(nx, ny, &agree_post),
        })
    }

    fn build_init(&self, roads: Value, communes_fc: Value, cameras: Vec<Camera>) -> InitPayload {
        let g = self.grid(ctx::BASE_CELL_M);
        let origin = self.region.origin_h;
        let i0 = (origin - self.weather.start_h) as usize;
        let n = self.region.hours;
        let w = &self.weather;
        let s = &self.season.hourly;
        let sl = |v: &[f64]| -> Vec<f32> { v[i0..i0 + n].iter().map(|&x| r1(x)).collect() };
        let sf = |v: &[f32]| -> Vec<f32> { v[i0..i0 + n].iter().map(|&x| r1(x as f64)).collect() };
        let weather = WeatherWindow { temp: sl(&w.temp), rh: sl(&w.rh), wind_ms: sl(&w.wind_ms), wind_dir: sl(&w.wind_dir), precip: sl(&w.precip),
            ffmc: sf(&s.ffmc), isi: sf(&s.isi), bui: sf(&s.bui), fwi: sf(&s.fwi), angstrom: sf(&s.angstrom) };
        let specs = vec![self.main_ignition()];
        // zone libre : aucune observation de calage, paramètres FBP par défaut et pas de lutte
        let (params, cal, checks) = if self.region.calibrated {
            let (params, cal) = self.fit(&g, &Params::default(), &specs);
            let checks = self.checks(&g, &params, &specs);
            (params, cal, checks)
        } else {
            let none = Calibration { value: 1.0, area_ha: 0.0, target_ha: 0.0, iterations: 0, saturated: false };
            (Params::default(), CalibSet { k: none.clone(), supp: none }, vec![])
        };
        let hill = self.dem.as_ref().map(|_| {
            let z = g.elev.as_ref().unwrap();
            raster8(g.d.nx, g.d.ny, &hillshade(z, &g.d))
        });
        InitPayload {
            domain: DomainInfo { lon_min: g.d.lon_min, lon_max: g.d.lon_max, lat_min: g.d.lat_min, lat_max: g.d.lat_max, cell_m: g.d.cell_m, nx: g.d.nx, ny: g.d.ny },
            region: RegionInfo { id: self.region.id.clone(), name: self.region.name.clone(), kind: self.region.kind.clone(), calibrated: self.region.calibrated,
                ignition: [self.region.ignition.0, self.region.ignition.1], weather_note: if self.region.kind == "case" { "ERA5 (réanalyse)".into() } else { "ERA5 puis prévisions Open-Meteo".into() } },
            origin_utc: firewatch_core::time::fmt_hour(self.region.origin_h), hours: n, utc_offset_h: 2,
            events: self.events.clone(), references: self.refs.clone(), evacuated: self.region.evacuated.clone(), sources: ctx::sources(),
            weather, daily: self.season.daily.clone(), grid_point: [self.region.ignition.0, self.region.ignition.1],
            fuel: raster8(g.d.nx, g.d.ny, &g.fuel), fuel_names: fuel::NAMES.iter().map(|s| s.to_string()).collect(), fuel_colors: fuel::COLORS.to_vec(), hillshade: hill,
            roads, communes: communes_fc, cameras,
            class_thresholds: firewatch_core::fwi::CLASS_THRESHOLDS.to_vec(), class_names: firewatch_core::fwi::CLASS_NAMES.iter().map(|s| s.to_string()).collect(),
            default_params: params, calibration: cal, checks, data_cards: ctx::data_cards(),
        }
    }
}

impl InitPayload {
    fn empty() -> InitPayload {
        InitPayload {
            region: RegionInfo { id: String::new(), name: String::new(), kind: String::new(), calibrated: false, ignition: [0.0, 0.0], weather_note: String::new() },
            domain: DomainInfo { lon_min: 0.0, lon_max: 0.0, lat_min: 0.0, lat_max: 0.0, cell_m: 0.0, nx: 0, ny: 0 },
            origin_utc: String::new(), hours: 0, utc_offset_h: 0, events: vec![], references: vec![], evacuated: vec![], sources: vec![],
            weather: WeatherWindow { temp: vec![], rh: vec![], wind_ms: vec![], wind_dir: vec![], precip: vec![], ffmc: vec![], isi: vec![], bui: vec![], fwi: vec![], angstrom: vec![] },
            daily: vec![], grid_point: [0.0, 0.0], fuel: Raster8 { nx: 0, ny: 0, b64: String::new() }, fuel_names: vec![], fuel_colors: vec![], hillshade: None,
            roads: Value::Null, communes: Value::Null, cameras: vec![], class_thresholds: vec![], class_names: vec![],
            default_params: Params::default(), calibration: CalibSet { k: Calibration { value: 1.0, area_ha: 0.0, target_ha: 0.0, iterations: 0, saturated: false }, supp: Calibration { value: 1.0, area_ha: 0.0, target_ha: 0.0, iterations: 0, saturated: false } }, checks: vec![], data_cards: vec![],
        }
    }
}

trait FreeReset { fn free_reset(&mut self); }
impl FreeReset for Params {
    fn free_reset(&mut self) { self.supp_from_min = NEVER; self.supp_factor = 1.0; self.fix_min = NEVER; }
}
