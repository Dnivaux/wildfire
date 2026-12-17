//! Propagation du feu par temps de parcours minimal (Finney 2002) sur une grille, avec vent horaire variable,
//! ellipse de propagation (focus à l'allumage), combustibles BD Forêt, pente, ensembles Monte-Carlo parallèles
//! et calibration d'un multiplicateur de vitesse sur une surface observée.
use crate::fuel::{self, N_FUEL};
use crate::fwi;
use crate::raster::Domain;
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub struct Grid {
    pub d: Domain,
    pub fuel: Vec<u8>,
    pub elev: Option<Vec<f32>>,
    /// identifiant de commune par cellule (0 = aucune)
    pub commune: Vec<u16>,
}

#[derive(Clone, Copy, Debug)]
pub struct HourForcing { pub ffmc: f32, pub bui: f32, pub wind_kmh: f32, pub wind_from: f32 }

/// Forçage horaire ; la minute 0 correspond à l'heure `t0_h` (heures depuis l'epoch, UTC).
#[derive(Clone, Debug)]
pub struct Forcing { pub t0_h: i64, pub hours: Vec<HourForcing> }

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Params {
    /// multiplicateur global de vitesse (calibration)
    pub k: f64,
    /// décalage constant de la direction du vent (°)
    pub wind_bias_deg: f64,
    /// facteur appliqué à la vitesse du vent
    pub wind_scale: f64,
    /// rapport longueur/largeur maximal de l'ellipse
    pub lb_max: f64,
    /// lutte : à partir de cet instant (minutes), la vitesse est multipliée par `supp_factor` (1e9 = jamais)
    pub supp_from_min: f64,
    pub supp_factor: f64,
    /// fixation du feu : plus aucune propagation à partir de cet instant (minutes ; 1e9 = jamais)
    pub fix_min: f64,
}
pub const NEVER: f64 = 1e9;
impl Default for Params {
    fn default() -> Self { Params { k: 1.0, wind_bias_deg: 0.0, wind_scale: 1.0, lb_max: 5.0, supp_from_min: NEVER, supp_factor: 1.0, fix_min: NEVER } }
}

const NB: [(i32, i32); 16] = [
    (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
    (2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2),
];

/// Tables horaires précalculées : vitesse en tête par classe de combustible et facteur directionnel par voisin.
pub struct Tables { rhead: Vec<[f32; N_FUEL]>, dirf: Vec<[f32; 16]>, stop_min: f32 }

impl Tables {
    pub fn build(f: &Forcing, p: &Params) -> Tables {
        let mut rhead = Vec::with_capacity(f.hours.len());
        let mut dirf = Vec::with_capacity(f.hours.len());
        let bears: Vec<f64> = NB.iter().map(|&(dx, dy)| (dx as f64).atan2(-(dy as f64))).collect();
        for h in &f.hours {
            let w = h.wind_kmh as f64 * p.wind_scale;
            let isi = fwi::isi(h.ffmc as f64, w);
            let mut t = fuel::table_for(isi, h.bui as f64);
            let t_h = rhead.len() as f64 * 60.0;
            let lutte = if t_h >= p.fix_min { 0.0 } else if t_h >= p.supp_from_min { p.supp_factor } else { 1.0 };
            for v in t.iter_mut() { *v *= (p.k * lutte) as f32; }
            rhead.push(t);
            let lb = fuel::length_to_breadth(w, p.lb_max);
            let e = (lb * lb - 1.0).sqrt() / lb;
            let head = ((h.wind_from as f64 + 180.0 + p.wind_bias_deg).rem_euclid(360.0)).to_radians();
            let mut a = [0f32; 16];
            for (j, b) in bears.iter().enumerate() { a[j] = ((1.0 - e) / (1.0 - e * (b - head).cos())) as f32; }
            dirf.push(a);
        }
        Tables { rhead, dirf, stop_min: p.fix_min.min(1e8) as f32 }
    }
    pub fn hours(&self) -> usize { self.rhead.len() }
}

pub struct Ign { pub cell: usize, pub t_min: f32 }

/// Plus proche cellule combustible autour de `cell` (rayon de 6 cellules) ; None si aucune.
pub fn nearest_burnable(g: &Grid, cell: usize) -> Option<usize> {
    if g.fuel[cell] != 0 { return Some(cell); }
    let (nx, ny) = (g.d.nx as i32, g.d.ny as i32);
    let (c0, r0) = ((cell % g.d.nx) as i32, (cell / g.d.nx) as i32);
    for rad in 1..=6i32 {
        let mut best: Option<(i32, usize)> = None;
        for dr in -rad..=rad { for dc in -rad..=rad {
            let (c, r) = (c0 + dc, r0 + dr);
            if c < 0 || r < 0 || c >= nx || r >= ny { continue; }
            let i = (r * nx + c) as usize;
            if g.fuel[i] != 0 { let d2 = dc * dc + dr * dr; if best.map_or(true, |b| d2 < b.0) { best = Some((d2, i)); } }
        } }
        if let Some((_, i)) = best { return Some(i); }
    }
    None
}

/// Instant d'arrivée du feu (minutes depuis l'origine du forçage) ; `f32::INFINITY` si non atteint avant `t_end`.
pub fn simulate(g: &Grid, tb: &Tables, igns: &[Ign], t_end: f32) -> Vec<f32> {
    let (nx, ny) = (g.d.nx as i32, g.d.ny as i32);
    let mut arr = vec![f32::INFINITY; g.d.len()];
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    for i in igns { if i.t_min < arr[i.cell] { arr[i.cell] = i.t_min; heap.push(Reverse((i.t_min.to_bits(), i.cell as u32))); } }
    let cell_m = g.d.cell_m as f32;
    let dist: [f32; 16] = std::array::from_fn(|j| cell_m * ((NB[j].0 * NB[j].0 + NB[j].1 * NB[j].1) as f32).sqrt());
    let nh = tb.hours();
    let t_end = t_end.min(tb.stop_min);
    while let Some(Reverse((bits, a))) = heap.pop() {
        let t = f32::from_bits(bits);
        let a = a as usize;
        if t > arr[a] { continue; }
        if t > t_end { break; }
        let h0 = ((t / 60.0) as usize).min(nh - 1);
        if tb.rhead[h0][g.fuel[a] as usize] <= 0.01 { continue; }
        let (ca, rowa) = ((a % g.d.nx) as i32, (a / g.d.nx) as i32);
        for j in 0..16 {
            let (c, r) = (ca + NB[j].0, rowa + NB[j].1);
            if c < 0 || r < 0 || c >= nx || r >= ny { continue; }
            let b = (r * nx + c) as usize;
            if tb.rhead[h0][g.fuel[b] as usize] <= 0.01 { continue; }
            // pas de saut par-dessus un obstacle : diagonale -> bloquée si les deux cellules traversées sont non combustibles,
            // saut de cavalier -> bloqué si l'une des deux l'est
            let (dx, dy) = NB[j];
            if dx.abs() + dy.abs() >= 2 {
                let burn = |cc: i32, rr: i32| tb.rhead[h0][g.fuel[(rr * nx + cc) as usize] as usize] > 0.01;
                if dx.abs() == 1 && dy.abs() == 1 {
                    if !burn(ca + dx, rowa) && !burn(ca, rowa + dy) { continue; }
                } else if dx.abs() == 2 {
                    if !burn(ca + dx / 2, rowa) || !burn(ca + dx / 2, rowa + dy) { continue; }
                } else if !burn(ca, rowa + dy / 2) || !burn(ca + dx, rowa + dy / 2) { continue; }
            }
            let sf = match &g.elev { Some(z) => fuel::slope_factor(((z[b] - z[a]) / dist[j]) as f64 * 100.0) as f32, None => 1.0 };
            // temps de traversée continu : si l'arête dure plus que l'heure en cours, la fraction restante est parcourue
            // avec la vitesse de l'heure suivante (la lutte, le vent ou la fixation peuvent changer entre-temps)
            let (mut t_cur, mut frac) = (t, 1.0f32);
            let nt = loop {
                let h = ((t_cur / 60.0) as usize).min(nh - 1);
                let (ra, rb) = (tb.rhead[h][g.fuel[a] as usize], tb.rhead[h][g.fuel[b] as usize]);
                if ra <= 0.01 || rb <= 0.01 { break f32::INFINITY; }
                let dt_full = dist[j] / (2.0 * tb.dirf[h][j] * sf) * (1.0 / ra + 1.0 / rb);
                let avail = (h + 1) as f32 * 60.0 - t_cur;
                if h == nh - 1 || dt_full * frac <= avail { break t_cur + dt_full * frac; }
                frac -= avail / dt_full;
                t_cur += avail;
            };
            if nt < arr[b] && nt <= t_end { arr[b] = nt; heap.push(Reverse((nt.to_bits(), b as u32))); }
        }
    }
    arr
}

/// Pour chaque cellule : distance (m) à la cellule brûlée la plus proche et indice de cette cellule (Dijkstra multi-sources,
/// voisinage à 8 directions). Sert à construire les prédicteurs « distance au front » des exemples d'apprentissage.
pub fn nearest_burned(g: &Grid, burned: &[bool]) -> (Vec<f32>, Vec<u32>) {
    let n = g.d.len();
    let (mut dist, mut src) = (vec![f32::INFINITY; n], vec![u32::MAX; n]);
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    for i in 0..n { if burned[i] { dist[i] = 0.0; src[i] = i as u32; heap.push(Reverse((0f32.to_bits(), i as u32))); } }
    let (nx, ny) = (g.d.nx as i32, g.d.ny as i32);
    let cm = g.d.cell_m as f32;
    while let Some(Reverse((bits, a))) = heap.pop() {
        let d = f32::from_bits(bits); let a = a as usize;
        if d > dist[a] { continue; }
        let (c, r) = ((a % g.d.nx) as i32, (a / g.d.nx) as i32);
        for (dc, dr) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let (cc, rr) = (c + dc, r + dr);
            if cc < 0 || rr < 0 || cc >= nx || rr >= ny { continue; }
            let b = (rr * nx + cc) as usize;
            let nd = d + if dc != 0 && dr != 0 { cm * std::f32::consts::SQRT_2 } else { cm };
            if nd < dist[b] { dist[b] = nd; src[b] = src[a]; heap.push(Reverse((nd.to_bits(), b as u32))); }
        }
    }
    (dist, src)
}

/// Surface brûlée cumulée (ha) aux instants 0, 60, 120 … `hours` * 60 minutes.
pub fn area_curve(arr: &[f32], cell_ha: f64, hours: usize) -> Vec<f64> {
    let mut counts = vec![0u32; hours + 1];
    for &t in arr {
        if t.is_finite() {
            let b = (t / 60.0).ceil().max(0.0) as usize;
            if b <= hours { counts[b] += 1; }
        }
    }
    let mut acc = 0u64;
    counts.iter().map(|&c| { acc += c as u64; acc as f64 * cell_ha }).collect()
}

/// Surface brûlée (ha) à l'instant t (minutes)
pub fn area_at(arr: &[f32], cell_ha: f64, t_min: f32) -> f64 { arr.iter().filter(|&&t| t <= t_min).count() as f64 * cell_ha }

#[derive(Clone, Copy, Debug)]
pub struct IgnSpec { pub lon: f64, pub lat: f64, pub t_min: f64 }

pub fn to_igns(g: &Grid, specs: &[IgnSpec]) -> Vec<Ign> {
    specs.iter().filter_map(|s| {
        let (c, r) = g.d.cell_of(s.lon, s.lat)?;
        let cell = nearest_burnable(g, g.d.idx(c, r))?;
        Some(Ign { cell, t_min: s.t_min as f32 })
    }).collect()
}

#[derive(Clone, Debug, Serialize)]
pub struct Calibration { pub value: f64, pub area_ha: f64, pub target_ha: f64, pub iterations: usize, pub saturated: bool }

/// Cherche x dans [lo, hi] tel que la surface brûlée à `t_ref_min` vaille `target_ha` (bissection sur ln x ;
/// la surface croît avec x). `make` construit les paramètres à partir de x.
pub fn calibrate_by(g: &Grid, f: &Forcing, specs: &[IgnSpec], t_ref_min: f32, target_ha: f64, lo: f64, hi: f64, make: impl Fn(f64) -> Params) -> Calibration {
    let igns = to_igns(g, specs);
    let eval = |x: f64| -> f64 {
        let tb = Tables::build(f, &make(x));
        area_at(&simulate(g, &tb, &igns, t_ref_min), g.d.cell_ha(), t_ref_min)
    };
    let (mut lo, mut hi) = (lo.ln(), hi.ln());
    let top = eval(hi.exp());
    if top < target_ha { return Calibration { value: hi.exp(), area_ha: top, target_ha, iterations: 1, saturated: true }; }
    let mut it = 1;
    let mut best = (hi.exp(), top);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let a = eval(mid.exp());
        it += 1;
        if (a - target_ha).abs() < (best.1 - target_ha).abs() { best = (mid.exp(), a); }
        if a < target_ha { lo = mid } else { hi = mid }
        if (a - target_ha).abs() / target_ha.max(1.0) < 0.002 { break; }
    }
    Calibration { value: best.0, area_ha: best.1, target_ha, iterations: it, saturated: false }
}

/// Calage du multiplicateur global de vitesse k
pub fn calibrate(g: &Grid, f: &Forcing, base: &Params, specs: &[IgnSpec], t_ref_min: f32, target_ha: f64) -> Calibration {
    calibrate_by(g, f, specs, t_ref_min, target_ha, 0.02, 40.0, |k| Params { k, ..*base })
}

/// Les champs absents (l'interface n'envoie souvent que `n`) prennent leur valeur par défaut.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct EnsConfig {
    pub n: usize, pub seed: u64,
    pub sigma_pos_m: f64, pub sigma_dir_deg: f64, pub sigma_wind: f64, pub sigma_k: f64, pub sigma_t_min: f64, pub sigma_supp: f64,
    /// incertitude d'azimut d'une graine « rayon » (détection par caméra), en degrés
    pub sigma_az_deg: f64,
}
impl Default for EnsConfig {
    fn default() -> Self { EnsConfig { n: 200, seed: 1, sigma_pos_m: 800.0, sigma_dir_deg: 12.0, sigma_wind: 0.15, sigma_k: 0.25, sigma_t_min: 30.0, sigma_supp: 0.3, sigma_az_deg: 3.0 } }
}

#[derive(Clone, Debug, Serialize)]
pub struct CommuneStat { pub id: u16, pub p_touch: f32, pub eta: [f32; 3] }

#[derive(Clone, Debug, Serialize)]
pub struct EnsOut {
    /// instants (minutes) des couches de probabilité
    pub layer_min: Vec<f32>,
    /// probabilité de brûlure (0-100) par couche puis par cellule
    pub prob: Vec<Vec<u8>>,
    /// quantiles p10 / p50 / p90 de la surface brûlée (ha) à 0,60,120… minutes
    pub area_q: Vec<[f32; 3]>,
    pub communes: Vec<CommuneStat>,
}

fn quantile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() { return f32::NAN; }
    let i = (q * (sorted.len() - 1) as f64).round() as usize;
    sorted[i]
}

/// Graine d'allumage d'un ensemble : un point (position connue) ou un rayon issu d'une caméra (direction connue,
/// distance inconnue : tirée uniformément entre `d_min_km` et `d_max_km`). Un rayon ne donne jamais un point précis.
#[derive(Clone, Copy, Debug)]
pub enum Seed {
    Point(IgnSpec),
    Ray { lon: f64, lat: f64, az_deg: f64, d_min_km: f64, d_max_km: f64, t_min: f64 },
}

impl Seed {
    pub fn t_min(&self) -> f64 { match self { Seed::Point(p) => p.t_min, Seed::Ray { t_min, .. } => *t_min } }
    /// position déterministe : le point, ou le milieu du segment du rayon
    pub fn nominal(&self) -> IgnSpec {
        match *self {
            Seed::Point(p) => p,
            Seed::Ray { lon, lat, az_deg, d_min_km, d_max_km, t_min } => {
                let (lo, la) = crate::geo::destination(lon, lat, az_deg, 500.0 * (d_min_km + d_max_km));
                IgnSpec { lon: lo, lat: la, t_min }
            }
        }
    }
}

pub fn ensemble(g: &Grid, f: &Forcing, base: &Params, specs: &[IgnSpec], cfg: &EnsConfig, t_end: f32, layer_min: &[f32]) -> EnsOut {
    let seeds: Vec<Seed> = specs.iter().map(|s| Seed::Point(*s)).collect();
    ensemble_seeds(g, f, base, &seeds, cfg, t_end, layer_min)
}

pub fn ensemble_seeds(g: &Grid, f: &Forcing, base: &Params, seeds: &[Seed], cfg: &EnsConfig, t_end: f32, layer_min: &[f32]) -> EnsOut {
    run_ensemble(g, f, base, cfg, t_end, layer_min, |rng| {
        let m_lat = crate::geo::M_PER_DEG_LAT;
        let specs: Vec<IgnSpec> = seeds.iter().map(|sd| match *sd {
            Seed::Point(s) => {
                let m_lon = crate::geo::m_per_deg_lon(s.lat);
                IgnSpec { lon: s.lon + cfg.sigma_pos_m * rng.normal() / m_lon, lat: s.lat + cfg.sigma_pos_m * rng.normal() / m_lat, t_min: s.t_min + cfg.sigma_t_min * rng.normal() }
            }
            Seed::Ray { lon, lat, az_deg, d_min_km, d_max_km, t_min } => {
                let d = d_min_km + (d_max_km - d_min_km) * rng.uniform();
                let (lo, la) = crate::geo::destination(lon, lat, az_deg + cfg.sigma_az_deg * rng.normal(), d * 1000.0);
                IgnSpec { lon: lo, lat: la, t_min: t_min + cfg.sigma_t_min * rng.normal() }
            }
        }).collect();
        to_igns(g, &specs)
    })
}

/// Prévision à partir d'un état observé : toutes les cellules brûlées avant `t0_min` (arrivées de `state`) restent des
/// sources fixes ; seuls le vent, la vitesse et la lutte sont perturbés. Les couches donnent P(touchée avant t) pour chaque
/// instant de `layer_min` (typiquement t0 + 1 h, + 3 h, + 6 h) ; les cellules déjà brûlées valent 100 %.
pub fn ensemble_from_state(g: &Grid, f: &Forcing, base: &Params, state: &[f32], t0_min: f32, cfg: &EnsConfig, t_end: f32, layer_min: &[f32]) -> EnsOut {
    let fixed: Vec<Ign> = state.iter().enumerate().filter(|(_, &t)| t <= t0_min).map(|(i, &t)| Ign { cell: i, t_min: t }).collect();
    run_ensemble(g, f, base, cfg, t_end, layer_min, |_| fixed.iter().map(|i| Ign { cell: i.cell, t_min: i.t_min }).collect())
}

fn run_ensemble(g: &Grid, f: &Forcing, base: &Params, cfg: &EnsConfig, t_end: f32, layer_min: &[f32], seeds_for_run: impl Fn(&mut Rng) -> Vec<Ign> + Sync) -> EnsOut {
    let hours = (t_end / 60.0).ceil() as usize;
    let n_com = g.commune.iter().copied().max().unwrap_or(0) as usize;
    let cells = g.d.len();
    let nl = layer_min.len();

    struct Acc { counts: Vec<Vec<u16>>, areas: Vec<Vec<f32>>, com: Vec<Vec<f32>> }
    let acc = (0..cfg.n).into_par_iter().fold(
        || Acc { counts: vec![vec![0u16; cells]; nl], areas: Vec::new(), com: Vec::new() },
        |mut a, run| {
            let mut rng = Rng::new(cfg.seed.wrapping_mul(1_000_003).wrapping_add(run as u64));
            let p = Params {
                k: base.k * (cfg.sigma_k * rng.normal()).exp(),
                wind_bias_deg: base.wind_bias_deg + cfg.sigma_dir_deg * rng.normal(),
                wind_scale: base.wind_scale * (cfg.sigma_wind * rng.normal()).exp(),
                supp_factor: (base.supp_factor * (cfg.sigma_supp * rng.normal()).exp()).min(1.5),
                ..*base
            };
            let igns = seeds_for_run(&mut rng);
            let tb = Tables::build(f, &p);
            let arr = simulate(g, &tb, &igns, t_end);
            for (l, &tm) in layer_min.iter().enumerate() {
                let c = &mut a.counts[l];
                for (i, &t) in arr.iter().enumerate() { if t <= tm { c[i] += 1; } }
            }
            let mut first = vec![f32::INFINITY; n_com + 1];
            for (i, &t) in arr.iter().enumerate() { let id = g.commune[i] as usize; if id > 0 && t < first[id] { first[id] = t; } }
            a.com.push(first);
            a.areas.push(area_curve(&arr, g.d.cell_ha(), hours).iter().map(|&x| x as f32).collect());
            a
        },
    ).reduce(
        || Acc { counts: vec![vec![0u16; cells]; nl], areas: Vec::new(), com: Vec::new() },
        |mut x, y| {
            for (cx, cy) in x.counts.iter_mut().zip(y.counts.iter()) { for (a, b) in cx.iter_mut().zip(cy.iter()) { *a += *b; } }
            x.areas.extend(y.areas); x.com.extend(y.com); x
        },
    );
    let n = cfg.n as f32;
    let prob = acc.counts.iter().map(|c| c.iter().map(|&v| (100.0 * v as f32 / n).round() as u8).collect()).collect();
    let mut area_q = Vec::with_capacity(hours + 1);
    for hh in 0..=hours {
        let mut v: Vec<f32> = acc.areas.iter().map(|a| a[hh]).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        area_q.push([quantile(&v, 0.1), quantile(&v, 0.5), quantile(&v, 0.9)]);
    }
    let mut communes = Vec::new();
    for id in 1..=n_com {
        let mut v: Vec<f32> = acc.com.iter().map(|c| c[id]).filter(|t| t.is_finite()).collect();
        if v.is_empty() { continue; }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        communes.push(CommuneStat { id: id as u16, p_touch: v.len() as f32 / n, eta: [quantile(&v, 0.1), quantile(&v, 0.5), quantile(&v, 0.9)] });
    }
    EnsOut { layer_min: layer_min.to_vec(), prob, area_q, communes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform_grid(n: usize, cell: f64, class: u8) -> Grid {
        let d = Domain::new(2.0, 2.0 + n as f64 * cell / crate::geo::m_per_deg_lon(48.4), 48.0, 48.0 + n as f64 * cell / crate::geo::M_PER_DEG_LAT, cell);
        let len = d.len();
        Grid { d, fuel: vec![class; len], elev: None, commune: vec![0; len] }
    }
    fn forcing(hours: usize, wind_kmh: f32, from: f32) -> Forcing {
        Forcing { t0_h: 0, hours: vec![HourForcing { ffmc: 92.0, bui: 60.0, wind_kmh, wind_from: from }; hours] }
    }
    fn center(g: &Grid) -> usize { g.d.idx(g.d.nx / 2, g.d.ny / 2) }

    #[test]
    fn circle_without_wind() {
        let g = uniform_grid(201, 100.0, 2);
        let f = forcing(40, 0.0, 0.0);
        let tb = Tables::build(&f, &Params::default());
        let r = fuel::head_ros(2, fwi::isi(92.0, 0.0), 60.0); // m/min
        let arr = simulate(&g, &tb, &[Ign { cell: center(&g), t_min: 0.0 }], 1e6);
        for &(dc, dr) in &[(30i32, 0i32), (0, 30), (21, 21), (-30, 0), (24, 18)] {
            let (c, rr) = ((g.d.nx as i32 / 2 + dc) as usize, (g.d.ny as i32 / 2 + dr) as usize);
            let d = 100.0 * ((dc * dc + dr * dr) as f64).sqrt();
            let expect = d / r;
            let got = arr[g.d.idx(c, rr)] as f64;
            assert!((got - expect).abs() / expect < 0.04, "({dc},{dr}) got {got} expect {expect}");
        }
    }

    #[test]
    fn wind_ellipse_head_and_back() {
        let g = uniform_grid(301, 100.0, 4);
        let wind = 20.0;
        let f = forcing(100, wind, 90.0); // vent d'est : le feu va vers l'ouest
        let p = Params { lb_max: 4.0, ..Params::default() };
        let tb = Tables::build(&f, &p);
        let rh = fuel::head_ros(4, fwi::isi(92.0, wind as f64), 60.0);
        let lb = fuel::length_to_breadth(wind as f64, 4.0);
        let e = (lb * lb - 1.0).sqrt() / lb;
        let arr = simulate(&g, &tb, &[Ign { cell: center(&g), t_min: 0.0 }], 1e6);
        let (cx, cy) = (g.d.nx / 2, g.d.ny / 2);
        let head = arr[g.d.idx(cx - 40, cy)] as f64; // 4 km vers l'ouest
        let back = arr[g.d.idx(cx + 40, cy)] as f64;
        let flank = arr[g.d.idx(cx, cy + 40)] as f64;
        assert!((head - 4000.0 / rh).abs() / (4000.0 / rh) < 0.03, "tête {head} vs {}", 4000.0 / rh);
        let rb = rh * (1.0 - e) / (1.0 + e);
        assert!((back - 4000.0 / rb).abs() / (4000.0 / rb) < 0.05, "arrière {back} vs {}", 4000.0 / rb);
        assert!(head < flank && flank < back);
    }

    #[test]
    fn barrier_blocks() {
        let mut g = uniform_grid(101, 100.0, 2);
        let nx = g.d.nx;
        for r in 0..g.d.ny { g.fuel[r * nx + nx / 2 + 10] = 0; }
        let f = forcing(200, 0.0, 0.0);
        let tb = Tables::build(&f, &Params::default());
        let arr = simulate(&g, &tb, &[Ign { cell: g.d.idx(nx / 2, g.d.ny / 2), t_min: 0.0 }], 1e6);
        assert!(arr[g.d.idx(nx / 2 + 20, g.d.ny / 2)].is_infinite(), "le coupe-feu doit arrêter le feu");
        assert!(arr[g.d.idx(nx / 2 - 20, g.d.ny / 2)].is_finite());
    }

    #[test]
    fn fixation_stops_growth_and_suppression_slows() {
        let g = uniform_grid(201, 100.0, 4);
        let f = forcing(60, 12.0, 60.0);
        let spec = [IgnSpec { lon: g.d.lonlat(100, 100).0, lat: g.d.lonlat(100, 100).1, t_min: 0.0 }];
        let igns = to_igns(&g, &spec);
        let run = |p: Params| area_at(&simulate(&g, &Tables::build(&f, &p), &igns, 20.0 * 60.0), g.d.cell_ha(), 20.0 * 60.0);
        let free = run(Params::default());
        let slowed = run(Params { supp_from_min: 4.0 * 60.0, supp_factor: 0.3, ..Params::default() });
        let fixed = run(Params { fix_min: 4.0 * 60.0, ..Params::default() });
        let at4 = area_at(&simulate(&g, &Tables::build(&f, &Params::default()), &igns, 4.0 * 60.0), g.d.cell_ha(), 4.0 * 60.0);
        assert!(slowed < free && slowed > fixed, "{free} {slowed} {fixed}");
        assert!((fixed - at4).abs() / at4 < 0.02, "fixé à 4 h : {fixed} vs {at4}");
    }

    #[test]
    fn ray_seed_spreads_uncertainty_along_the_ray_only() {
        let g = uniform_grid(201, 100.0, 4);
        let f = forcing(30, 0.0, 0.0); // sans vent : pas de direction privilégiée, la forme vient de la graine
        let (cam_lon, cam_lat) = g.d.lonlat(30, 100);
        let seed = Seed::Ray { lon: cam_lon, lat: cam_lat, az_deg: 90.0, d_min_km: 2.0, d_max_km: 8.0, t_min: 0.0 };
        let cfg = EnsConfig { n: 60, sigma_az_deg: 1.0, sigma_t_min: 0.0, ..Default::default() };
        let out = ensemble_seeds(&g, &f, &Params::default(), &[seed], &cfg, 2.0 * 60.0, &[120.0]);
        let p = &out.prob[0];
        let along = p[g.d.idx(30 + 50, 100)];       // à 5 km de la caméra, sur le rayon
        let off = p[g.d.idx(30 + 50, 100 + 60)];    // à 5 km, mais 6 km à côté du rayon
        let behind = p[g.d.idx(10, 100)];           // derrière la caméra
        assert!(along >= 20, "sur le rayon : {along}");
        assert!(off <= 5 && behind <= 5, "hors du rayon : {off}, {behind}");
        // aucune cellule n'est certaine : la distance est inconnue, la carte n'est pas un front précis
        assert!(p.iter().all(|&v| v < 90), "max = {}", p.iter().max().unwrap());
    }

    #[test]
    fn forecast_from_state_keeps_observed_cells_and_grows_with_horizon() {
        let g = uniform_grid(201, 100.0, 4);
        let f = forcing(40, 12.0, 270.0);
        let tb = Tables::build(&f, &Params::default());
        let state = simulate(&g, &tb, &[Ign { cell: g.d.idx(60, 100), t_min: 0.0 }], 8.0 * 60.0);
        let burned: Vec<usize> = state.iter().enumerate().filter(|(_, &t)| t <= 480.0).map(|(i, _)| i).collect();
        assert!(burned.len() > 20);
        let cfg = EnsConfig { n: 24, ..Default::default() };
        let out = ensemble_from_state(&g, &f, &Params::default(), &state, 480.0, &cfg, 14.0 * 60.0, &[540.0, 660.0, 840.0]);
        for &i in &burned { assert_eq!(out.prob[0][i], 100, "cellule observée"); }
        let sum = |l: usize| out.prob[l].iter().map(|&v| v as u64).sum::<u64>();
        assert!(sum(0) < sum(1) && sum(1) < sum(2), "la probabilité cumulée croît avec l'horizon : {} {} {}", sum(0), sum(1), sum(2));
        let again = ensemble_from_state(&g, &f, &Params::default(), &state, 480.0, &cfg, 14.0 * 60.0, &[540.0, 660.0, 840.0]);
        assert_eq!(out.prob, again.prob);
    }

    #[test]
    fn calibration_hits_target() {
        let g = uniform_grid(201, 100.0, 4);
        let f = forcing(60, 12.0, 60.0);
        let spec = [IgnSpec { lon: g.d.lonlat(100, 100).0, lat: g.d.lonlat(100, 100).1, t_min: 0.0 }];
        let c = calibrate(&g, &f, &Params::default(), &spec, 6.0 * 60.0, 800.0);
        assert!(!c.saturated);
        assert!((c.area_ha - 800.0).abs() / 800.0 < 0.03, "{c:?}");
        assert!(c.value > 0.0);
    }

    #[test]
    fn ensemble_properties() {
        let mut g = uniform_grid(121, 100.0, 4);
        for (i, c) in g.commune.iter_mut().enumerate() { *c = if i % g.d.nx > 55 { 1 } else { 0 }; }
        let f = forcing(30, 10.0, 270.0); // vent d'ouest : feu vers l'est (vers la commune 1)
        let (lon, lat) = g.d.lonlat(30, 60);
        let spec = [IgnSpec { lon, lat, t_min: 0.0 }];
        let cfg = EnsConfig { n: 24, sigma_pos_m: 100.0, sigma_dir_deg: 3.0, ..Default::default() };   // incertitudes faibles : l'ellipse est étroite
        let a = ensemble(&g, &f, &Params { k: 1.0, ..Default::default() }, &spec, &cfg, 12.0 * 60.0, &[360.0, 720.0]);
        let b = ensemble(&g, &f, &Params { k: 1.0, ..Default::default() }, &spec, &cfg, 12.0 * 60.0, &[360.0, 720.0]);
        assert_eq!(a.prob, b.prob, "résultat reproductible à graine fixe");
        let downwind = g.d.idx(45, 60); // 1,5 km sous le vent de l'allumage
        assert!(a.prob[1][downwind] >= 50, "p = {}", a.prob[1][downwind]);
        assert!(a.prob[1].iter().map(|&v| v as u32).sum::<u32>() >= a.prob[0].iter().map(|&v| v as u32).sum::<u32>());
        for w in a.area_q.windows(2) { assert!(w[1][1] >= w[0][1] - 1e-3, "surface médiane croissante"); }
        assert!(a.communes.iter().any(|c| c.id == 1 && c.p_touch > 0.5));
    }
}
