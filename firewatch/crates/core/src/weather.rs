//! Séries météo horaires (ERA5 via Open-Meteo), interpolation bilinéaire entre mailles et FWI de la saison.
use crate::fwi::{self, NoonObs, State};
use crate::time::{date_of_hour, fmt_hour, parse_hour};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Série horaire UTC contiguë. Vent en m/s, direction = d'où vient le vent (°).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hourly {
    pub start_h: i64,
    pub temp: Vec<f64>,
    pub rh: Vec<f64>,
    pub wind_ms: Vec<f64>,
    pub wind_dir: Vec<f64>,
    pub precip: Vec<f64>,
}

impl Hourly {
    pub fn len(&self) -> usize { self.temp.len() }
    pub fn is_empty(&self) -> bool { self.temp.is_empty() }

    pub fn from_open_meteo(v: &Value) -> Result<Hourly, String> {
        let h = v.get("hourly").ok_or("réponse sans 'hourly'")?;
        let times = h["time"].as_array().ok_or("pas de 'time'")?;
        let start_h = parse_hour(times.first().and_then(|x| x.as_str()).ok_or("série vide")?).ok_or("date illisible")?;
        let col = |name: &str| -> Result<Vec<f64>, String> {
            h[name].as_array().ok_or(format!("colonne {name} absente"))?
                .iter().map(|x| Ok(x.as_f64().unwrap_or(f64::NAN))).collect()
        };
        let out = Hourly {
            start_h,
            temp: col("temperature_2m")?,
            rh: col("relative_humidity_2m")?,
            wind_ms: col("wind_speed_10m")?,
            wind_dir: col("wind_direction_10m")?,
            precip: col("precipitation")?,
        };
        if out.temp.len() != times.len() { return Err("colonnes de longueurs différentes".into()); }
        Ok(out)
    }

    /// Raccorde une série d'archive (ERA5) et une prévision : on garde toute l'archive, puis la prévision à partir de l'heure suivante.
    /// Les valeurs manquantes (null) sont remplacées par la dernière valeur connue.
    pub fn splice(archive: &Hourly, forecast: &Hourly) -> Result<Hourly, String> {
        let a_end = archive.start_h + archive.len() as i64;
        let f_end = forecast.start_h + forecast.len() as i64;
        if forecast.start_h > a_end { return Err("trou entre l'archive et la prévision".into()); }
        if f_end <= a_end { return Ok(archive.clone()); }
        let skip = (a_end - forecast.start_h) as usize;
        let mut o = archive.clone();
        o.temp.extend_from_slice(&forecast.temp[skip..]); o.rh.extend_from_slice(&forecast.rh[skip..]);
        o.wind_ms.extend_from_slice(&forecast.wind_ms[skip..]); o.wind_dir.extend_from_slice(&forecast.wind_dir[skip..]);
        o.precip.extend_from_slice(&forecast.precip[skip..]);
        o.fill_nan();
        Ok(o)
    }

    pub fn fill_nan(&mut self) {
        for v in [&mut self.temp, &mut self.rh, &mut self.wind_ms, &mut self.wind_dir] {
            let mut last = f64::NAN;
            for x in v.iter_mut() { if x.is_nan() { *x = last; } else { last = *x; } }
            // début de série manquant : première valeur connue
            if let Some(first) = v.iter().copied().find(|x| !x.is_nan()) { for x in v.iter_mut() { if x.is_nan() { *x = first; } else { break; } } }
        }
        for x in self.precip.iter_mut() { if x.is_nan() { *x = 0.0; } }
    }

    /// Combinaison linéaire de séries alignées (poids bilinéaires). Le vent est interpolé en composantes (u,v).
    pub fn blend(parts: &[(f64, &Hourly)]) -> Result<Hourly, String> {
        let first = parts.first().ok_or("aucune série")?.1;
        for (_, p) in parts { if p.start_h != first.start_h || p.len() != first.len() { return Err("séries non alignées".into()); } }
        let wsum: f64 = parts.iter().map(|(w, _)| w).sum();
        let n = first.len();
        let mut o = Hourly { start_h: first.start_h, temp: vec![0.0; n], rh: vec![0.0; n], wind_ms: vec![0.0; n], wind_dir: vec![0.0; n], precip: vec![0.0; n] };
        for i in 0..n {
            let (mut u, mut v) = (0.0, 0.0);
            for (w, p) in parts {
                let w = w / wsum;
                o.temp[i] += w * p.temp[i];
                o.rh[i] += w * p.rh[i];
                o.precip[i] += w * p.precip[i];
                let (du, dv) = to_uv(p.wind_ms[i], p.wind_dir[i]);
                u += w * du; v += w * dv;
            }
            o.wind_ms[i] = u.hypot(v);
            o.wind_dir[i] = (270.0 - v.atan2(u).to_degrees()).rem_euclid(360.0);
        }
        Ok(o)
    }
}

/// (u est, v nord) du vent à partir de (vitesse, direction d'où il vient)
pub fn to_uv(speed: f64, dir_from_deg: f64) -> (f64, f64) {
    let t = dir_from_deg.to_radians();
    (-speed * t.sin(), -speed * t.cos())
}

/// Indice d'Angström (enseignement) : HR/20 + (27 - T)/10
pub fn angstrom(temp: f64, rh: f64) -> f64 { rh / 20.0 + (27.0 - temp) / 10.0 }

#[derive(Clone, Debug, Serialize)]
pub struct DailyRow {
    pub date: String,
    pub temp: f64, pub rh: f64, pub wind_kmh: f64, pub rain24: f64,
    pub ffmc: f64, pub dmc: f64, pub dc: f64, pub isi: f64, pub bui: f64, pub fwi: f64,
    pub class: u8,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HourlyFwi {
    pub ffmc: Vec<f32>, pub isi: Vec<f32>, pub bui: Vec<f32>, pub fwi: Vec<f32>, pub angstrom: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Season { pub start_h: i64, pub daily: Vec<DailyRow>, pub hourly: HourlyFwi }

/// Midi en heure solaire de la France = 11:00 UTC. Précipitations : 24 h précédentes.
pub fn compute_season(w: &Hourly) -> Season {
    let n = w.len();
    let mut daily = Vec::new();
    let mut noon_idx = Vec::new();
    let mut state = State::STARTUP;
    for i in 23..n {
        if (w.start_h + i as i64).rem_euclid(24) != 11 { continue; }
        let (y, m, d) = date_of_hour(w.start_h + i as i64);
        let rain: f64 = w.precip[i - 23..=i].iter().map(|x| if x.is_nan() { 0.0 } else { *x }).sum();
        let obs = NoonObs { temp: w.temp[i], rh: w.rh[i], wind_kmh: w.wind_ms[i] * 3.6, rain, month: m };
        let r = fwi::step_daily(state, obs);
        state = State { ffmc: r.ffmc, dmc: r.dmc, dc: r.dc };
        daily.push(DailyRow { date: format!("{y:04}-{m:02}-{d:02}"), temp: obs.temp, rh: obs.rh, wind_kmh: obs.wind_kmh, rain24: rain,
            ffmc: r.ffmc, dmc: r.dmc, dc: r.dc, isi: r.isi, bui: r.bui, fwi: r.fwi, class: fwi::danger_class(r.fwi) });
        noon_idx.push(i);
    }
    // série horaire : FFMC horaire continu, DMC/DC (donc BUI) du dernier midi connu
    let mut hf = HourlyFwi::default();
    let mut ffmc = 85.0;
    let mut k = 0usize;
    for i in 0..n {
        while k + 1 < noon_idx.len() && noon_idx[k + 1] <= i { k += 1; }
        let bui = daily.get(k).map(|d| d.bui).unwrap_or(0.0);
        let rain = if w.precip[i].is_nan() { 0.0 } else { w.precip[i] };
        ffmc = fwi::ffmc_hourly(ffmc, w.temp[i], w.rh[i], w.wind_ms[i] * 3.6, rain);
        let isi = fwi::isi(ffmc, w.wind_ms[i] * 3.6);
        hf.ffmc.push(ffmc as f32);
        hf.isi.push(isi as f32);
        hf.bui.push(bui as f32);
        hf.fwi.push(fwi::fwi(isi, bui) as f32);
        hf.angstrom.push(angstrom(w.temp[i], w.rh[i]) as f32);
    }
    Season { start_h: w.start_h, daily, hourly: hf }
}

pub fn label(h: i64) -> String { fmt_hour(h) }

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(days: usize, temp: f64, rh: f64, wind: f64, rain_day: Option<usize>) -> Hourly {
        let n = days * 24;
        Hourly {
            start_h: parse_hour("2026-06-01T00:00").unwrap(),
            temp: vec![temp; n], rh: vec![rh; n], wind_ms: vec![wind; n], wind_dir: vec![60.0; n],
            precip: (0..n).map(|i| if Some(i / 24) == rain_day && i % 24 == 6 { 25.0 } else { 0.0 }).collect(),
        }
    }

    #[test]
    fn season_dry_spell_builds_up() {
        let s = compute_season(&synthetic(30, 30.0, 30.0, 4.0, None));
        assert_eq!(s.daily.len(), 29);
        assert!(s.daily.last().unwrap().fwi > s.daily[1].fwi);
        assert!(s.daily.last().unwrap().dc > 100.0);
        assert_eq!(s.hourly.fwi.len(), 30 * 24);
    }

    #[test]
    fn rain_lowers_fwi() {
        let dry = compute_season(&synthetic(20, 30.0, 30.0, 4.0, None));
        let wet = compute_season(&synthetic(20, 30.0, 30.0, 4.0, Some(10)));
        assert!(wet.daily.last().unwrap().dmc < dry.daily.last().unwrap().dmc);
    }

    #[test]
    fn blend_wind_components() {
        let a = synthetic(2, 20.0, 50.0, 5.0, None);
        let mut b = a.clone(); b.wind_dir = vec![240.0; b.len()]; b.temp = vec![30.0; b.len()];
        let m = Hourly::blend(&[(0.5, &a), (0.5, &b)]).unwrap();
        assert!((m.temp[0] - 25.0).abs() < 1e-9);
        assert!(m.wind_ms[0] < 1.0); // vents opposés : s'annulent presque
    }

    #[test]
    fn splice_archive_and_forecast() {
        let a = synthetic(3, 20.0, 50.0, 3.0, None);                       // 72 h
        let mut f = synthetic(3, 30.0, 40.0, 5.0, None);
        f.start_h = a.start_h + 48;                                         // chevauche les 24 dernières heures de l'archive
        f.temp[30] = f64::NAN;
        let m = Hourly::splice(&a, &f).unwrap();
        assert_eq!(m.len(), 48 + 72);
        assert_eq!(m.temp[10], 20.0);        // archive conservée
        assert_eq!(m.temp[72], 30.0);        // prévision après l'archive
        assert!(m.temp.iter().all(|x| !x.is_nan()), "valeur manquante comblée");
        f.start_h = a.start_h + 100;
        assert!(Hourly::splice(&a, &f).is_err(), "trou refusé");
    }

    #[test]
    fn open_meteo_parse() {
        let j: Value = serde_json::json!({"hourly":{"time":["2026-07-12T00:00","2026-07-12T01:00"],"temperature_2m":[20.0,19.0],
            "relative_humidity_2m":[50.0,55.0],"wind_speed_10m":[3.0,4.0],"wind_direction_10m":[60.0,70.0],"precipitation":[0.0,0.1]}});
        let h = Hourly::from_open_meteo(&j).unwrap();
        assert_eq!(h.len(), 2);
        assert_eq!(label(h.start_h), "2026-07-12T00:00");
    }
}
