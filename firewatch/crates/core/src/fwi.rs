//! Système canadien Indice Forêt-Météo (FWI), Van Wagner & Pickett (1985) : celui qu'utilise EFFIS (Copernicus).
//! Version journalière standard (observations de midi, heure solaire) + FFMC horaire (Van Wagner 1977).
use serde::Serialize;

const DAY_LEN_DMC: [f64; 12] = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.2, 8.0, 7.0, 6.0];
const DAY_LEN_DC: [f64; 12] = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6];

#[derive(Clone, Copy, Debug, Serialize)]
pub struct State { pub ffmc: f64, pub dmc: f64, pub dc: f64 }
impl State {
    /// valeurs de démarrage standard au début de la saison
    pub const STARTUP: State = State { ffmc: 85.0, dmc: 6.0, dc: 15.0 };
}

#[derive(Clone, Copy, Debug)]
pub struct NoonObs {
    pub temp: f64,
    pub rh: f64,
    pub wind_kmh: f64,
    /// pluie cumulée sur les 24 h précédant midi (mm)
    pub rain: f64,
    pub month: u32,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Indices { pub ffmc: f64, pub dmc: f64, pub dc: f64, pub isi: f64, pub bui: f64, pub fwi: f64 }

fn equilibrium_ed(rh: f64, t: f64) -> f64 {
    0.942 * rh.powf(0.679) + 11.0 * ((rh - 100.0) / 10.0).exp() + 0.18 * (21.1 - t) * (1.0 - (-0.115 * rh).exp())
}
fn equilibrium_ew(rh: f64, t: f64) -> f64 {
    0.618 * rh.powf(0.753) + 10.0 * ((rh - 100.0) / 10.0).exp() + 0.18 * (21.1 - t) * (1.0 - (-0.115 * rh).exp())
}
fn rain_wetting(mo: f64, rain_eff: f64) -> f64 {
    if rain_eff <= 0.0 { return mo; }
    let mut m = mo + 42.5 * rain_eff * (-100.0 / (251.0 - mo)).exp() * (1.0 - (-6.93 / rain_eff).exp());
    if mo > 150.0 { m += 0.0015 * (mo - 150.0).powi(2) * rain_eff.sqrt(); }
    m.min(250.0)
}
fn to_ffmc(m: f64) -> f64 { (59.5 * (250.0 - m) / (147.2 + m)).clamp(0.0, 101.0) }
fn to_moisture(ffmc: f64) -> f64 { 147.2 * (101.0 - ffmc) / (59.5 + ffmc) }

/// Constantes de séchage / mouillage communes (avant le facteur de temps)
fn rate_drying(rh: f64, w: f64) -> f64 {
    0.424 * (1.0 - (rh / 100.0).powf(1.7)) + 0.0694 * w.sqrt() * (1.0 - (rh / 100.0).powi(8))
}
fn rate_wetting(rh: f64, w: f64) -> f64 {
    0.424 * (1.0 - ((100.0 - rh) / 100.0).powf(1.7)) + 0.0694 * w.sqrt() * (1.0 - ((100.0 - rh) / 100.0).powi(8))
}

pub fn ffmc_daily(ffmc0: f64, o: &NoonObs) -> f64 {
    let rh = o.rh.clamp(0.0, 100.0);
    let mut mo = to_moisture(ffmc0);
    if o.rain > 0.5 { mo = rain_wetting(mo, o.rain - 0.5); }
    let ed = equilibrium_ed(rh, o.temp);
    let m = if mo > ed {
        let kd = rate_drying(rh, o.wind_kmh) * 0.581 * (0.0365 * o.temp).exp();
        ed + (mo - ed) * 10f64.powf(-kd)
    } else {
        let ew = equilibrium_ew(rh, o.temp);
        if mo < ew {
            let kw = rate_wetting(rh, o.wind_kmh) * 0.581 * (0.0365 * o.temp).exp();
            ew - (ew - mo) * 10f64.powf(-kw)
        } else { mo }
    };
    to_ffmc(m)
}

/// FFMC horaire : une heure de séchage/mouillage avec les conditions de l'heure.
pub fn ffmc_hourly(ffmc0: f64, temp: f64, rh: f64, wind_kmh: f64, rain_mm: f64) -> f64 {
    let rh = rh.clamp(0.0, 100.0);
    let mut mo = to_moisture(ffmc0);
    mo = rain_wetting(mo, rain_mm);
    let ed = equilibrium_ed(rh, temp);
    let m = if mo > ed {
        let kd = rate_drying(rh, wind_kmh) * 0.0579 * (0.0365 * temp).exp();
        ed + (mo - ed) * (-kd).exp()
    } else {
        let ew = equilibrium_ew(rh, temp);
        if mo < ew {
            let kw = rate_wetting(rh, wind_kmh) * 0.0579 * (0.0365 * temp).exp();
            ew - (ew - mo) * (-kw).exp()
        } else { mo }
    };
    to_ffmc(m)
}

pub fn dmc_daily(dmc0: f64, o: &NoonObs) -> f64 {
    let t = o.temp.max(-1.1);
    let rh = o.rh.clamp(0.0, 100.0);
    let el = DAY_LEN_DMC[(o.month as usize - 1) % 12];
    let rk = 1.894 * (t + 1.1) * (100.0 - rh) * el * 1e-4;
    let mut pr = dmc0;
    if o.rain > 1.5 {
        let rw = 0.92 * o.rain - 1.27;
        let wmi = 20.0 + 280.0 / (0.023 * dmc0).exp();
        let b = if dmc0 <= 33.0 { 100.0 / (0.5 + 0.3 * dmc0) } else if dmc0 <= 65.0 { 14.0 - 1.3 * dmc0.ln() } else { 6.2 * dmc0.ln() - 17.2 };
        let wmr = wmi + 1000.0 * rw / (48.77 + b * rw);
        pr = (43.43 * (5.6348 - (wmr - 20.0).ln())).max(0.0);
    }
    (pr + rk).max(0.0)
}

pub fn dc_daily(dc0: f64, o: &NoonObs) -> f64 {
    let t = o.temp.max(-2.8);
    let fl = DAY_LEN_DC[(o.month as usize - 1) % 12];
    let pe = ((0.36 * (t + 2.8) + fl) / 2.0).max(0.0);
    let mut dr = dc0;
    if o.rain > 2.8 {
        let rw = 0.83 * o.rain - 1.27;
        let smi = 800.0 * (-dc0 / 400.0).exp();
        dr = (dc0 - 400.0 * (1.0 + 3.937 * rw / smi).ln()).max(0.0);
    }
    dr + pe
}

pub fn isi(ffmc: f64, wind_kmh: f64) -> f64 {
    let fm = to_moisture(ffmc);
    let sf = 19.115 * (-0.1386 * fm).exp() * (1.0 + fm.powf(5.31) / 4.93e7);
    sf * (0.05039 * wind_kmh).exp()
}

pub fn bui(dmc: f64, dc: f64) -> f64 {
    if dmc <= 0.4 * dc {
        if dmc + 0.4 * dc == 0.0 { 0.0 } else { 0.8 * dmc * dc / (dmc + 0.4 * dc) }
    } else {
        (dmc - (1.0 - 0.8 * dc / (dmc + 0.4 * dc)) * (0.92 + (0.0114 * dmc).powf(1.7))).max(0.0)
    }
}

pub fn fwi(isi: f64, bui: f64) -> f64 {
    let bb = if bui <= 80.0 { 0.1 * isi * (0.626 * bui.powf(0.809) + 2.0) } else { 0.1 * isi * (1000.0 / (25.0 + 108.64 * (-0.023 * bui).exp())) };
    if bb <= 1.0 { bb } else { (2.72 * (0.434 * bb.ln()).powf(0.647)).exp() }
}

pub fn step_daily(prev: State, o: NoonObs) -> Indices {
    let ffmc = ffmc_daily(prev.ffmc, &o);
    let dmc = dmc_daily(prev.dmc, &o);
    let dc = dc_daily(prev.dc, &o);
    let i = isi(ffmc, o.wind_kmh);
    let b = bui(dmc, dc);
    Indices { ffmc, dmc, dc, isi: i, bui: b, fwi: fwi(i, b) }
}

/// Classes de danger EFFIS (0 = très faible … 5 = extrême)
pub const CLASS_THRESHOLDS: [f64; 5] = [5.2, 11.2, 21.3, 38.0, 50.0];
pub const CLASS_NAMES: [&str; 6] = ["Très faible", "Faible", "Modéré", "Élevé", "Très élevé", "Extrême"];
pub fn danger_class(fwi: f64) -> u8 { CLASS_THRESHOLDS.iter().filter(|&&t| fwi >= t).count() as u8 }

#[cfg(test)]
mod tests {
    use super::*;

    /// Cas de référence du système canadien (jeu de test cffdrs, première ligne) :
    /// T=17, HR=42, vent=25 km/h, pluie=0, avril, départ FFMC 85 / DMC 6 / DC 15.
    #[test]
    fn reference_row() {
        let r = step_daily(State::STARTUP, NoonObs { temp: 17.0, rh: 42.0, wind_kmh: 25.0, rain: 0.0, month: 4 });
        let near = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol;
        assert!(near(r.ffmc, 87.692, 0.002), "ffmc {}", r.ffmc);
        assert!(near(r.dmc, 8.545, 0.002), "dmc {}", r.dmc);
        assert!(near(r.dc, 19.013, 0.002), "dc {}", r.dc);
        assert!(near(r.isi, 10.853, 0.005), "isi {}", r.isi);
        assert!(near(r.bui, 8.488, 0.005), "bui {}", r.bui);
        assert!(near(r.fwi, 10.096, 0.005), "fwi {}", r.fwi);
    }

    #[test]
    fn rain_resets_and_monotonic() {
        let dry = NoonObs { temp: 30.0, rh: 25.0, wind_kmh: 15.0, rain: 0.0, month: 7 };
        let wet = NoonObs { rain: 20.0, ..dry };
        let s = State { ffmc: 92.0, dmc: 60.0, dc: 400.0 };
        let (a, b) = (step_daily(s, dry), step_daily(s, wet));
        assert!(b.ffmc < a.ffmc && b.dmc < a.dmc && b.dc < a.dc);
        assert!(a.fwi > 10.0);
    }

    #[test]
    fn hourly_close_to_daily_over_a_day() {
        // 24 h de conditions constantes : l'horaire doit converger vers le même ordre de grandeur que le journalier
        let (t, rh, w) = (30.0, 30.0, 15.0);
        let mut f = 85.0;
        for _ in 0..24 { f = ffmc_hourly(f, t, rh, w, 0.0); }
        let d = ffmc_daily(85.0, &NoonObs { temp: t, rh, wind_kmh: w, rain: 0.0, month: 7 });
        assert!((f - d).abs() < 3.0, "hourly {f} daily {d}");
        // extrême : chaud et sec -> FFMC très élevé
        let mut f = 90.0;
        for _ in 0..48 { f = ffmc_hourly(f, 35.0, 19.0, 21.0, 0.0); }
        assert!(f > 94.0 && f <= 101.0, "{f}");
    }

    #[test]
    fn classes() {
        assert_eq!(danger_class(3.0), 0);
        assert_eq!(danger_class(25.0), 3);
        assert_eq!(danger_class(60.0), 5);
    }
}
