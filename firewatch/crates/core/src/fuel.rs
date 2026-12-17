//! Modèles de combustible (simplification du Système canadien de prévision du comportement des incendies, FBP)
//! et correspondance avec BD Forêt V2 / BD CARTO. Les coefficients sont des hypothèses documentées, calibrées par un
//! multiplicateur global (voir `spread::calibrate`).
use crate::fwi;

pub const N_FUEL: usize = 10;
pub const NAMES: [&str; N_FUEL] = [
    "Non combustible", "Conifères", "Feuillus", "Mixte (feuillus dominants)", "Mixte", "Mixte (conifères dominants)",
    "Lande / broussailles", "Prairie", "Cultures et autres", "Peupleraie",
];
/// couleurs d'affichage (RGB)
pub const COLORS: [[u8; 3]; N_FUEL] = [
    [70, 74, 84], [22, 101, 52], [132, 184, 86], [96, 156, 70], [60, 130, 80], [34, 112, 70],
    [190, 150, 90], [214, 200, 120], [226, 214, 170], [160, 200, 140],
];

#[derive(Clone, Copy)]
struct Fbp { a: f64, b: f64, c: f64, q: f64, bui0: f64 }
const C2: Fbp = Fbp { a: 110.0, b: 0.0282, c: 1.5, q: 0.70, bui0: 64.0 };
const D1: Fbp = Fbp { a: 30.0, b: 0.0232, c: 1.6, q: 0.90, bui0: 32.0 };
const O1A: Fbp = Fbp { a: 190.0, b: 0.0310, c: 1.4, q: 1.0, bui0: 1.0 };

fn rsi(f: Fbp, isi: f64) -> f64 { f.a * (1.0 - (-f.b * isi).exp()).powf(f.c) }
fn be(f: Fbp, bui: f64) -> f64 {
    if f.q >= 1.0 || bui <= 0.0 { 1.0 } else { (50.0 * f.q.ln() * (1.0 / bui - 1.0 / f.bui0)).exp().min(5.0) }
}
fn ros(f: Fbp, isi: f64, bui: f64) -> f64 { rsi(f, isi) * be(f, bui) }

/// Vitesse de propagation en tête (m/min), sans multiplicateur de calibration.
pub fn head_ros(class: u8, isi: f64, bui: f64) -> f64 {
    match class {
        1 => ros(C2, isi, bui),
        2 => ros(D1, isi, bui),
        3 => 0.3 * ros(C2, isi, bui) + 0.7 * ros(D1, isi, bui),
        4 => 0.5 * ros(C2, isi, bui) + 0.5 * ros(D1, isi, bui),
        5 => 0.7 * ros(C2, isi, bui) + 0.3 * ros(D1, isi, bui),
        6 => 0.4 * ros(O1A, isi, bui),
        7 => ros(O1A, isi, bui),
        8 => 0.6 * ros(O1A, isi, bui),
        9 => 0.6 * ros(D1, isi, bui),
        _ => 0.0,
    }
}

/// Rapport longueur/largeur de l'ellipse (FBP), borné par `lb_max`. Vent en km/h.
pub fn length_to_breadth(wind_kmh: f64, lb_max: f64) -> f64 {
    (0.936 * (0.2566 * wind_kmh).exp() + 0.461 * (-0.1548 * wind_kmh).exp() - 0.397).clamp(1.0, lb_max)
}

/// Facteur de pente FBP pour une pente montante (en %)
pub fn slope_factor(slope_pct: f64) -> f64 {
    if slope_pct <= 0.0 { 1.0 } else { (3.533 * (slope_pct / 100.0).powf(1.2)).exp().min(6.0) }
}

/// Classe de combustible d'après BD Forêt V2 (libellé du type de formation `tfv` + `essence`).
pub fn from_bdforet(tfv: &str, essence: &str) -> u8 {
    let t = tfv.to_lowercase();
    let e = essence.to_lowercase();
    let has = |s: &str| t.contains(s) || e.contains(s);
    if has("lande") { return 6; }
    if has("sans couvert") { return 6; }
    if has("peupleraie") || has("peuplier") { return 9; }
    if t.contains("feuillus prépondérants et conifères") { return 3; }
    if t.contains("conifères prépondérants et feuillus") { return 5; }
    if has("mixte") { return 4; }
    if has("mélange de pins") || has("pin") || has("conifère") || has("douglas") || has("épicéa") || has("sapin") || has("mélèze") || has("cèdre") { return 1; }
    if has("feuillu") || has("chêne") || has("hêtre") || has("châtaignier") || has("robinier") || has("charme") { return 2; }
    4
}

/// Classe d'après la nature d'`occupation_du_sol` de BD CARTO (hors forêt, couverte par BD Forêt).
pub fn from_bdcarto(nature: &str) -> Option<u8> {
    let n = nature.to_lowercase();
    if n.contains("forêt") { Some(4) }
    else if n.contains("broussaille") { Some(6) }
    else if n.contains("prairie") { Some(7) }
    else if n.contains("vigne") || n.contains("verger") { Some(8) }
    else if n.contains("bâti") || n.contains("activit") || n.contains("eau") || n.contains("carrière") || n.contains("marais") { Some(0) }
    else { None }
}

/// ROS tête tabulé pour une heure : (classe -> m/min)
pub fn table_for(isi: f64, bui: f64) -> [f32; N_FUEL] {
    let mut t = [0f32; N_FUEL];
    for (c, v) in t.iter_mut().enumerate() { *v = head_ros(c as u8, isi, bui) as f32; }
    t
}

/// ISI équivalent (diagnostic) : ISI(FFMC, vent)
pub fn isi_of(ffmc: f64, wind_kmh: f64) -> f64 { fwi::isi(ffmc, wind_kmh) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mapping() {
        assert_eq!(from_bdforet("Forêt fermée de pin sylvestre pur", "Pin sylvestre"), 1);
        assert_eq!(from_bdforet("Forêt fermée de chênes décidus purs", "Chênes décidus"), 2);
        assert_eq!(from_bdforet("Forêt fermée à mélange de feuillus prépondérants et conifères", "Mixte"), 3);
        assert_eq!(from_bdforet("Forêt fermée à mélange de conifères prépondérants et feuillus", "Mixte"), 5);
        assert_eq!(from_bdforet("Lande", "NC"), 6);
        assert_eq!(from_bdforet("Forêt fermée à mélange de feuillus", "Feuillus"), 2);
        assert_eq!(from_bdcarto("Bâti"), Some(0));
    }
    #[test]
    fn ros_monotonic_in_isi() {
        for c in 1..N_FUEL as u8 {
            assert!(head_ros(c, 25.0, 60.0) > head_ros(c, 5.0, 60.0), "classe {c}");
        }
        assert_eq!(head_ros(0, 30.0, 60.0), 0.0);
        // conifères plus rapides que feuillus (FBP)
        assert!(head_ros(1, 20.0, 60.0) > head_ros(2, 20.0, 60.0));
    }
    #[test]
    fn lb_bounds() {
        assert!((length_to_breadth(0.0, 5.0) - 1.0).abs() < 1e-9);
        assert_eq!(length_to_breadth(40.0, 5.0), 5.0);
        assert!(slope_factor(20.0) > slope_factor(5.0) && slope_factor(-5.0) == 1.0);
    }
}
