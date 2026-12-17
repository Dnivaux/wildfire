//! Géométrie sphérique simple (précise à mieux que 0,1 % sur quelques dizaines de km).
pub const M_PER_DEG_LAT: f64 = 111_320.0;

pub fn m_per_deg_lon(lat: f64) -> f64 { M_PER_DEG_LAT * lat.to_radians().cos() }

/// Distance approchée en mètres (projection équirectangulaire locale)
pub fn dist_m(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let lat = (lat1 + lat2) / 2.0;
    let dx = (lon2 - lon1) * m_per_deg_lon(lat);
    let dy = (lat2 - lat1) * M_PER_DEG_LAT;
    dx.hypot(dy)
}

/// Cap en degrés (0 = nord, 90 = est) du point 1 vers le point 2
pub fn bearing_deg(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let (f1, f2, dl) = (lat1.to_radians(), lat2.to_radians(), (lon2 - lon1).to_radians());
    let y = dl.sin() * f2.cos();
    let x = f1.cos() * f2.sin() - f1.sin() * f2.cos() * dl.cos();
    (y.atan2(x).to_degrees() + 360.0) % 360.0
}

/// Point atteint depuis (lon,lat) en allant `d_m` mètres vers le cap `brg` (degrés)
pub fn destination(lon: f64, lat: f64, brg: f64, d_m: f64) -> (f64, f64) {
    let b = brg.to_radians();
    (lon + d_m * b.sin() / m_per_deg_lon(lat), lat + d_m * b.cos() / M_PER_DEG_LAT)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basics() {
        let d = dist_m(2.5585, 48.3835, 2.6979, 48.4074);
        assert!((d - 10_600.0).abs() < 300.0, "{d}");
        let b = bearing_deg(2.5585, 48.3835, 2.6979, 48.4074);
        assert!((b - 75.0).abs() < 3.0, "{b}");
        let (lo, la) = destination(2.5585, 48.3835, 90.0, 1000.0);
        assert!((dist_m(2.5585, 48.3835, lo, la) - 1000.0).abs() < 1.0);
    }
}
