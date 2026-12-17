//! Grille régulière alignée sur lon/lat (cellules carrées en mètres) et rastérisation de polygones.
use crate::geo::{m_per_deg_lon, M_PER_DEG_LAT};
use serde::Serialize;
use serde_json::Value;

#[derive(Clone, Debug, Serialize)]
pub struct Domain {
    pub lon_min: f64, pub lon_max: f64, pub lat_min: f64, pub lat_max: f64,
    pub cell_m: f64, pub nx: usize, pub ny: usize, pub dlon: f64, pub dlat: f64,
}

impl Domain {
    pub fn new(lon_min: f64, lon_max: f64, lat_min: f64, lat_max: f64, cell_m: f64) -> Domain {
        let lat0 = (lat_min + lat_max) / 2.0;
        let dlon = cell_m / m_per_deg_lon(lat0);
        let dlat = cell_m / M_PER_DEG_LAT;
        let nx = ((lon_max - lon_min) / dlon).round().max(1.0) as usize;
        let ny = ((lat_max - lat_min) / dlat).round().max(1.0) as usize;
        Domain { lon_min, lon_max: lon_min + nx as f64 * dlon, lat_min, lat_max: lat_min + ny as f64 * dlat, cell_m, nx, ny, dlon, dlat }
    }
    pub fn len(&self) -> usize { self.nx * self.ny }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// centre de la cellule (col,row) ; la ligne 0 est au nord (orientation d'une image)
    pub fn lonlat(&self, col: usize, row: usize) -> (f64, f64) {
        (self.lon_min + (col as f64 + 0.5) * self.dlon, self.lat_max - (row as f64 + 0.5) * self.dlat)
    }
    pub fn cell_of(&self, lon: f64, lat: f64) -> Option<(usize, usize)> {
        let c = ((lon - self.lon_min) / self.dlon).floor();
        let r = ((self.lat_max - lat) / self.dlat).floor();
        if c < 0.0 || r < 0.0 || c >= self.nx as f64 || r >= self.ny as f64 { None } else { Some((c as usize, r as usize)) }
    }
    pub fn idx(&self, col: usize, row: usize) -> usize { row * self.nx + col }
    pub fn cell_ha(&self) -> f64 { self.cell_m * self.cell_m / 10_000.0 }
}

#[derive(Clone, Debug)]
pub struct Poly {
    /// anneau extérieur puis trous, en [lon, lat]
    pub rings: Vec<Vec<[f64; 2]>>,
    pub bbox: [f64; 4],
}

impl Poly {
    pub fn new(rings: Vec<Vec<[f64; 2]>>) -> Poly {
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for r in &rings { for p in r { b[0] = b[0].min(p[0]); b[1] = b[1].min(p[1]); b[2] = b[2].max(p[0]); b[3] = b[3].max(p[1]); } }
        Poly { rings, bbox: b }
    }
}

fn ring_from(v: &Value) -> Vec<[f64; 2]> {
    v.as_array().map(|a| a.iter().filter_map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?])).collect()).unwrap_or_default()
}

/// Polygones d'une collection GeoJSON, étiquetés par `label(properties)` ; `None` ignore l'objet.
pub fn polys_from_geojson<T>(fc: &Value, mut label: impl FnMut(&Value) -> Option<T>) -> Vec<(Poly, T)>
where T: Clone {
    let mut out = Vec::new();
    for f in fc["features"].as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
        let Some(l) = label(&f["properties"]) else { continue };
        let g = &f["geometry"];
        let coords = &g["coordinates"];
        match g["type"].as_str() {
            Some("Polygon") => {
                let rings: Vec<_> = coords.as_array().map(|a| a.iter().map(ring_from).collect()).unwrap_or_default();
                if !rings.is_empty() { out.push((Poly::new(rings), l.clone())); }
            }
            Some("MultiPolygon") => {
                for poly in coords.as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
                    let rings: Vec<_> = poly.as_array().map(|a| a.iter().map(ring_from).collect()).unwrap_or_default();
                    if !rings.is_empty() { out.push((Poly::new(rings), l.clone())); }
                }
            }
            _ => {}
        }
    }
    out
}

/// Remplit `buf` (taille nx*ny) avec la valeur de chaque polygone, par balayage de lignes (parité paire-impaire).
pub fn rasterize<T: Copy>(d: &Domain, items: &[(Poly, T)], buf: &mut [T]) {
    let mut xs: Vec<f64> = Vec::with_capacity(64);
    for (poly, val) in items {
        let b = poly.bbox;
        if b[2] < d.lon_min || b[0] > d.lon_max || b[3] < d.lat_min || b[1] > d.lat_max { continue; }
        let r0 = (((d.lat_max - b[3]) / d.dlat).floor().max(0.0)) as usize;
        let r1 = (((d.lat_max - b[1]) / d.dlat).ceil().min(d.ny as f64)) as usize;
        for row in r0..r1 {
            let y = d.lat_max - (row as f64 + 0.5) * d.dlat;
            xs.clear();
            for ring in &poly.rings {
                let n = ring.len();
                for i in 0..n {
                    let (p, q) = (ring[i], ring[(i + 1) % n]);
                    if (p[1] <= y) != (q[1] <= y) { xs.push(p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1])); }
                }
            }
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            for pair in xs.chunks_exact(2) {
                let c0 = (((pair[0] - d.lon_min) / d.dlon - 0.5).ceil().max(0.0)) as usize;
                let c1 = (((pair[1] - d.lon_min) / d.dlon - 0.5).ceil().min(d.nx as f64)) as usize;
                for col in c0..c1 { buf[row * d.nx + col] = *val; }
            }
        }
    }
}

/// Rééchantillonnage bilinéaire d'un MNT (grille src alignée lon/lat, ligne 0 au nord) sur le domaine.
pub fn resample_bilinear(src: &[f32], src_dom: &Domain, dst: &Domain) -> Vec<f32> {
    let mut out = vec![0f32; dst.len()];
    for row in 0..dst.ny {
        for col in 0..dst.nx {
            let (lon, lat) = dst.lonlat(col, row);
            let fx = ((lon - src_dom.lon_min) / src_dom.dlon - 0.5).clamp(0.0, (src_dom.nx - 1) as f64);
            let fy = ((src_dom.lat_max - lat) / src_dom.dlat - 0.5).clamp(0.0, (src_dom.ny - 1) as f64);
            let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(src_dom.nx - 1), (y0 + 1).min(src_dom.ny - 1));
            let (tx, ty) = ((fx - x0 as f64) as f32, (fy - y0 as f64) as f32);
            let g = |c: usize, r: usize| src[r * src_dom.nx + c];
            out[row * dst.nx + col] = (g(x0, y0) * (1.0 - tx) + g(x1, y0) * tx) * (1.0 - ty) + (g(x0, y1) * (1.0 - tx) + g(x1, y1) * tx) * ty;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn square_with_hole() {
        let d = Domain::new(0.0, 0.01, 48.0, 48.01, 20.0);   // maille fine : l'erreur d'aire reste faible
        let outer = vec![[0.002, 48.002], [0.008, 48.002], [0.008, 48.008], [0.002, 48.008]];
        let hole = vec![[0.004, 48.004], [0.006, 48.004], [0.006, 48.006], [0.004, 48.006]];
        let mut buf = vec![0u8; d.len()];
        rasterize(&d, &[(Poly::new(vec![outer, hole]), 7u8)], &mut buf);
        let (c, r) = d.cell_of(0.003, 48.003).unwrap();
        assert_eq!(buf[d.idx(c, r)], 7);
        let (c, r) = d.cell_of(0.005, 48.005).unwrap();
        assert_eq!(buf[d.idx(c, r)], 0, "le trou doit rester vide");
        let (c, r) = d.cell_of(0.0005, 48.0005).unwrap();
        assert_eq!(buf[d.idx(c, r)], 0);
        // aire ≈ (0.006*0.006 deg²) moins le trou, en hectares
        let ha = buf.iter().filter(|&&v| v == 7).count() as f64 * d.cell_ha();
        let expect = (0.006 * m_per_deg_lon(48.005) * 0.006 * M_PER_DEG_LAT - 0.002 * m_per_deg_lon(48.005) * 0.002 * M_PER_DEG_LAT) / 10_000.0;
        // l'alignement des centres de cellules donne jusqu'à ±1 cellule par bord
        assert!((ha - expect).abs() / expect < 0.10, "{ha} vs {expect}");
    }
    #[test]
    fn domain_roundtrip() {
        let d = Domain::new(2.3, 2.82, 48.22, 48.52, 100.0);
        let (lon, lat) = d.lonlat(10, 20);
        assert_eq!(d.cell_of(lon, lat), Some((10, 20)));
    }
}
