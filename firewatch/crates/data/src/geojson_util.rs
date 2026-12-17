//! Allègement de GeoJSON : arrondi des coordonnées, simplification de Douglas-Peucker, propriétés réduites.
use serde_json::{json, Value};

fn perp_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    if dx == 0.0 && dy == 0.0 { return (p[0] - a[0]).hypot(p[1] - a[1]); }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    (p[0] - (a[0] + t * dx)).hypot(p[1] - (a[1] + t * dy))
}

pub fn rdp(pts: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    if pts.len() < 3 { return pts.to_vec(); }
    let mut keep = vec![false; pts.len()];
    keep[0] = true; keep[pts.len() - 1] = true;
    let mut stack = vec![(0usize, pts.len() - 1)];
    while let Some((i, j)) = stack.pop() {
        let (mut dmax, mut idx) = (0.0, 0);
        for k in i + 1..j { let d = perp_dist(pts[k], pts[i], pts[j]); if d > dmax { dmax = d; idx = k; } }
        if dmax > tol { keep[idx] = true; stack.push((i, idx)); stack.push((idx, j)); }
    }
    pts.iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| *p).collect()
}

fn round(x: f64, nd: i32) -> f64 { let m = 10f64.powi(nd); (x * m).round() / m }

fn line(v: &Value, tol: f64, closed: bool) -> Value {
    let pts: Vec<[f64; 2]> = v.as_array().map(|a| a.iter().filter_map(|p| Some([p.get(0)?.as_f64()?, p.get(1)?.as_f64()?])).collect()).unwrap_or_default();
    let mut s = rdp(&pts, tol);
    if closed && s.len() < 4 { s = pts; }
    Value::Array(s.iter().map(|p| json!([round(p[0], 5), round(p[1], 5)])).collect())
}

/// Collection allégée : seules `keep` propriétés (renommées), géométrie simplifiée (tolérance en degrés).
pub fn slim(fc: &Value, keep: &[(&str, &str)], tol: f64) -> Value {
    let mut out = Vec::new();
    for f in fc["features"].as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
        let g = &f["geometry"];
        let geom = match g["type"].as_str() {
            Some("LineString") => json!({"type":"LineString","coordinates": line(&g["coordinates"], tol, false)}),
            Some("MultiLineString") => json!({"type":"MultiLineString","coordinates": g["coordinates"].as_array().unwrap_or(&vec![]).iter().map(|l| line(l, tol, false)).collect::<Vec<_>>()}),
            Some("Polygon") => json!({"type":"Polygon","coordinates": g["coordinates"].as_array().unwrap_or(&vec![]).iter().map(|r| line(r, tol, true)).collect::<Vec<_>>()}),
            Some("MultiPolygon") => json!({"type":"MultiPolygon","coordinates": g["coordinates"].as_array().unwrap_or(&vec![]).iter().map(|p| Value::Array(p.as_array().unwrap_or(&vec![]).iter().map(|r| line(r, tol, true)).collect())).collect::<Vec<_>>()}),
            _ => continue,
        };
        let mut props = serde_json::Map::new();
        for (from, to) in keep { if let Some(v) = f["properties"].get(*from) { props.insert((*to).to_string(), v.clone()); } }
        out.push(json!({"type":"Feature","geometry":geom,"properties":Value::Object(props)}));
    }
    json!({"type":"FeatureCollection","features":out})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rdp_keeps_corners() {
        let pts = [[0.0, 0.0], [1.0, 0.001], [2.0, 0.0], [2.0, 2.0]];
        let s = rdp(&pts, 0.01);
        assert_eq!(s.len(), 3);
        assert_eq!(s[0], [0.0, 0.0]);
        assert_eq!(*s.last().unwrap(), [2.0, 2.0]);
    }
}
