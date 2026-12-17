//! fw-detect <modele.onnx> <image> [conf] : affiche les détections au format JSON
use anyhow::Result;
use firewatch_vision::Detector;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 { eprintln!("usage : fw-detect <modele.onnx> <image> [seuil=0.25]"); return Ok(()); }
    let det = Detector::from_path(std::path::Path::new(&a[1]))?;
    eprintln!("modèle chargé : entrée {:?}, classes {:?}", det.input, det.names);
    let conf: f32 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.25);
    let r = det.detect(&std::fs::read(&a[2])?, conf, 0.5)?;
    eprintln!("{}x{} px, {} détection(s), {:.0} ms", r.width, r.height, r.detections.len(), r.elapsed_ms);
    println!("{}", serde_json_pretty(&r));
    Ok(())
}

fn serde_json_pretty(r: &firewatch_vision::Detections) -> String {
    r.detections.iter().map(|d| format!("{:6} {:.2}  [{:.0}, {:.0}, {:.0}, {:.0}]", d.name, d.score, d.x1, d.y1, d.x2, d.y2)).collect::<Vec<_>>().join("\n")
}
