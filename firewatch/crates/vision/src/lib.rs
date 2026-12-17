//! Détecteur YOLO (ONNX) : letterbox, inférence tract, décodage des sorties YOLOv8/YOLO11 ([1, 4+nc, N]) ou
//! « end-to-end » ([1, N, 6]), NMS par classe, retour aux coordonnées de l'image d'origine.
use anyhow::{anyhow, Context, Result};
use serde::Serialize;
use std::io::Cursor;
use std::time::Instant;
use tract_onnx::prelude::*;

type Runnable = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct Detector {
    model: Runnable,
    /// taille d'entrée du réseau (hauteur, largeur)
    pub input: (usize, usize),
    pub names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Detection { pub x1: f32, pub y1: f32, pub x2: f32, pub y2: f32, pub score: f32, pub class_id: usize, pub name: String }

#[derive(Debug, Clone, Serialize)]
pub struct Detections { pub width: u32, pub height: u32, pub detections: Vec<Detection>, pub elapsed_ms: f64, pub model_input: (usize, usize) }

/// Noms de classes d'après la métadonnée Ultralytics « names » : "{0: 'fire', 1: 'smoke'}"
pub fn parse_names(s: &str) -> Vec<String> {
    let mut out: Vec<(usize, String)> = Vec::new();
    for part in s.trim().trim_start_matches('{').trim_end_matches('}').split(", ") {
        let Some((k, v)) = part.split_once(':') else { continue };
        if let Ok(i) = k.trim().parse::<usize>() { out.push((i, v.trim().trim_matches(|c| c == '\'' || c == '"').to_string())); }
    }
    out.sort_by_key(|p| p.0);
    out.into_iter().map(|p| p.1).collect()
}

/// "[320, 320]" -> (320, 320)
pub fn parse_imgsz(s: &str) -> Option<(usize, usize)> {
    let v: Vec<usize> = s.trim().trim_matches(|c| c == '[' || c == ']' || c == '(' || c == ')').split(',').filter_map(|x| x.trim().parse().ok()).collect();
    match v.as_slice() { [h, w] => Some((*h, *w)), [s] => Some((*s, *s)), _ => None }
}

fn iou(a: &Detection, b: &Detection) -> f32 {
    let (ix1, iy1, ix2, iy2) = (a.x1.max(b.x1), a.y1.max(b.y1), a.x2.min(b.x2), a.y2.min(b.y2));
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Suppression des non-maxima, par classe
pub fn nms(mut dets: Vec<Detection>, iou_thr: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets {
        if keep.iter().all(|k| k.class_id != d.class_id || iou(k, &d) < iou_thr) { keep.push(d); }
    }
    keep
}

impl Detector {
    pub fn from_bytes(onnx: &[u8], names_override: Option<Vec<String>>) -> Result<Detector> {
        let proto = tract_onnx::onnx().proto_model_for_read(&mut Cursor::new(onnx)).context("fichier ONNX illisible")?;
        let meta = |k: &str| proto.metadata_props.iter().find(|p| p.key == k).map(|p| p.value.clone());
        let input = meta("imgsz").and_then(|s| parse_imgsz(&s)).unwrap_or((640, 640));
        let names = names_override.or_else(|| meta("names").map(|s| parse_names(&s))).filter(|n| !n.is_empty())
            .unwrap_or_else(|| vec!["fire".into(), "smoke".into()]);
        // modèles Pyronear : une seule classe « item », qui est la fumée
        let names = if names == ["item"] { vec!["smoke".to_string()] } else { names };
        let model = tract_onnx::onnx().model_for_proto_model(&proto)?
            .with_input_fact(0, f32::fact([1, 3, input.0, input.1]).into())?
            .into_optimized()?.into_runnable()?;
        Ok(Detector { model, input, names })
    }

    pub fn from_path(path: &std::path::Path) -> Result<Detector> {
        Detector::from_bytes(&std::fs::read(path).with_context(|| format!("lecture de {}", path.display()))?, None)
    }

    /// `image` : octets d'un JPEG / PNG / WebP.
    pub fn detect(&self, image: &[u8], conf: f32, iou_thr: f32) -> Result<Detections> {
        let t0 = Instant::now();
        let img = image::load_from_memory(image).context("image illisible (JPEG, PNG ou WebP attendus)")?.to_rgb8();
        let (iw, ih) = (img.width() as f32, img.height() as f32);
        let (h, w) = self.input;
        // letterbox : redimensionnement proportionnel, marges grises (114), comme Ultralytics
        let scale = (w as f32 / iw).min(h as f32 / ih);
        let (nw, nh) = ((iw * scale).round().max(1.0) as u32, (ih * scale).round().max(1.0) as u32);
        let resized = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
        let (pad_x, pad_y) = ((w as u32 - nw) / 2, (h as u32 - nh) / 2);
        let input: Tensor = tract_ndarray::Array4::from_shape_fn((1, 3, h, w), |(_, c, y, x)| {
            let (xx, yy) = (x as i64 - pad_x as i64, y as i64 - pad_y as i64);
            if xx < 0 || yy < 0 || xx >= nw as i64 || yy >= nh as i64 { 114.0 / 255.0 } else { resized.get_pixel(xx as u32, yy as u32)[c] as f32 / 255.0 }
        }).into();
        let out = self.model.run(tvec!(input.into()))?;
        let arr = out[0].to_array_view::<f32>()?;
        let shape = arr.shape().to_vec();
        if shape.len() != 3 { return Err(anyhow!("forme de sortie inattendue : {shape:?}")); }
        let nc = self.names.len();
        let mut dets: Vec<Detection> = Vec::new();
        let name = |c: usize| self.names.get(c).cloned().unwrap_or_else(|| format!("classe {c}"));
        let unletter = |x: f32, y: f32| (((x - pad_x as f32) / scale).clamp(0.0, iw), ((y - pad_y as f32) / scale).clamp(0.0, ih));
        let channels_first = shape[1] < shape[2];
        if channels_first && shape[1] >= 4 + nc.min(1) {
            // [1, 4+nc, N] : cx, cy, w, h puis un score par classe
            let (rows, n) = (shape[1], shape[2]);
            let nc_out = rows - 4;
            for a in 0..n {
                let (mut best, mut cls) = (0.0f32, 0usize);
                for c in 0..nc_out { let s = arr[[0, 4 + c, a]]; if s > best { best = s; cls = c; } }
                if best < conf { continue; }
                let (cx, cy, bw, bh) = (arr[[0, 0, a]], arr[[0, 1, a]], arr[[0, 2, a]], arr[[0, 3, a]]);
                let (x1, y1) = unletter(cx - bw / 2.0, cy - bh / 2.0);
                let (x2, y2) = unletter(cx + bw / 2.0, cy + bh / 2.0);
                dets.push(Detection { x1, y1, x2, y2, score: best, class_id: cls, name: name(cls) });
            }
        } else if shape[2] == 6 {
            // [1, N, 6] « end-to-end » : x1, y1, x2, y2, score, classe (déjà sans NMS)
            for a in 0..shape[1] {
                let s = arr[[0, a, 4]];
                if s < conf { continue; }
                let (x1, y1) = unletter(arr[[0, a, 0]], arr[[0, a, 1]]);
                let (x2, y2) = unletter(arr[[0, a, 2]], arr[[0, a, 3]]);
                let cls = arr[[0, a, 5]] as usize;
                dets.push(Detection { x1, y1, x2, y2, score: s, class_id: cls, name: name(cls) });
            }
        } else {
            return Err(anyhow!("format de sortie YOLO non pris en charge : {shape:?}"));
        }
        Ok(Detections { width: iw as u32, height: ih as u32, detections: nms(dets, iou_thr), elapsed_ms: t0.elapsed().as_secs_f64() * 1e3, model_input: self.input })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn d(x1: f32, y1: f32, x2: f32, y2: f32, s: f32, c: usize) -> Detection { Detection { x1, y1, x2, y2, score: s, class_id: c, name: String::new() } }

    #[test]
    fn metadata_parsing() {
        assert_eq!(parse_names("{0: 'fire', 1: 'smoke'}"), vec!["fire", "smoke"]);
        assert_eq!(parse_names("{1: 'smoke', 0: 'fire'}"), vec!["fire", "smoke"]);
        assert_eq!(parse_imgsz("[320, 320]"), Some((320, 320)));
        assert_eq!(parse_imgsz("640"), Some((640, 640)));
    }

    #[test]
    fn nms_is_per_class() {
        let v = vec![d(0., 0., 10., 10., 0.9, 0), d(1., 1., 10., 10., 0.8, 0), d(1., 1., 10., 10., 0.7, 1), d(50., 50., 60., 60., 0.6, 0)];
        let k = nms(v, 0.5);
        assert_eq!(k.len(), 3, "le doublon de même classe est supprimé, pas celui d'une autre classe");
        assert!(k.iter().any(|x| x.class_id == 1) && k[0].score == 0.9);
    }

    /// Test d'intégration : actif seulement si un modèle et une image sont fournis (FW_TEST_MODEL, FW_TEST_IMAGE).
    #[test]
    fn real_model_if_available() {
        let (Ok(m), Ok(i)) = (std::env::var("FW_TEST_MODEL"), std::env::var("FW_TEST_IMAGE")) else { return };
        let det = Detector::from_path(std::path::Path::new(&m)).unwrap();
        let r = det.detect(&std::fs::read(i).unwrap(), 0.25, 0.5).unwrap();
        println!("{} détections en {:.0} ms : {:?}", r.detections.len(), r.elapsed_ms, r.detections);
        assert!(r.width > 0);
    }
}
