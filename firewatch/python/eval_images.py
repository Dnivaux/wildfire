#!/usr/bin/env python3
"""Évaluation par image sur la vigie Pyronear de la Croix d'Augas, forêt de Fontainebleau (python/test_data.py fontainebleau).

Vérité terrain : boîtes de fumée annotées par Pyronear (format YOLO). Une image est « positive » si elle a au moins une boîte.
Mesures par image : détection (au moins une boîte prédite), localisation (centre d'une prédiction dans la boîte annotée
élargie de 50 %), fausses détections sur les images sans fumée annotée ; végétation (ADE20K) par image.

Détecteurs :
  - YOLO ONNX (défaut : models/pyronear_yolo11s_v8.1.onnx, entraîné par Pyronear sur ses vigies : les images de la
    Croix d'Augas ont pu servir à son entraînement, le résultat est donc probablement optimiste) ;
  - SAM 3.1, invite « smoke », image entière ou découpée en 3 tuiles (option --sam).

    python python/eval_images.py --sam
Sorties : results/eval_fontainebleau.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_video import Yolo  # noqa: E402


def yolo_boxes(y: Yolo, img: Image.Image, conf: float):
    """Boîtes normalisées (cx, cy) au-dessus du seuil, pour la classe unique ou « smoke »."""
    s = y.size
    k = s / max(img.size)
    w, h = round(img.width * k), round(img.height * k)
    canvas = Image.new("RGB", (s, s), (114, 114, 114))
    ox, oy = (s - w) // 2, (s - h) // 2
    canvas.paste(img.resize((w, h), Image.BILINEAR), (ox, oy))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    out = y.s.run(None, {y.s.get_inputs()[0].name: x})[0][0]
    cls = out[4:]
    ci = [i for i, n in y.names.items() if n in ("smoke", "item")] or [0]
    sc = cls[ci].max(0)
    keep = sc >= conf
    cx = (out[0][keep] - ox) / k / img.width
    cy = (out[1][keep] - oy) / k / img.height
    return list(zip(cx, cy, sc[keep]))


def located(dets, gts):
    return any(abs(d[0] - g[0]) <= 0.75 * g[2] and abs(d[1] - g[1]) <= 0.75 * g[3] for d in dets for g in gts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/test/fontainebleau"))
    ap.add_argument("--model", default=str(ROOT / "models/pyronear_yolo11s_v8.1.onnx"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sam", action="store_true")
    ap.add_argument("--veg", action="store_true", help="part de végétation ADE20K par image")
    ap.add_argument("--out", default=str(ROOT / "results/eval_fontainebleau.json"), help="fichier JSON de sortie")
    a = ap.parse_args()
    frames = sorted(Path(a.data).glob("azimut_*/frames/*.jpg"))
    gt = {}
    for f in frames:
        lab = f.parent.parent / "labels" / (f.stem + ".txt")
        gt[f] = [list(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
    y = Yolo(Path(a.model))
    sam = veg = None
    if a.sam:
        from sam31 import Sam31
        sam = Sam31(prob_thresh=0.3)
    if a.veg:
        from vegetation_seg import VegetationSeg
        veg = VegetationSeg()

    stats = {k: {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "located": 0} for k in ["yolo"] + (["sam3.1", "sam3.1_tiles3"] if sam else [])}
    vegs, t_yolo, scores = [], 0.0, []
    for f in frames:
        img = Image.open(f).convert("RGB")
        g = gt[f]
        t0 = time.time()
        low = yolo_boxes(y, img, min(0.05, a.conf))
        t_yolo += time.time() - t0
        res = {"yolo": [d for d in low if d[2] >= a.conf]}
        scores.append((max([d[2] for d in low] or [0.0]), bool(g)))
        if sam:
            full = sam.segment_image(img, "smoke")
            def centers(objs, x0=0, w=img.width):
                out = []
                for o in objs:
                    ys, xs = np.nonzero(o["mask"])
                    if len(xs):
                        out.append(((x0 + xs.mean() * w / o["mask"].shape[1]) / img.width, ys.mean() / o["mask"].shape[0], o["score"]))
                return out
            res["sam3.1"] = centers(full)
            tiles, W3 = [], img.width // 3
            for i in range(3):
                x0, x1 = max(0, i * W3 - 40), min(img.width, (i + 1) * W3 + 40)
                tiles += centers(sam.segment_image(img.crop((x0, 0, x1, img.height)), "smoke"), x0, x1 - x0)
            res["sam3.1_tiles3"] = tiles
        if veg:
            vegs.append(veg.analyze(img)["fractions"]["vegetation"])
        for k, dets in res.items():
            s = stats[k]
            if g:
                s["tp" if dets else "fn"] += 1
                s["located"] += located(dets, g)
            else:
                s["fp" if dets else "tn"] += 1
    out = {"dataset": "Pyronear Pyro25, vigie de la Croix d'Augas (forêt de Fontainebleau)", "images": len(frames),
           "with_smoke": sum(bool(v) for v in gt.values()), "yolo_model": Path(a.model).name, "conf": a.conf,
           "yolo_ms_per_image_cpu": 1e3 * t_yolo / len(frames), "detectors": {}}
    for k, s in stats.items():
        pos, neg = s["tp"] + s["fn"], s["fp"] + s["tn"]
        out["detectors"][k] = {**s, "recall": s["tp"] / max(1, pos), "localized_recall": s["located"] / max(1, pos), "false_positive_rate": s["fp"] / max(1, neg)}
    # précision et rappel PAR IMAGE selon le seuil (une image est positive si une boîte dépasse le seuil)
    sc, ps = np.array([v for v, _ in scores]), np.array([q for _, q in scores])
    out["yolo_thresholds"] = []
    for t in (0.25, 0.35, 0.45, 0.55, 0.65):
        tp, fp = int(((sc >= t) & ps).sum()), int(((sc >= t) & ~ps).sum())
        out["yolo_thresholds"].append({"conf": t, "tp": tp, "fp": fp, "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, ps.sum()), 4)})
    if vegs:
        out["vegetation_fraction"] = {"mean": float(np.mean(vegs)), "min": float(np.min(vegs)), "max": float(np.max(vegs))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
