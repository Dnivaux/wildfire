#!/usr/bin/env python3
"""Précision et rappel d'un YOLO entraîné selon le seuil de confiance, par boîte ET par image, sur le jeu de test.

Les métriques d'Ultralytics (précision, rappel, mAP) sont comptées PAR BOÎTE, au seuil qui maximise le F1. Pour une alerte,
la question est « cette image contient-elle du feu / de la fumée ? » : on la mesure aussi par image (une image est positive
si elle a au moins une boîte annotée de la classe, prédite positive si une boîte de la classe dépasse le seuil).

    python python/eval_thresholds.py runs/yolo11s_dfire/weights/best.pt datasets/dfire_yolo/data_portable.yaml --device cpu
Sortie : results/train/thresholds_<nom du run>.json
"""
import argparse, json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def at_precision(p, r, conf, target):
    """Plus petit seuil dont la précision atteint la cible (rappel maximal à cette précision)."""
    ok = np.flatnonzero(p >= target)
    if not len(ok):
        return None
    i = ok[0]
    return {"conf": round(float(conf[i]), 3), "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    import yaml
    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = model.names
    run = Path(a.weights).parents[1].name
    out = {"weights": a.weights, "split": a.split, "box": {}, "image": {}}

    # 1. par boîte : courbes précision / rappel d'Ultralytics (IoU 0,5) en fonction du seuil
    m = model.val(data=a.data, split=a.split, imgsz=a.imgsz, device=a.device, plots=False, verbose=False)
    conf = np.asarray(m.box.px)
    for k, c in enumerate(m.box.ap_class_index):
        p, r = np.asarray(m.box.p_curve[k]), np.asarray(m.box.r_curve[k])
        out["box"][names[int(c)]] = {t: at_precision(p, r, conf, t) for t in (0.8, 0.85, 0.9, 0.95)}

    # 2. par image : score maximal par classe et par image
    cfg = yaml.safe_load(Path(a.data).read_text())
    img_dir = Path(cfg[a.split])
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    lab_dir = img_dir.parent / "labels"
    nc = len(names)
    truth = np.zeros((len(imgs), nc), bool)
    score = np.zeros((len(imgs), nc))
    for i, f in enumerate(imgs):
        lab = lab_dir / f"{f.stem}.txt"
        if lab.exists():
            for line in lab.read_text().split("\n"):
                if line.strip():
                    truth[i, int(line.split()[0])] = True
    for b0 in range(0, len(imgs), 32):  # une liste passée d'un bloc à predict forme un seul lot : mémoire GPU saturée
        chunk = [str(f) for f in imgs[b0:b0 + 32]]
        for j, res in enumerate(model.predict(chunk, imgsz=a.imgsz, conf=0.01, device=a.device, verbose=False)):
            for c, s in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                score[b0 + j, int(c)] = max(score[b0 + j, int(c)], s)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)

    def curve(t, s):
        pred = s[:, None] >= grid[None]
        tp = (pred & t[:, None]).sum(0)
        fp = (pred & ~t[:, None]).sum(0)
        p = np.where(tp + fp > 0, tp / np.maximum(1, tp + fp), 1.0)
        r = tp / max(1, t.sum())
        return p, r

    classes = {names[c]: (truth[:, c], score[:, c]) for c in range(nc)}
    classes["feu ou fumée"] = (truth.any(1), score.max(1))
    for n, (t, s) in classes.items():
        p, r = curve(t, s)
        f1 = 2 * p * r / np.maximum(1e-9, p + r)
        b = int(np.argmax(f1))
        out["image"][n] = {"positives": int(t.sum()), "negatives": int((~t).sum()),
                           "best_f1": {"conf": float(grid[b]), "precision": round(float(p[b]), 4), "recall": round(float(r[b]), 4), "f1": round(float(f1[b]), 4)},
                           **{f"precision_{int(x * 100)}": at_precision(p, r, grid, x) for x in (0.9, 0.95)}}
    path = ROOT / "results/train" / f"thresholds_{run}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
