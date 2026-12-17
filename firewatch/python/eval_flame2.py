#!/usr/bin/env python3
"""Évaluation RGB + thermique sur FLAME 2 (python/test_data.py flame2 --pair 6 et --pair 2).

Vérité terrain FLAME 2 (raw/frame_pair_labels.txt) : les paires 1 et 2 sont filmées avant l'allumage (aucun feu : témoins),
les paires 3 à 7 pendant le brûlage (feu visible en RGB ou en thermique sur toutes les images).
Le seuil de la règle « compacte » a été choisi sur les paires 6 et 2 (réglage) ; les paires 7 et 1 servent de test.

Mesures par image, une image toutes les --every secondes :
  - RGB, SAM 3.1 (invites « fire » et « smoke », score >= --conf) : feu ou fumée détecté ;
  - thermique : part de pixels dont le canal vert de la palette dépasse --hot-thr ;
      règle « large » : point chaud si cette part >= 0,2 % ;
      règle « compacte » (celle de l'application) : entre 0,2 % et 5 %. La caméra étale sa palette entre le plus froid et
      le plus chaud de la scène : avec un feu, seules les flammes atteignent le haut de la palette ; sans feu, un grand
      pan de sol chauffé l'atteint ;
  - fusion : les deux à la fois (alerte RGB confirmée par le thermique).
Taux de détection sur la paire 6, taux de fausses alarmes sur la paire 2.

Limite : la vidéo thermique est en fausses couleurs à échelle automatique (pas de température) ; « chaud » est relatif
à la scène. Une caméra radiométrique (FLAME 3 : °C par pixel) permettrait un seuil absolu.

    python python/eval_flame2.py
Sortie : results/eval_flame2.json
"""
import argparse, json, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
HOT_MIN, HOT_MAX = 0.002, 0.05
PAIRS = [(6, "feu", "réglage"), (2, "aucun feu (avant allumage)", "réglage"), (7, "feu", "test"), (1, "aucun feu (avant allumage)", "test")]


def frames(mp4: Path, every: float, d: Path, width: int | None = None):
    vf = f"fps=1/{every}" + (f",scale={width}:-2" if width else "")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf", vf, str(d / "%05d.png")], check=True)
    return sorted(d.glob("*.png"))


def thermal_hot(img: Image.Image, thr: int) -> float:
    g = np.asarray(img.convert("RGB").resize((320, round(img.height * 320 / img.width))))[..., 1]
    return float((g >= thr).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/test/flame2"))
    ap.add_argument("--every", type=float, default=2.0, help="une image toutes les N secondes")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--hot-thr", type=int, default=160)
    a = ap.parse_args()
    from sam31 import Sam31
    sam = Sam31(prob_thresh=0.3)
    out = {"dataset": "FLAME 2 (Hopkins et al., IEEE Access 2022), CC BY 4.0", "every_s": a.every, "sam_conf": a.conf,
           "thermal_rules": {"large": f"canal vert >= {a.hot_thr} sur >= {HOT_MIN * 100:.1f} % des pixels",
                             "compacte": f"canal vert >= {a.hot_thr} sur {HOT_MIN * 100:.1f} à {HOT_MAX * 100:.0f} % des pixels"}, "pairs": {}}
    for pair, truth, role in PAIRS:
        d = Path(a.data) / f"pair{pair}"
        if not d.exists():
            print(f"paire {pair} absente : python python/test_data.py flame2 --pair {pair}"); continue
        with tempfile.TemporaryDirectory() as td:
            rgb_d, ir_d = Path(td, "rgb"), Path(td, "ir"); rgb_d.mkdir(); ir_d.mkdir()
            rgb = frames(d / f"flame2_pair{pair}_rgb.mp4", a.every, rgb_d)
            ir = frames(d / f"flame2_pair{pair}_ir.mp4", a.every, ir_d)
            n = min(len(rgb), len(ir)); rows = []; t0 = time.time()
            for i in range(n):
                img = Image.open(rgb[i]).convert("RGB")
                sc = {p: max([o["score"] for o in sam.segment_image(img, p)] or [0.0]) for p in ("fire", "smoke")}
                hot = thermal_hot(Image.open(ir[i]), a.hot_thr)
                rows.append({"t_s": i * a.every, "fire": sc["fire"], "smoke": sc["smoke"], "hot_frac": hot})
            rgb_pos = [r["fire"] >= a.conf or r["smoke"] >= a.conf for r in rows]
            th_large = [r["hot_frac"] >= HOT_MIN for r in rows]
            th_pos = [HOT_MIN <= r["hot_frac"] <= HOT_MAX for r in rows]
            rate = lambda v: float(np.mean(v)) if v else 0.0
            out["pairs"][f"pair{pair}"] = {
                "truth": truth, "role": role, "images": n, "sam_s_per_image": (time.time() - t0) / max(1, n),
                "rgb_fire_or_smoke": rate(rgb_pos), "rgb_fire": rate([r["fire"] >= a.conf for r in rows]),
                "thermal_large": rate(th_large), "thermal_compact": rate(th_pos),
                "both": rate([x and y for x, y in zip(rgb_pos, th_pos)]), "either": rate([x or y for x, y in zip(rgb_pos, th_pos)]),
                "hot_frac_median": float(np.median([r["hot_frac"] for r in rows])), "frames": rows}
            print(pair, {k: v for k, v in out["pairs"][f"pair{pair}"].items() if k != "frames"})
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/eval_flame2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
