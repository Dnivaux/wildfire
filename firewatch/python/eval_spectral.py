#!/usr/bin/env python3
"""Analyse spectrale RGB d'une vidéo classique : couleur et scintillement des flammes (même algorithme que l'application).

Une vidéo ordinaire n'a que trois bandes larges du visible (rouge, vert, bleu) : ni proche infrarouge ni thermique.
On en tire deux informations :
  1. la couleur : pixels rouge-orangé, saturés et lumineux (R >= G > B, max >= 170, saturation >= 0,25, R - B >= 40),
     présents sur au moins 10 % des images de la fenêtre ;
  2. le spectre temporel : sur une fenêtre de 2,4 s d'images consécutives, transformée de Fourier de la luminance de
     chaque pixel (tendance retirée, fenêtre de Hann). Une flamme scintille entre 1,5 et 12 Hz (Töreyin et al., 2006) :
     énergie dans cette bande au-dessus de 8 niveaux de gris et au moins 50 % de l'énergie des variations.
Une fenêtre est « flamme » si au moins 0,3 % des pixels réunissent couleur et scintillement.

Hypothèses : caméra fixe, au moins 10 images/s (sinon la bande 1,5-12 Hz n'est pas observable).

    python python/test_data.py visifire && python python/eval_spectral.py
Sortie : results/eval_spectral.json
"""
import argparse, json, subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = 320
FLAME_MIN = 0.003


def probe(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,r_frame_rate",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip().split(",")
    return int(o[0]), int(o[1]), float(Fraction(o[2]))


def frames(path, w, h, seconds=None):
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path)] + (["-t", str(seconds)] if seconds else []) + \
          ["-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    a = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8)
    n = len(a) // (w * h * 3)
    return a[: n * w * h * 3].reshape(n, h, w, 3).astype(np.float32)


def window_stats(v, fps):
    """v : (N, H, W, 3) images consécutives. Renvoie parts de pixels flamme, scintillants, couleur flamme."""
    n = len(v)
    r, g, b = v[..., 0], v[..., 1], v[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    y = y - y.mean(0)
    tt = np.arange(n) - (n - 1) / 2
    y = y - ((y * tt[:, None, None]).sum(0) / (tt ** 2).sum()) * tt[:, None, None]
    win = np.hanning(n)
    p = np.abs(np.fft.rfft(y * win[:, None, None], axis=0)) ** 2
    f = np.fft.rfftfreq(n, 1 / fps)
    band = p[(f >= 1.5) & (f <= min(12, fps / 2 - 0.3))].sum(0)
    tot = p[f > 0.3].sum(0) + 1e-6
    amp = np.sqrt(band / (win ** 2).sum())
    flick = (amp > 8) & (band / tot > 0.5)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-6)
    color = ((r >= g) & (g > b) & (mx >= 170) & (sat >= 0.25) & ((r - b) >= 40)).mean(0) >= 0.1
    return float((flick & color).mean()), float(flick.mean()), float(color.mean())


def analyse(path, seconds=None):
    w0, h0, fps = probe(path)
    h = int(round(h0 * W / w0 / 2)) * 2
    v = frames(path, W, h, seconds)
    n = min(64, int(round(fps * 2.4)) // 2 * 2)
    wins = [window_stats(v[i:i + n], fps) for i in range(0, len(v) - n + 1, n)]
    flame = [x[0] for x in wins]
    return {"fps": fps, "windows": len(wins), "flame_window_rate": float(np.mean([x >= FLAME_MIN for x in flame])) if wins else None,
            "flame_frac_median": float(np.median(flame)) if wins else None, "flame_frac_max": float(max(flame)) if wins else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/test"))
    a = ap.parse_args()
    data = Path(a.data)
    out = {"method": "couleur flamme et scintillement 1,5-12 Hz, fenêtres de 2,4 s, seuil 0,3 % des pixels", "clips": []}
    man = data / "visifire/manifest.json"
    if man.exists():
        for c in json.loads(man.read_text())["clips"]:
            r = {"dataset": "VisiFire (caméra fixe)", "video": c["video"], "truth": c["truth"], **analyse(data / "visifire" / c["video"])}
            out["clips"].append(r); print(r)
    # drone en mouvement (FLAME 2, 30 images/s d'origine) : hors des hypothèses, pour montrer la limite
    for pair, truth in ((6, "feu"), (2, "sans feu")):
        raw = data / f"flame2/raw/rgb{pair}.mp4"
        if raw.exists():
            r = {"dataset": "FLAME 2 (drone en mouvement)", "video": raw.name, "truth": truth, **analyse(raw, seconds=60)}
            out["clips"].append(r); print(r)
    for ds in sorted({c["dataset"] for c in out["clips"]}):
        for t in ("feu", "sans feu"):
            sel = [c["flame_window_rate"] for c in out["clips"] if c["dataset"] == ds and c["truth"] == t and c["flame_window_rate"] is not None]
            if sel:
                out.setdefault("summary", {}).setdefault(ds, {})[t] = {"clips": len(sel), "mean_flame_window_rate": float(np.mean(sel))}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/eval_spectral.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out.get("summary"), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
