#!/usr/bin/env python3
"""Évaluation temporelle des détecteurs sur les séquences HPWREN FIgLib (python/test_data.py figlib).

Vérité terrain : l'instant d'allumage (décalage 0 dans le nom des images, une image par minute). Pas de boîtes.
Pour chaque détecteur et chaque séquence :
  - score par image = confiance maximale de la classe « smoke » (ou « fire ») ;
  - alerte = règle de persistance K détections sur N images consécutives au-dessus du seuil (comme dans l'application) ;
  - fausse alarme : alerte avant l'allumage ; taux de fausses détections par image avant l'allumage ;
  - délai de détection : minutes entre l'allumage et la première alerte après l'allumage ;
  - rappel par image après l'allumage.

Détecteurs : YOLO ONNX (models/*.onnx, CPU) et SAM 3.1 (GPU, invite texte « smoke »).

    python python/eval_video.py                     # YOLO + SAM 3.1
    python python/eval_video.py --no-sam            # YOLO seul (sans GPU)
Sorties : results/eval_video.json, results/eval_video.csv, results/eval_video.png
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ----------------------------------------------------------------------------- YOLO (ONNX, sans dépendance Ultralytics)
class Yolo:
    def __init__(self, path: Path):
        import ast
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.size = self.s.get_inputs()[0].shape[2]
        meta = self.s.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta.get("names", "{0: 'fire', 1: 'smoke'}"))
        self.name = path.name

    def scores(self, img: Image.Image) -> dict:
        """Confiance maximale par classe (letterbox, sortie YOLOv8 [1, 4 + nc, N])."""
        s = self.size
        k = s / max(img.size)
        im = img.resize((round(img.width * k), round(img.height * k)), Image.BILINEAR)
        canvas = Image.new("RGB", (s, s), (114, 114, 114))
        canvas.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.s.run(None, {self.s.get_inputs()[0].name: x})[0][0]
        cls = out[4:]
        return {self.names[i]: float(cls[i].max()) for i in range(cls.shape[0])}


# ----------------------------------------------------------------------------- métriques
def alerts(score: np.ndarray, thr: float, k: int, n: int) -> np.ndarray:
    hit = score >= thr
    return np.array([hit[max(0, i - n + 1): i + 1].sum() >= k for i in range(len(hit))])


def metrics(score: np.ndarray, ign: int, thr: float, k: int, n: int) -> dict:
    al, hit = alerts(score, thr, k, n), score >= thr
    pre, post = slice(0, ign), slice(ign, None)
    first_post = np.flatnonzero(al[post])
    return {
        "false_alarm": bool(al[pre].any()),
        "pre_frame_fpr": float(hit[pre].mean()) if ign else 0.0,
        "post_frame_recall": float(hit[post].mean()),
        "delay_min": int(first_post[0]) if len(first_post) else None,
    }


def summarize(rows: list, det: str) -> dict:
    r = [x[det] for x in rows]
    delays = [x["delay_min"] for x in r if x["delay_min"] is not None]
    return {"sequences": len(r), "with_false_alarm": sum(x["false_alarm"] for x in r), "detected": len(delays),
            "median_delay_min": float(np.median(delays)) if delays else None,
            "mean_pre_frame_fpr": float(np.mean([x["pre_frame_fpr"] for x in r])),
            "mean_post_frame_recall": float(np.mean([x["post_frame_recall"] for x in r]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/test/figlib"))
    ap.add_argument("--model", default=None, help="ONNX YOLO (défaut : premier .onnx de models/)")
    ap.add_argument("--cls", default="smoke", help="classe évaluée (FIgLib : départs de feu vus de loin, donc fumée)")
    ap.add_argument("--thr", type=float, default=0.35)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--prompt", default="smoke")
    ap.add_argument("--out", default=str(ROOT / "results/eval_video"), help="préfixe des sorties (.json, .csv, .png)")
    a = ap.parse_args()

    man = json.loads((Path(a.data) / "manifest.json").read_text())
    model = Path(a.model) if a.model else sorted((ROOT / "models").glob("*.onnx"))[0]
    yolo = Yolo(model)
    sam = None
    if not a.no_sam:
        from sam31 import Sam31
        t = time.time()
        sam = Sam31(prob_thresh=0.3)
        print(f"SAM 3.1 chargé en {time.time() - t:.0f} s", flush=True)

    rows, curves = [], []
    for seq in man["sequences"]:
        d = Path(a.data) / seq["name"] / "frames"
        frames = [d / f for f in seq["frames"]]
        ign, offs = seq["ignition_index"], np.array(seq["offset_s"]) / 60.0
        t = time.time()
        ys = np.array([yolo.scores(Image.open(f).convert("RGB")).get(a.cls, 0.0) for f in frames])
        row = {"sequence": seq["name"], "frames": len(frames), "ignition_index": ign,
               "yolo": {**metrics(ys, ign, a.thr, a.k, a.n), "ms_per_frame": (time.time() - t) / len(frames) * 1e3}}
        cur = {"name": seq["name"], "t_min": offs.tolist(), "yolo": ys.tolist()}
        if sam:
            t = time.time()
            res = sam.track(d, a.prompt)
            ss = np.array([max((o["score"] for o in res.get(i, [])), default=0.0) for i in range(len(frames))])
            area = np.array([sum(float(o["mask"].mean()) for o in res.get(i, [])) for i in range(len(frames))])
            row["sam3.1"] = {**metrics(ss, ign, a.thr, a.k, a.n), "ms_per_frame": (time.time() - t) / len(frames) * 1e3}
            cur["sam3.1"], cur["sam_area"] = ss.tolist(), area.tolist()
        rows.append(row)
        curves.append(cur)
        print(json.dumps(row), flush=True)

    dets = ["yolo"] + (["sam3.1"] if sam else [])
    out = {"dataset": man["dataset"], "class": a.cls, "prompt": a.prompt, "threshold": a.thr, "rule": f"{a.k} sur {a.n} images",
           "yolo_model": yolo.name, "summary": {d: summarize(rows, d) for d in dets}, "sequences": rows, "curves": curves}
    prefix = Path(a.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}.json").write_text(json.dumps(out, indent=1))
    with open(f"{prefix}.csv", "w") as f:
        f.write("sequence,detector,false_alarm,pre_frame_fpr,post_frame_recall,delay_min\n")
        for r in rows:
            for dname in dets:
                m = r[dname]
                f.write(f"{r['sequence']},{dname},{m['false_alarm']},{m['pre_frame_fpr']:.3f},{m['post_frame_recall']:.3f},{'' if m['delay_min'] is None else m['delay_min']}\n")
    plot(curves, out, Path(f"{prefix}.png"))
    print(json.dumps(out["summary"], indent=1))


def plot(curves, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(curves)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(11, 2.3 * ((n + 1) // 2)), sharex=True, sharey=True, squeeze=False)
    for ax, c in zip(axes.flat, curves):
        ax.plot(c["t_min"], c["yolo"], color="#d55e00", lw=1.4, label="YOLO (smoke)")
        if "sam3.1" in c:
            ax.plot(c["t_min"], c["sam3.1"], color="#0072b2", lw=1.4, label="SAM 3.1 (smoke)")
        ax.axvline(0, color="k", lw=1, ls="--")
        ax.axhline(out["threshold"], color="0.6", lw=0.8)
        ax.set_title(c["name"], fontsize=9)
        ax.set_ylim(0, 1.02)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8, loc="upper left")
    for ax in axes[-1]:
        ax.set_xlabel("minutes depuis l'allumage")
    fig.suptitle(f"HPWREN FIgLib : confiance maximale par image (seuil {out['threshold']}, alerte {out['rule']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
