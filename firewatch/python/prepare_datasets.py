#!/usr/bin/env python3
"""Prépare les jeux d'entraînement YOLO de FireWatch (dossier datasets/, ignoré par git).

1. Pyro-SDIS (Pyronear et SDIS, Apache-2.0) : 12 378 images de vigies (France surtout), classe unique « smoke ».
   https://huggingface.co/datasets/pyronear/pyro-sdis
   Le jeu contient la caméra de la Croix d'Augas (forêt de Fontainebleau), qui sert aussi de jeu de TEST
   (python/eval_images.py). Toutes ses vues (« croix-augas-* ») sont retirées de l'entraînement et de la validation :
   le test porte alors sur une caméra jamais vue.

2. D-Fire (Venâncio et al., 2022, CC0) : 21 527 images au sol, classes « smoke » et « fire », découpage d'origine
   15 499 / 1 722 / 4 306 (entraînement / validation / test). Copie figée et vérifiée (SHA-256) :
   https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire  (source : github.com/gaia-solutions-on-demand/DFireDataset)

    hf download pyronear/pyro-sdis --repo-type dataset --local-dir datasets/raw/pyro-sdis
    hf download Stevebirth/fire-ulm-dfire --repo-type dataset --local-dir datasets/raw/dfire
    python python/prepare_datasets.py pyro-sdis      # -> datasets/pyro_sdis/data.yaml
    python python/prepare_datasets.py dfire          # -> datasets/dfire_yolo/data.yaml
"""
import argparse, glob, io, json, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"
EXCLUDE = ("croix-augas",)   # caméra du jeu de test de Fontainebleau


def pyro_sdis():
    import pyarrow.parquet as pq
    from PIL import Image
    out = DS / "pyro_sdis"
    stats = {"excluded_test_camera": EXCLUDE, "splits": {}}
    for split in ("train", "val"):
        files = sorted(glob.glob(str(DS / f"raw/pyro-sdis/data/{split}-*.parquet")))
        if not files:
            sys.exit("Pyro-SDIS absent : voir l'en-tête du fichier (hf download …)")
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        kept = dropped = empty = boxes = 0
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "annotations", "image_name", "camera"]):
                for row in batch.to_pylist():
                    if row["camera"].lower().startswith(EXCLUDE):
                        dropped += 1
                        continue
                    stem = Path(row["image_name"]).stem
                    img = out / split / "images" / f"{stem}.jpg"
                    if not img.exists():
                        data = row["image"]["bytes"]
                        if data[:3] == b"\xff\xd8\xff":
                            img.write_bytes(data)
                        else:
                            Image.open(io.BytesIO(data)).convert("RGB").save(img, quality=95)
                    ann = (row["annotations"] or "").strip()
                    (out / split / "labels" / f"{stem}.txt").write_text(ann + "\n" if ann else "")
                    kept += 1
                    empty += not ann
                    boxes += len(ann.splitlines()) if ann else 0
        stats["splits"][split] = {"images": kept, "without_smoke": empty, "boxes": boxes, "excluded_croix_augas": dropped}
        print(f"{split} : {kept} images ({empty} sans fumée, {boxes} boîtes), {dropped} images de la Croix d'Augas retirées")
    (out / "data.yaml").write_text("train: train/images\nval: val/images\nnames:\n  0: smoke\n")
    (out / "prepare.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print("->", out / "data.yaml")


def dfire():
    z = DS / "raw/dfire/dfire_yolo_20261016.zip"
    if not (DS / "dfire_yolo/data.yaml").exists():
        if not z.exists():
            sys.exit("D-Fire absent : voir l'en-tête du fichier (hf download …)")
        zipfile.ZipFile(z).extractall(DS)
    for s in ("train", "val", "test"):
        print(s, len(list((DS / "dfire_yolo" / s / "images").iterdir())), "images")
    print("->", DS / "dfire_yolo/data.yaml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["pyro-sdis", "dfire"])
    {"pyro-sdis": pyro_sdis, "dfire": dfire}[ap.parse_args().dataset]()
