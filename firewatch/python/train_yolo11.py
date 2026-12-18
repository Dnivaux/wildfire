#!/usr/bin/env python3
"""Entraîne un détecteur YOLO11 feu / fumée (jeu Roboflow ou jeu local) et l'exporte en ONNX pour l'application Rust.

Tiré du notebook du cours (Forest_Fire_Detection_YOLO11_using_roboflow.ipynb), avec trois ajouts :
  * la clé Roboflow n'est jamais écrite : variable ROBOFLOW_API_KEY ou saisie masquée ;
  * un garde-fou : un jeu de moins de 100 images d'entraînement ne peut pas donner un modèle utile (le jeu du notebook, `fire-0fmjn` v1,
    n'en contient que 2 : toutes ses métriques valaient 0) ;
  * l'export ONNX (opset 12, sortie brute, noms de classes inscrits) et une fiche models/<nom>.json (jeu, effectifs, métriques).

    pip install ultralytics roboflow pyyaml
    python python/train_yolo11.py --roboflow myprojects-20ycu/fire-0fmjn/1 --epochs 50          # jeu du cours (trop petit : refusé)
    python python/train_yolo11.py --data D-Fire/data.yaml --epochs 50 --imgsz 640               # jeu local (D-Fire, Pyro-SDIS…)
    python python/train_yolo11.py --roboflow ATELIER/PROJET/VERSION --name yolo11n_fire --force  # forcer malgré l'avertissement
    python python/train_yolo11.py --data D-Fire/data.yaml --name yolo11s_dfire --resume         # reprendre après une interruption
    python python/train_yolo11.py --data D-Fire/data.yaml --name yolo11s_dfire --export-only    # refaire validation, test et ONNX

Un GPU est recommandé (Colab T4 ou PC serveur). Vérifiez la licence du jeu de données avant de redistribuer un modèle.
"""
import argparse, csv, json, os, random, shutil, sys, time
from getpass import getpass
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT) if folder.is_dir() else []


def download_roboflow(spec: str, dest: Path) -> Path:
    from roboflow import Roboflow
    ws, project, version = spec.split("/")
    key = os.environ.get("ROBOFLOW_API_KEY") or getpass("Clé API Roboflow (saisie masquée) : ")
    rf = Roboflow(api_key=key)
    del key
    ds = rf.workspace(ws).project(project).version(int(version)).download("yolov11", location=str(dest))
    return Path(ds.location).resolve()


def normalise(root: Path, data_yaml: Path):
    """data.yaml portable (chemins absolus) ; crée la validation à partir de 20 % de l'entraînement si elle manque."""
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text())
    names = cfg["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    train = root / "train" / "images"
    val = next((root / d / "images" for d in ("valid", "val") if images(root / d / "images")), None)
    if val is None:
        val = root / "val" / "images"
        (root / "val" / "labels").mkdir(parents=True, exist_ok=True); val.mkdir(parents=True, exist_ok=True)
        tr = images(train)
        random.Random(42).shuffle(tr)
        for img in tr[: max(1, int(0.2 * len(tr)))]:
            shutil.move(str(img), val / img.name)
            lbl = root / "train" / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                shutil.move(str(lbl), root / "val" / "labels" / lbl.name)
    out = {"path": str(root), "names": names, "train": str(train), "val": str(val)}
    test = root / "test" / "images"
    if images(test):
        out["test"] = str(test)
    target = root / "data_portable.yaml"
    target.write_text(yaml.safe_dump(out, sort_keys=False))
    return target, names, len(images(train)), len(images(val))


def best_epoch(save_dir: Path):
    """Époque de meilleur mAP50-95 en validation (results.csv d'Ultralytics, époques numérotées à partir de 1)."""
    rows = list(csv.DictReader((save_dir / "results.csv").open()))
    key = next((k for k in rows[0] if "mAP50-95" in k), None) if rows else None
    return int(float(max(rows, key=lambda r: float(r[key]))["epoch"])) if key else None


def elapsed(save_dir: Path):
    """Durée d'entraînement cumulée en secondes (colonne time de results.csv, reprises comprises)."""
    rows = list(csv.DictReader((save_dir / "results.csv").open()))
    if not rows or "time" not in rows[-1]:
        return None
    t = [float(r["time"]) for r in rows]
    # une reprise remet le compteur à zéro : on additionne la fin de chaque segment
    return sum(a for a, b in zip(t, t[1:]) if b < a) + t[-1]


def metrics(m, names) -> dict:
    """Précision, rappel, mAP globaux et mAP50 par classe (Ultralytics)."""
    per = {names[int(c)]: round(float(m.box.ap50[i]), 4) for i, c in enumerate(m.box.ap_class_index)}
    return {"precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4), "map50": round(float(m.box.map50), 4),
            "map50_95": round(float(m.box.map), 4), "map50_per_class": per}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roboflow", help="ATELIER/PROJET/VERSION (ex. myprojects-20ycu/fire-0fmjn/1)")
    ap.add_argument("--data", help="data.yaml d'un jeu YOLO local")
    ap.add_argument("--model", default="yolo11n.pt", help="poids de départ (officiels Ultralytics)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="yolo11n_fire")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=10, help="arrêt anticipé : époques sans progrès de la validation")
    ap.add_argument("--cache", choices=["none", "ram", "disk"], default="none", help="cache des images décodées (accélère les époques)")
    ap.add_argument("--out", default="models")
    ap.add_argument("--force", action="store_true", help="entraîner même si le jeu est minuscule")
    ap.add_argument("--resume", action="store_true", help="reprendre un entraînement interrompu (runs/<nom>/weights/last.pt)")
    ap.add_argument("--export-only", action="store_true", help="sans entraîner : valider, tester et exporter runs/<nom>/weights/best.pt")
    a = ap.parse_args()
    if not (a.roboflow or a.data):
        ap.error("--roboflow ou --data requis")

    work = Path("datasets") / a.name
    root = download_roboflow(a.roboflow, work) if a.roboflow else Path(a.data).resolve().parent
    data_yaml, names, n_train, n_val = normalise(root, root / "data.yaml" if a.roboflow else Path(a.data))
    print(f"classes : {names} | entraînement : {n_train} images | validation : {n_val} images")
    tiny = n_train < 100
    if tiny and not a.force:
        sys.exit(f"Refus : {n_train} images d'entraînement, c'est trop peu pour apprendre quoi que ce soit (métriques à 0). "
                 "Utilisez une version plus grande du projet Roboflow, D-Fire (≈ 21 000 images) ou Pyro-SDIS, ou --force pour un essai technique.")

    import torch
    import yaml
    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    save_dir = Path("runs").resolve() / a.name
    if a.resume or a.export_only:
        if not (save_dir / "args.yaml").exists():
            sys.exit(f"Aucun entraînement à reprendre ou exporter : {save_dir / 'args.yaml'} introuvable")
        # réglages de l'entraînement d'origine (sinon on validerait et exporterait aux valeurs par défaut, 640 px)
        run = yaml.safe_load((save_dir / "args.yaml").read_text())
        a.imgsz, a.batch, a.epochs, a.patience = run["imgsz"], run["batch"], run["epochs"], run["patience"]
        if not str(run["model"]).startswith(str(save_dir)):  # après une reprise, args.yaml pointe sur last.pt : garder --model
            a.model = run["model"]
        print(f"réglages repris de {save_dir / 'args.yaml'} : {a.model}, {a.imgsz} px, lots de {a.batch}")
    if a.resume:
        YOLO(str(save_dir / "weights" / "last.pt")).train(resume=True)
    elif not a.export_only:
        model = YOLO(a.model)
        model.train(data=str(data_yaml), epochs=a.epochs if device == 0 else min(a.epochs, 5), imgsz=a.imgsz, batch=a.batch if device == 0 else 4,
                    device=device, seed=42, patience=a.patience, workers=a.workers, cache=False if a.cache == "none" else a.cache,
                    project=str(Path("runs").resolve()), name=a.name, exist_ok=True, plots=True)
        save_dir = Path(model.trainer.save_dir)
    train_s = elapsed(save_dir) or time.time() - t0  # results.csv cumule aussi le temps d'avant une reprise
    epochs_done = len(list(csv.DictReader((save_dir / "results.csv").open())))
    best = YOLO(str(save_dir / "weights" / "best.pt"))
    m = best.val(data=str(data_yaml), split="val", imgsz=a.imgsz, device=device, project=str(save_dir), name="val", exist_ok=True)
    mt = None
    if "test" in yaml.safe_load(data_yaml.read_text()):
        mt = best.val(data=str(data_yaml), split="test", imgsz=a.imgsz, device=device, project=str(save_dir), name="test", exist_ok=True)
    exported = best.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False, nms=False)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    onnx = out / f"{a.name}.onnx"
    shutil.move(exported, onnx)
    card = {"name": a.name, "base_model": a.model, "trained_at": time.strftime("%Y-%m-%d %H:%M"), "imgsz": a.imgsz, "classes": list(names.values()),
            "dataset": {"source": a.roboflow or a.data, "train_images": n_train, "val_images": n_val},
            "training": {"device": torch.cuda.get_device_name(0) if device == 0 else "cpu", "epochs_max": a.epochs, "epochs_done": epochs_done,
                         "best_epoch": best_epoch(save_dir), "batch": a.batch, "patience": a.patience,
                         "minutes": round(train_s / 60, 1), "seconds_per_epoch": round(train_s / epochs_done, 1), "run_dir": str(save_dir)},
            "metrics_val": metrics(m, names),
            "metrics_test": metrics(mt, names) if mt else None,
            "warning": "jeu d'entraînement minuscule : métriques sans valeur" if tiny else None}
    (out / f"{a.name}.json").write_text(json.dumps(card, indent=1, ensure_ascii=False))
    print("modèle :", onnx, "| fiche :", out / f"{a.name}.json")
    print(json.dumps({k: card[k] for k in ("training", "metrics_val", "metrics_test")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
