#!/usr/bin/env python3
"""Exporte des poids YOLO (.pt) en ONNX pour FireWatch : vos poids de la partie 3 du cours, ou un modèle public.

SÉCURITÉ : un fichier .pt est un « pickle » PyTorch : le charger exécute du code. N'exportez que des poids que vous avez
entraînés vous-même ou issus d'une source de confiance. (Le modèle ONNX fourni dans models/ évite ce problème : c'est
un graphe de calcul, sans code exécutable.)

    pip install ultralytics onnx onnxslim
    python python/export_onnx.py --weights fire_smoke_model.pt --out models/mon_modele.onnx

L'export garde la sortie brute [1, 4+nc, N] (la NMS est faite côté Rust) et inscrit imgsz et les noms de classes dans le
fichier : FireWatch les relit automatiquement.
"""
import argparse, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True, help="poids .pt (de confiance)")
ap.add_argument("--out", default="models/mon_modele.onnx")
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()

from ultralytics import YOLO  # noqa: E402

model = YOLO(a.weights)
print("classes :", model.names)
exported = model.export(format="onnx", imgsz=a.imgsz, opset=12, simplify=True, dynamic=False, nms=False)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
shutil.move(exported, a.out)
print("écrit", a.out)
