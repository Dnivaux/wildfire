# Modèles de détection (ONNX)

`fire_smoke_cctv_yolov8n.onnx` : YOLOv8n, classes `fire` / `smoke`, entrée 320×320, 12 Mo.
Source : https://huggingface.co/fiacecson20/cctv-ai-fire-smoke (licence MIT, entraînement de démonstration de 12 époques sur CPU,
mAP@0.5 ≈ 0,74 : fire 0,91, smoke 0,57 sur leur jeu de validation). Fichier téléchargé tel quel, non modifié.

FireWatch charge le premier `.onnx` trouvé ici. Pour vos propres poids : `python/export_onnx.py` (poids de confiance seulement),
ou le bouton « Importer un .onnx » de l'onglet Vision.
