# Modèles de détection (ONNX)

Fichiers ignorés par git : `python python/test_data.py models` les télécharge.

| Fichier | Source, licence | Classes, entrée | Usage |
|---|---|---|---|
| `pyronear_yolo11s_v8.1.onnx` | [pyronear/yolo11s_rapid-raccoon_v8.1.0](https://huggingface.co/pyronear/yolo11s_rapid-raccoon_v8.1.0), AGPL-3.0 | fumée (classe « item » renommée), 1024 px | détecteur par défaut ; entraîné sur les vigies Pyronear françaises |
| `fire_smoke_cctv_yolov8n.onnx` | [fiacecson20/cctv-ai-fire-smoke](https://huggingface.co/fiacecson20/cctv-ai-fire-smoke), carte MIT, métadonnées AGPL-3.0 | fire, smoke, 320 px | démonstration (12 époques) |

L'export ONNX de Pyronear a des dimensions symboliques que le moteur Rust (tract) ne sait pas lire : `test_data.py models`
les fixe à 1×3×1024×1024 avec onnxslim, sur le graphe ONNX lui-même (aucun pickle PyTorch n'est chargé).
FireWatch charge en priorité un fichier dont le nom contient « pyronear », sinon le premier `.onnx` trouvé.
Pour vos propres poids : `python/export_onnx.py`, ou le bouton « Importer un .onnx » de la vue Détection vidéo.
