"""Accès minimal à SAM 3.1 (Meta, « Object Multiplex ») pour FireWatch : segmentation par texte d'une suite d'images.

Une seule famille de poids (facebook/sam3.1) sert aux vidéos ET aux images isolées (traitées comme une vidéo d'une image),
ce qui évite de télécharger aussi facebook/sam3.

Correctif local : le dépôt facebookresearch/sam3 (décembre 2026) transmet `offload_state_to_cpu` à `init_state`, que le
modèle multiplex n'accepte pas (TypeError au démarrage de session). On filtre les arguments selon la signature réelle,
sans modifier le dépôt tiers.
"""
from __future__ import annotations

import functools
import inspect
import tempfile
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np


def _tolerant(fn):
    names = set(inspect.signature(fn).parameters)

    @functools.wraps(fn)
    def wrapper(*a, **k):
        return fn(*a, **{x: v for x, v in k.items() if x in names})
    return wrapper


class Sam31:
    """Chargement paresseux (≈ 25 s, ≈ 7 Go de VRAM) puis un calcul GPU à la fois."""

    def __init__(self, prob_thresh: float = 0.5):
        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor
        self.torch = torch
        import importlib.util
        fa3 = importlib.util.find_spec("flash_attn_interface") is not None   # FlashAttention 3 : GPU Hopper, rarement installé
        self.pred = build_sam3_multiplex_video_predictor(use_fa3=fa3, default_output_prob_thresh=prob_thresh)
        self.pred.model.init_state = _tolerant(self.pred.model.init_state)
        self.lock = threading.Lock()

    def track(self, folder: str | Path, prompt: str, progress: Optional[Callable[[float], None]] = None,
              n_frames: Optional[int] = None) -> Dict[int, List[dict]]:
        """Invite texte sur la première image, puis détection et suivi sur toute la séquence (dossier de JPEG triés).

        Renvoie {indice d'image: [{obj_id, score, mask (bool HxW)}]}. Le détecteur de SAM 3.1 tourne sur chaque image :
        un objet qui apparaît après la première image (fumée naissante) est donc trouvé.
        """
        out: Dict[int, List[dict]] = {}
        # autocast bf16 sur tout l'appel : certaines branches du détecteur (image isolée, 2e invite) sortent du contexte du dépôt
        with self.lock, self.torch.inference_mode(), self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16):
            p = self.pred
            sid = p.handle_request(dict(type="start_session", resource_path=str(folder)))["session_id"]
            try:
                first = p.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=prompt))
                out[0] = self._objects(first.get("outputs"))     # image isolée : la propagation ne renvoie rien de plus
                for r in p.handle_stream_request(dict(type="propagate_in_video", session_id=sid, propagation_direction="forward")):
                    fi = int(r["frame_index"])
                    objs = self._objects(r["outputs"])
                    if objs or fi not in out:
                        out[fi] = objs
                    if progress and n_frames:
                        progress(min(1.0, (fi + 1) / n_frames))
            finally:
                try:
                    p.handle_request(dict(type="close_session", session_id=sid))
                except Exception:  # noqa: BLE001
                    pass
                self.torch.cuda.empty_cache()   # rend la mémoire des images de la session (sinon elle s'accumule dans le serveur)
        return out

    @staticmethod
    def _objects(o) -> List[dict]:
        if not o:
            return []
        ids = list(np.asarray(o["out_obj_ids"]).reshape(-1))
        masks = np.asarray(o["out_binary_masks"])
        probs = o.get("out_probs")
        probs = np.asarray(probs, dtype=float).reshape(-1) if probs is not None else np.ones(len(ids))
        return [{"obj_id": int(i), "score": float(probs[j]), "mask": masks[j].astype(bool)} for j, i in enumerate(ids) if masks[j].any()]

    def segment_image(self, img, prompt: str) -> List[dict]:
        """Image isolée (PIL) : une « vidéo » d'une image."""
        with tempfile.TemporaryDirectory(prefix="fw_img_") as d:
            img.convert("RGB").save(Path(d) / "00000.jpg", quality=92)
            return self.track(d, prompt).get(0, [])
