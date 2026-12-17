"""Détection de la forêt et de la végétation dans une image : segmentation sémantique de scène (ADE20K).

Pourquoi pas SAM 3.1 seul : SAM segmente des objets désignés par un texte. Sur une vue de vigie, la forêt est une surface
continue et lointaine ; sur nos tests (Pyronear, HPWREN), les invites « forest », « trees », « vegetation » ne renvoient rien.
Un modèle de segmentation de scène attribue une classe à chaque pixel (150 classes ADE20K, dont tree, grass, plant, field).

Modèle : UperNet + ConvNeXt-S entraîné sur ADE20K (OpenMMLab, licence MIT), environ 35 ms par image sur GPU.
Limite connue : un versant boisé vu de loin est souvent classé « mountain » (relief marqué, Californie, Alpes) ; sur un
massif plat comme Fontainebleau, la canopée est bien reconnue (58 % de « tree » sur la vue de la Croix d'Augas).
"""
from __future__ import annotations

import threading
from typing import Dict, List

import numpy as np

MODEL = "openmmlab/upernet-convnext-small"
GROUPS = {"tree": ["tree", "palm, palm tree"], "grass": ["grass"], "plant": ["plant", "flower"], "field": ["field"]}


class VegetationSeg:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, UperNetForSemanticSegmentation
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(MODEL)
        self.model = UperNetForSemanticSegmentation.from_pretrained(MODEL).to(self.device).eval()
        lab = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.ids = {g: [lab[n] for n in names if n in lab] for g, names in GROUPS.items()}
        self.lock = threading.Lock()

    def analyze(self, img) -> Dict:
        """Parts de l'image par groupe de végétation, masque de végétation (bool HxW) et confiance moyenne du modèle sur ce masque."""
        img = img.convert("RGB")
        with self.lock, self.torch.no_grad():
            x = self.proc(images=img, return_tensors="pt").to(self.device)
            logits = self.model(**x).logits
            logits = self.torch.nn.functional.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False)[0]
            prob = logits.softmax(0)
            conf, seg = prob.max(0)
            seg, conf = seg.cpu().numpy(), conf.float().cpu().numpy()
        out = {g: float(np.isin(seg, ids).mean()) for g, ids in self.ids.items()}
        mask = np.isin(seg, sum(self.ids.values(), []))
        out["vegetation"] = float(mask.mean())
        top = np.bincount(seg.ravel(), minlength=len(self.model.config.id2label)) / seg.size
        return {"fractions": out, "mask": mask, "confidence": float(conf[mask].mean()) if mask.any() else 0.0,
                "top_classes": [{"name": self.model.config.id2label[int(i)], "frac": float(top[i])} for i in np.argsort(-top)[:5]]}

    def analyze_many(self, imgs: List) -> List[Dict]:
        return [self.analyze(i) for i in imgs]
