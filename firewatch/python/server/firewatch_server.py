#!/usr/bin/env python3
"""Serveur d'inférence FireWatch : SAM 3 / SAM 3.1 (image et vidéo) et YOLO sur un PC avec GPU.

L'application de bureau (Rust / Tauri) l'appelle en HTTP. Aucun modèle n'est embarqué dans l'application.

    pip install -r requirements.txt
    export FIREWATCH_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(24))')"
    python firewatch_server.py --backend sam3 --host 0.0.0.0 --port 8765          # PC serveur (GPU)
    python firewatch_server.py --backend mock                                     # essai sans GPU : masques factices

Sécurité : sans jeton, le serveur refuse d'écouter hors de 127.0.0.1. Sur un réseau, préférez un tunnel SSH
(`ssh -L 8765:localhost:8765 serveur`) ou un VPN (Tailscale) à une exposition directe.

Routes : GET /health · POST /v1/segment/image · POST /v1/segment/video (+ GET /v1/jobs/{id}) · POST /v1/detect/yolo
"""
import argparse, base64, io, os, shutil, sys, tempfile, threading, time, uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

VERSION = "0.1"


# ----------------------------------------------------------------------------- utilitaires
def decode_image(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def mask_to_png_b64(mask: np.ndarray, scale: float) -> str:
    """Masque booléen -> PNG 8 bits (0/255), éventuellement réduit pour limiter le volume."""
    img = Image.fromarray((mask.astype(np.uint8) > 0).astype(np.uint8) * 255, mode="L")
    if scale < 1.0:
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def box_from_mask(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def obj(prompt: str, obj_id: int, score: float, mask: np.ndarray, scale: float, box: Optional[List[float]] = None) -> Dict[str, Any]:
    box = box or box_from_mask(mask) or [0.0, 0.0, 0.0, 0.0]
    return {"prompt": prompt, "obj_id": int(obj_id), "score": float(score), "box": box,
            "area_frac": float(mask.mean()), "mask_png_b64": mask_to_png_b64(mask, scale)}


# ----------------------------------------------------------------------------- moteurs
class MockBackend:
    """Masques elliptiques factices : sert à tester toute la chaîne (réseau, formats, interface) sans GPU."""
    name = "mock"

    def info(self) -> Dict[str, Any]:
        return {"sam3_image": True, "sam3_1_video": True, "note": "moteur factice : les masques ne sont PAS des détections réelles"}

    @staticmethod
    def _ellipse(h: int, w: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w]
        return ((xx - cx * w) / (rx * w)) ** 2 + ((yy - cy * h) / (ry * h)) ** 2 <= 1.0

    def segment_image(self, img: Image.Image, prompts: List[str], limit: int, scale: float) -> List[Dict[str, Any]]:
        w, h = img.size
        out = []
        for k, p in enumerate(prompts):
            m = self._ellipse(h, w, 0.35 + 0.15 * k, 0.45, 0.16, 0.22)
            out.append({"prompt": p, "objects": [obj(p, 1, 0.9 - 0.1 * k, m, scale)]})
        return out

    def segment_video(self, frames: List[Path], prompts: List[str], scale: float, progress) -> List[List[Dict[str, Any]]]:
        res = []
        for i, f in enumerate(frames):
            w, h = Image.open(f).size
            objs = []
            for k, p in enumerate(prompts):
                drift = i / max(1, len(frames) - 1)
                m = self._ellipse(h, w, 0.30 + 0.25 * drift + 0.1 * k, 0.5, 0.12 + 0.05 * drift, 0.2)
                objs.append(obj(p, 1 + k, 0.85, m, scale))
            res.append(objs)
            progress((i + 1) / len(frames))
        return res


class Sam3Backend:
    """SAM 3 (image) et SAM 3.1 « Object Multiplex » (vidéo), API du dépôt officiel facebookresearch/sam3."""
    name = "sam3"

    def __init__(self):
        import torch  # noqa: F401
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self._torch = torch
        self.processor = Sam3Processor(build_sam3_image_model())
        self.video = None
        try:
            from sam3.model_builder import build_sam3_multiplex_video_predictor
            self._build_video = build_sam3_multiplex_video_predictor
        except Exception:  # noqa: BLE001
            self._build_video = None
        self._lock = threading.Lock()  # un seul calcul GPU à la fois

    def info(self) -> Dict[str, Any]:
        return {"sam3_image": True, "sam3_1_video": self._build_video is not None, "device": "cuda" if self._torch.cuda.is_available() else "cpu"}

    def segment_image(self, img: Image.Image, prompts: List[str], limit: int, scale: float) -> List[Dict[str, Any]]:
        out = []
        with self._lock:
            state = self.processor.set_image(img)
            for p in prompts:
                r = self.processor.set_text_prompt(state=state, prompt=p)
                masks = r["masks"].detach().cpu().numpy()
                if masks.ndim == 4 and masks.shape[1] == 1:
                    masks = masks[:, 0]
                boxes = r["boxes"].detach().cpu().numpy()
                scores = r["scores"].detach().cpu().numpy()
                order = np.argsort(-scores)[:limit]
                out.append({"prompt": p, "objects": [obj(p, i, scores[i], masks[i] > 0, scale, [float(v) for v in boxes[i]]) for i in order]})
        return out

    def segment_video(self, frames: List[Path], prompts: List[str], scale: float, progress) -> List[List[Dict[str, Any]]]:
        if self._build_video is None:
            raise RuntimeError("SAM 3.1 (multiplex) absent : mettez à jour le dépôt sam3 (git pull) puis réinstallez")
        with self._lock:
            if self.video is None:
                self.video = self._build_video()
            folder = str(frames[0].parent)
            per_frame: List[List[Dict[str, Any]]] = [[] for _ in frames]
            for pi, p in enumerate(prompts):  # une session par prompt texte
                sid = self.video.handle_request(request=dict(type="start_session", resource_path=folder))["session_id"]
                self.video.handle_request(request=dict(type="add_prompt", session_id=sid, frame_index=0, text=p))
                for r in self.video.handle_stream_request(request=dict(type="propagate_in_video", session_id=sid)):
                    fi, o = int(r["frame_index"]), r["outputs"]
                    ids, masks = o["out_obj_ids"].tolist(), o["out_binary_masks"]
                    probs = o.get("out_probs")
                    for j, oid in enumerate(ids):
                        m = np.asarray(masks[j]).astype(bool)
                        if m.any() and fi < len(per_frame):
                            per_frame[fi].append(obj(p, oid, float(probs[j]) if probs is not None else 1.0, m, scale))
                    progress((pi + (fi + 1) / len(frames)) / len(prompts))
                try:
                    self.video.handle_request(request=dict(type="close_session", session_id=sid))
                except Exception:  # noqa: BLE001
                    pass
            return per_frame


# ----------------------------------------------------------------------------- API
class ImageReq(BaseModel):
    image_b64: str
    prompts: List[str] = Field(default_factory=lambda: ["fire", "smoke", "forest"])
    max_objects: int = 6
    mask_scale: float = 0.5


class VideoReq(BaseModel):
    frames_b64: List[str]
    times_s: Optional[List[float]] = None
    prompts: List[str] = Field(default_factory=lambda: ["fire", "smoke", "forest"])
    mask_scale: float = 0.35


class YoloReq(BaseModel):
    image_b64: str
    conf: float = 0.25
    iou: float = 0.5


def create_app(backend, token: Optional[str], yolo_path: Optional[str]) -> FastAPI:
    app = FastAPI(title="FireWatch inference server", version=VERSION)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:1420", "http://localhost:1420", "tauri://localhost", "http://tauri.localhost"],
                       allow_methods=["*"], allow_headers=["*"])
    jobs: Dict[str, Dict[str, Any]] = {}
    yolo = {"model": None}

    def auth(authorization: Optional[str] = Header(None)):
        if token and authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="jeton invalide")

    @app.get("/health")
    def health():
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
            gpu = torch.cuda.get_device_name(0) if cuda else None
        except Exception:  # noqa: BLE001
            cuda, gpu = False, None
        return {"ok": True, "service": "firewatch-server", "version": VERSION, "backend": backend.name, "cuda": cuda, "gpu": gpu,
                "auth": bool(token), "models": {**backend.info(), "yolo": yolo_path}}

    @app.post("/v1/segment/image", dependencies=[Depends(auth)])
    def segment_image(r: ImageReq):
        t0 = time.time()
        img = decode_image(r.image_b64)
        res = backend.segment_image(img, r.prompts, r.max_objects, r.mask_scale)
        return {"width": img.width, "height": img.height, "results": res, "model": backend.name, "elapsed_ms": (time.time() - t0) * 1e3}

    def run_job(job_id: str, r: VideoReq):
        j = jobs[job_id]
        tmp = Path(tempfile.mkdtemp(prefix="fw_frames_"))
        try:
            frames = []
            for i, b in enumerate(r.frames_b64):
                p = tmp / f"{i:05d}.jpg"
                decode_image(b).save(p, quality=90)
                frames.append(p)
            w, h = Image.open(frames[0]).size
            per = backend.segment_video(frames, r.prompts, r.mask_scale, lambda f: j.update(progress=round(f, 3)))
            times = r.times_s or list(range(len(frames)))
            j["result"] = {"width": w, "height": h, "prompts": r.prompts, "model": backend.name,
                           "frames": [{"index": i, "t": times[i], "objects": per[i]} for i in range(len(frames))]}
            j["status"] = "done"
        except Exception as e:  # noqa: BLE001
            j["status"], j["error"] = "error", f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            j["finished"] = time.time()

    @app.post("/v1/segment/video", dependencies=[Depends(auth)])
    def segment_video(r: VideoReq):
        if not r.frames_b64:
            raise HTTPException(400, "aucune image")
        for k in [k for k, v in jobs.items() if time.time() - v.get("finished", time.time()) > 3600]:
            jobs.pop(k, None)
        jid = uuid.uuid4().hex[:12]
        jobs[jid] = {"status": "running", "progress": 0.0, "frames": len(r.frames_b64), "started": time.time()}
        threading.Thread(target=run_job, args=(jid, r), daemon=True).start()
        return {"job_id": jid}

    @app.get("/v1/jobs/{jid}", dependencies=[Depends(auth)])
    def job(jid: str):
        j = jobs.get(jid)
        if not j:
            raise HTTPException(404, "tâche inconnue")
        return {k: v for k, v in j.items() if k != "result" or j["status"] == "done"}

    @app.post("/v1/detect/yolo", dependencies=[Depends(auth)])
    def detect_yolo(r: YoloReq):
        if not yolo_path:
            raise HTTPException(400, "aucun modèle YOLO configuré sur le serveur (--yolo poids.pt ou .onnx)")
        if yolo["model"] is None:
            from ultralytics import YOLO
            yolo["model"] = YOLO(yolo_path)
        t0 = time.time()
        img = decode_image(r.image_b64)
        res = yolo["model"].predict(np.asarray(img), conf=r.conf, iou=r.iou, verbose=False)[0]
        names = res.names
        dets = [{"x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3]), "score": float(s), "class_id": int(c), "name": names[int(c)]}
                for b, s, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())]
        return {"width": img.width, "height": img.height, "detections": dets, "elapsed_ms": (time.time() - t0) * 1e3, "model_input": [0, 0]}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sam3", "mock"], default="sam3")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--yolo", help="poids YOLO (.pt ou .onnx) servis par /v1/detect/yolo (poids de confiance seulement)")
    a = ap.parse_args()
    token = os.environ.get("FIREWATCH_TOKEN") or None
    if a.host not in ("127.0.0.1", "localhost") and not token:
        sys.exit("Refus : écoute hors de la machine sans jeton. Définissez FIREWATCH_TOKEN (voir l'en-tête du fichier).")
    if a.backend == "mock":
        backend = MockBackend()
    else:
        try:
            backend = Sam3Backend()
        except Exception as e:  # noqa: BLE001
            sys.exit(f"SAM 3 indisponible ({type(e).__name__}: {e}).\nVérifiez : accès Hugging Face à facebook/sam3 et facebook/sam3.1, `hf auth login`, GPU CUDA, `pip install -e sam3`.\n(Essai sans GPU : --backend mock)")
    import uvicorn
    uvicorn.run(create_app(backend, token, a.yolo), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
