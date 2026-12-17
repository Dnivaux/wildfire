#!/usr/bin/env python3
"""Jeux de test pour la détection vidéo (fumée / feu).

Deux sources publiques, sans clé :

1. HPWREN FIgLib (UC San Diego) : séquences de caméras fixes de surveillance des feux, une image par minute,
   environ 40 minutes avant et après l'allumage. Le nom de chaque image donne le décalage à l'allumage en secondes
   (ex. 1465063200_-02400.jpg = 40 min avant). C'est une vérité terrain TEMPORELLE : elle permet de mesurer le délai
   de détection et le taux de fausses alarmes avant l'allumage. Pas de boîtes.
   https://www.hpwren.ucsd.edu/FIgLib/  (crédit demandé : https://www.hpwren.ucsd.edu/)

2. Pyronear « samples-francia » (jeu wildfires2025, Apache 2.0) : images de caméras de vigie en France avec boîtes YOLO
   de fumée. Vérité terrain SPATIALE (précision, rappel par image).
   https://huggingface.co/datasets/pyronear/wildfires2025

Sortie dans data/test/ (ignoré par git) :
    figlib/<séquence>/frames/*.jpg      images réduites, nom = <indice>_<décalage s>.jpg
    figlib/<séquence>/<séquence>.mp4    vidéo reconstruite (4 images/s) pour l'espace Vidéo de l'application
    figlib/manifest.json                indices, décalages, image de l'allumage
    pyronear_fr/images, labels          échantillon d'images françaises annotées

    python python/test_data.py figlib --n 6
    python python/test_data.py pyronear --n 200
    python python/test_data.py fontainebleau      # vigie Pyronear de la Croix d'Augas (forêt de Fontainebleau), par azimut
    python python/test_data.py models             # modèles ONNX : démonstration CCTV et Pyronear YOLO11s (entrée 1024 fixée)
    python python/test_data.py flame2 --pair 6    # FLAME 2 : vidéos RGB et thermique filmées ensemble par drone (brûlage dirigé)
    python python/test_data.py visifire           # VisiFire : feux filmés par caméra fixe à 10-15 images/s, et pièges sans feu

3. FLAME 2 (Northern Arizona University, CC BY 4.0) : brûlage dirigé en forêt de pins, novembre 2021, drone DJI Mavic 2
   Enterprise Advanced avec caméras RGB et infrarouge thermique synchronisées (30 images/s). Copie brute sur Hugging Face
   (hanvithSai/gavin-flame2-raw-partial) de l'original IEEE DataPort, doi:10.21227/krde-h753 ; article : Hopkins et al.,
   IEEE Access 2022, doi:10.1109/ACCESS.2022.3222805. Sortie : flame2/pair<N>/flame2_pair<N>_rgb.mp4 et _ir.mp4 (5 images/s).

4. VisiFire (Université Bilkent, B. U. Töreyin) : extraits de démonstration de feux et de fumées filmés par caméra fixe,
   10 à 15 images/s, et vidéos pièges sans feu (phares de voitures, circulation). Aucune licence indiquée sur la page :
   usage local de test, citer Töreyin et al. (2006), Pattern Recognition Letters 27(1). Sortie : visifire/*.mp4 (fréquence
   d'origine), pour l'analyse spectrale RGB (scintillement des flammes).
"""
import argparse, json, re, shutil, subprocess, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "test"
FIGLIB = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data"
UA = {"User-Agent": "firewatch-research/0.2"}

# Séquences par défaut : caméras et saisons variées, allumage visible (choix manuel sur l'index FIgLib)
DEFAULT_SEQ = [
    "20160604_FIRE_rm-n-mobo-c", "20170520_FIRE_lp-s-iqeye", "20180504_FIRE_smer-tcs8-mobo-c",
    "20190610_FIRE_bh-w-mobo-c", "20190716_FIRE_bl-s-mobo-c", "20200806_SpringsFire_lp-w-mobo-c",
]


# Chaque image est une image clé (intra), sans image B, en plage de couleurs standard : retour en arrière exact dans le
# lecteur et extraction fiable des images par l'application (sinon artefacts de décodage après un saut).
X264_SEEKABLE = ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-g", "1", "-bf", "0", "-pix_fmt", "yuv420p",
                 "-color_range", "tv", "-movflags", "+faststart"]

def get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def figlib_index() -> list:
    html = get(f"{FIGLIB}/index.html").decode()
    return re.findall(r"href=(\d{8}_[^/]+)/index.html", html)


def fetch_sequence(name: str, out: Path, width: int, stride: int) -> dict:
    from PIL import Image
    page = get(f"{FIGLIB}/{name}/index.html").decode()
    files = re.findall(r"href=(\d+_(?:-|\+|%2B)?\d+\.jpg)", page)   # « + » encodé %2B après l'allumage
    rows = sorted(((int(f.split("_")[1][:-4].replace("%2B", "+")), f) for f in files))[::stride]
    d = out / name / "frames"
    d.mkdir(parents=True, exist_ok=True)

    def one(k_row):
        k, (off, f) = k_row
        p = d / f"{k:05d}_{off:+06d}.jpg"
        if not p.exists():
            im = Image.open(BytesIO(get(f"{FIGLIB}/{name}/{f}"))).convert("RGB")
            if im.width > width:
                im = im.resize((width, round(im.height * width / im.width)), Image.BILINEAR)
            im.save(p, quality=88)
        return p

    with ThreadPoolExecutor(6) as ex:
        paths = list(ex.map(one, enumerate(rows)))
    offs = [o for o, _ in rows]
    ign = next((i for i, o in enumerate(offs) if o >= 0), len(offs) - 1)
    mp4 = out / name / f"{name}.mp4"
    if not mp4.exists() and shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "4", "-pattern_type", "glob", "-i", str(d / "*.jpg"),
                        *X264_SEEKABLE, "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", str(mp4)], check=True)
    return {"name": name, "camera": name.split("_")[-1], "frames": [p.name for p in paths], "offset_s": offs,
            "ignition_index": ign, "fps_video": 4, "video": mp4.name if mp4.exists() else None,
            "source": f"{FIGLIB}/{name}/", "credit": "HPWREN, https://www.hpwren.ucsd.edu/"}


def cmd_figlib(a):
    out = ROOT / "figlib"
    out.mkdir(parents=True, exist_ok=True)
    names = a.seq or DEFAULT_SEQ
    avail = set(figlib_index())
    missing = [n for n in names if n not in avail]
    if missing:
        print("absentes de l'index, ignorées :", missing)
    names = [n for n in names if n in avail][: a.n]
    if len(names) < a.n:  # complète avec les séquences les plus récentes
        names += [n for n in sorted(avail, reverse=True) if n not in names][: a.n - len(names)]
    man = []
    for n in names:
        print(f"{n} ...", flush=True)
        man.append(fetch_sequence(n, out, a.width, a.stride))
        m = man[-1]
        print(f"   {len(m['frames'])} images, allumage à l'image {m['ignition_index']}, vidéo : {m['video']}")
    (out / "manifest.json").write_text(json.dumps({"dataset": "HPWREN FIgLib", "sequences": man}, indent=1))
    print("manifeste :", out / "manifest.json")


def cmd_pyronear(a):
    from huggingface_hub import HfApi, hf_hub_download
    out = ROOT / "pyronear_fr"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    repo = "pyronear/wildfires2025"
    files = [f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="samples-francia", recursive=True) if hasattr(f, "size")]
    imgs = sorted(f for f in files if f.endswith(".jpg"))[: a.n]
    for i, f in enumerate(imgs):
        lab = f.rsplit(".", 1)[0] + ".txt"
        lab = lab.replace("/images/", "/labels/") if "/images/" in lab else lab
        for src, sub in ((f, "images"), (lab, "labels")):
            if src in files:
                p = hf_hub_download(repo, src, repo_type="dataset")
                shutil.copy(p, out / sub / Path(src).name)
        if i % 50 == 0:
            print(f"{i + 1} / {len(imgs)}")
    print(f"{len(imgs)} images dans {out} (classe 0 = fumée, format YOLO)")


# Caméra Pyronear du SDIS 77 à la Croix d'Augas, forêt de Fontainebleau (position OSM de la croix ; tour à proximité)
AUGAS = {"name": "Croix d'Augas (Pyronear, SDIS 77)", "lat": 48.4249, "lon": 2.7090}


def cmd_fontainebleau(a):
    """Images de la vigie Pyronear de la Croix d'Augas (jeu Pyro25), regroupées par azimut, avec boîtes de fumée."""
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    repo = "pyronear/wildfires2025"
    files = [f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="Pyro25", recursive=True) if hasattr(f, "size")]
    imgs = sorted(f for f in files if f.endswith(".jpg") and "croix-augas" in f)
    labels = {Path(f).stem: f for f in files if f.endswith(".txt")}
    out = ROOT / "fontainebleau"
    groups: dict = {}
    for f in imgs:
        m = re.search(r"croix-augas-(\d+)_(\d{4})[-_](\d\d)[-_](\d\d)[tT](\d\d)[-_](\d\d)[-_](\d\d)", Path(f).name)
        if not m:
            continue
        az, ts = int(m.group(1)), "{}-{}-{}T{}:{}:{}".format(*m.groups()[1:])
        groups.setdefault(az, []).append((ts, f))
    man = []
    for az, rows in sorted(groups.items()):
        d = out / f"azimut_{az:03d}"
        (d / "frames").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(exist_ok=True)
        frames = []
        for k, (ts, f) in enumerate(sorted(rows)):
            name = f"{k:05d}_{ts.replace(':', '-')}.jpg"
            if not (d / "frames" / name).exists():
                Image.open(hf_hub_download(repo, f, repo_type="dataset")).convert("RGB").save(d / "frames" / name, quality=90)
            lab = labels.get(Path(f).stem)
            boxes = 0
            if lab:
                txt = Path(hf_hub_download(repo, lab, repo_type="dataset")).read_text()
                (d / "labels" / name.replace(".jpg", ".txt")).write_text(txt)
                boxes = len([l for l in txt.splitlines() if l.strip()])
            frames.append({"file": name, "time_utc": ts, "smoke_boxes": boxes})
        mp4 = d / f"croix_augas_azimut_{az:03d}.mp4"
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "2", "-pattern_type", "glob", "-i", str(d / "frames" / "*.jpg"),
                            *X264_SEEKABLE, "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,format=yuv420p", str(mp4)], check=True)
        man.append({"azimuth_deg": az, "frames": frames, "video": mp4.name, "fps_video": 2})
        print(f"azimut {az:3d}° : {len(frames)} images ({sum(fr['smoke_boxes'] > 0 for fr in frames)} avec fumée annotée) -> {mp4.name}")
    (out / "manifest.json").write_text(json.dumps({"dataset": "Pyronear wildfires2025 / Pyro25 (Apache 2.0)", "camera": AUGAS,
        "note": "images espacées dans le temps (2023-2025), assemblées en accéléré ; une image = un instant différent", "groups": man}, indent=1))
    print("manifeste :", out / "manifest.json")


def cmd_models(a):
    """Modèles ONNX de l'application (ignorés par git) : démonstration CCTV et détecteur Pyronear YOLO11s.

    L'export ONNX de Pyronear a des dimensions symboliques que le moteur Rust (tract) ne lit pas : on les fixe à 1024
    avec onnxslim, directement sur le graphe ONNX (aucun pickle PyTorch chargé)."""
    import tarfile, tempfile
    from huggingface_hub import hf_hub_download
    models = ROOT.parent.parent / "models"
    models.mkdir(exist_ok=True)
    demo = models / "fire_smoke_cctv_yolov8n.onnx"
    if not demo.exists():
        shutil.copy(hf_hub_download("fiacecson20/cctv-ai-fire-smoke", "best.onnx"), demo)
    pyro = models / "pyronear_yolo11s_v8.1.onnx"
    if not pyro.exists():
        import onnx, onnxslim
        with tempfile.TemporaryDirectory() as d:
            with tarfile.open(hf_hub_download("pyronear/yolo11s_rapid-raccoon_v8.1.0", "onnx_cpu.tar.gz")) as t:
                t.extract("./best.onnx", d, filter="data")
            m = onnxslim.slim(onnx.load(Path(d) / "best.onnx"), input_shapes=["images:1,3,1024,1024"])
            onnx.save(m, pyro)
    print("modèles :", sorted(p.name for p in models.glob("*.onnx")))


FLAME2_HF = "https://huggingface.co/datasets/hanvithSai/gavin-flame2-raw-partial/resolve/main/"


def cmd_flame2(a):
    """Paire de vidéos RGB et thermique FLAME 2, réencodées à 5 images/s pour l'application (retour en arrière exact).

    La vidéo thermique est en fausses couleurs (palette DJI, sans valeur de température) : elle sert à repérer les zones
    relativement chaudes de la scène, pas à mesurer une température."""
    import zipfile
    from urllib.parse import quote
    raw, out = ROOT / "flame2" / "raw", ROOT / "flame2" / f"pair{a.pair}"
    raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    for name, dst in [("#10) Frame Pair Labels.txt", "frame_pair_labels.txt"), ("#11) README.txt", "README.txt")]:
        if not (raw / dst).exists():
            (raw / dst).write_bytes(get(FLAME2_HF + quote(name)))
    z = raw / f"pair{a.pair}.zip"
    if not z.exists():
        print(f"téléchargement de la paire {a.pair} (1 à 4 Go)…")
        tmp = z.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(FLAME2_HF + quote(f"#{a.pair}) Video Pair {a.pair}.zip"), headers=UA), timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.rename(z)
    with zipfile.ZipFile(z) as zf:
        for kind in ("RGB", "IR"):
            src = raw / f"{kind.lower()}{a.pair}.mp4"
            if not src.exists():
                member = next(i for i in zf.namelist() if re.fullmatch(rf"#{a.pair}\) {kind} Video {a.pair}\.MP4", i, re.I))
                try:
                    with zf.open(member) as s_, open(src, "wb") as d_:
                        shutil.copyfileobj(s_, d_, 1 << 20)
                except NotImplementedError:   # certaines archives FLAME 2 sont en Deflate64, non lu par zipfile
                    tool = shutil.which("7z") or shutil.which("bsdtar")
                    if not tool:
                        src.unlink(missing_ok=True)
                        sys.exit("archive Deflate64 : installez 7z (p7zip) ou bsdtar (libarchive)")
                    cmd = [tool, "e", "-so", str(z), member] if tool.endswith("7z") else [tool, "-xOf", str(z), member]
                    with open(src, "wb") as d_:
                        subprocess.run(cmd, stdout=d_, check=True)
            dst = out / f"flame2_pair{a.pair}_{kind.lower()}.mp4"
            if not dst.exists():
                vf = "fps=5,scale=1280:-2,format=yuv420p" if kind == "RGB" else "fps=5,format=yuv420p"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-an", *X264_SEEKABLE, "-vf", vf, str(dst)], check=True)
    (out / "manifest.json").write_text(json.dumps({
        "dataset": "FLAME 2 (Hopkins et al., IEEE Access 2022), CC BY 4.0", "pair": a.pair,
        "rgb": f"flame2_pair{a.pair}_rgb.mp4", "ir": f"flame2_pair{a.pair}_ir.mp4", "fps": 5,
        "camera": "DJI Mavic 2 Enterprise Advanced, RGB 1920x1080 ou 3840x2160, thermique 640x512 (palette, non radiométrique)",
        "labels": "raw/frame_pair_labels.txt : intervalles d'images (toutes paires confondues) avec Feu O/N et Fumée O/N",
    }, indent=1, ensure_ascii=False))
    print("écrit", out)


VISIFIRE = "http://signal.ee.bilkent.edu.tr/VisiFire/Demo/"
VISIFIRE_CLIPS = {   # nom -> (dossier, vérité)
    "forest1.avi": ("FireClips", "feu"), "forest2.avi": ("FireClips", "feu"), "forest3.avi": ("FireClips", "feu"),
    "forest4.avi": ("FireClips", "feu"), "forest5.avi": ("FireClips", "feu"), "ForestFire1.avi": ("FireClips", "feu"),
    "controlled1.avi": ("FireClips", "feu"), "controlled2.avi": ("FireClips", "feu"), "controlled3.avi": ("FireClips", "feu"),
    "fire1.avi": ("FireClips", "feu"), "fBackYardFire.avi": ("FireClips", "feu"),
    "CarLights1.avi": ("SmokeClips", "sans feu"), "CarLights2.avi": ("SmokeClips", "sans feu"), "Car_Counting.wmv": ("OtherClips", "sans feu"),
}


def cmd_visifire(a):
    """Extraits VisiFire convertis en MP4 (H.264, fréquence d'origine, chaque image est une image clé)."""
    out = ROOT / "visifire"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, (folder, truth) in VISIFIRE_CLIPS.items():
        dst = out / (Path(name).stem + ".mp4")
        if not dst.exists():
            with tempfile.TemporaryDirectory() as d:
                src = Path(d) / name
                src.write_bytes(get(VISIFIRE + folder + "/" + name, timeout=120))
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-an", *X264_SEEKABLE,
                                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", str(dst)], check=True)
        manifest.append({"video": dst.name, "truth": truth, "source": VISIFIRE + folder + "/" + name})
    (out / "manifest.json").write_text(json.dumps({"dataset": "VisiFire (Bilkent), Töreyin et al. 2006", "clips": manifest}, indent=1, ensure_ascii=False))
    print("écrit", out, len(manifest), "vidéos")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("figlib")
    f.add_argument("--n", type=int, default=6)
    f.add_argument("--seq", nargs="*")
    f.add_argument("--width", type=int, default=1280)
    f.add_argument("--stride", type=int, default=1, help="une image sur N (1 = toutes, une par minute)")
    p = sp.add_parser("pyronear")
    p.add_argument("--n", type=int, default=200)
    sp.add_parser("fontainebleau", help="vigie Pyronear de la Croix d'Augas, forêt de Fontainebleau")
    sp.add_parser("models", help="modèles ONNX de l'application (démonstration et Pyronear YOLO11s)")
    fl = sp.add_parser("flame2", help="FLAME 2 : vidéos RGB et thermique synchronisées (drone, brûlage dirigé)")
    fl.add_argument("--pair", type=int, default=6, choices=range(1, 8), help="paire 1 à 7 (6 = la plus légère, 1 Go)")
    sp.add_parser("visifire", help="VisiFire : feux filmés par caméra fixe (10-15 images/s) et pièges sans feu")
    a = ap.parse_args()
    {"figlib": cmd_figlib, "pyronear": cmd_pyronear, "fontainebleau": cmd_fontainebleau, "models": cmd_models, "flame2": cmd_flame2, "visifire": cmd_visifire}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
