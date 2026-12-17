#!/usr/bin/env python3
"""Couche spectrale Sentinel-2 pour FireWatch : indices de végétation, cicatrice brûlée (dNBR) et grilles alignées sur la carte.

Source : Sentinel-2 L2A (Copernicus / ESA) via le catalogue STAC public Earth Search (AWS), sans clé ni compte.
Trois dates sont choisies : AVANT le feu (végétation, référence), PENDANT (feu en cours, 13/07 à 10:57 UTC) et APRÈS (cicatrice finale).

Sorties dans data/spectral/ (grilles sur la maille de 100 m de l'application, ligne 0 = nord, octets non signés) :
  meta.json                 scènes retenues, échelles, seuils, statistiques
  ndvi_pre.u8, ndmi_pre.u8  végétation / humidité de la végétation avant le feu   (0 = invalide ; v = lo + (octet-1)/253*(hi-lo))
  dnbr_mid.u8, dnbr_post.u8 dNBR à la date « pendant » / « après »
  burnt_mid.u8, burnt_post.u8   0 = invalide (nuage, ombre, eau), 1 = non brûlé, 2 = brûlé (dNBR > seuil)
  preview.png               image visible de la date « après » avec la cicatrice en rouge

    pip install rasterio numpy pillow
    python python/sentinel2_fire.py                      # dates par défaut (8/07, 13/07, 20/07/2026)
    python python/sentinel2_fire.py --pre 2026-07-10 --mid 2026-07-13 --post 2026-07-28

Limites : revisite de ~5 jours, nuages, fumée ; dNBR > 0,27 = sévérité « modérée-faible » (USGS) mais c'est un seuil statistique, pas une
mesure ; la résolution native (10-20 m) est moyennée à 100 m ; NDMI est corrélé à l'humidité du combustible, il ne la mesure pas.
"""
import argparse, json, math, urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

DOMAIN = (2.30, 2.82, 48.22, 48.52)   # lon_min, lon_max, lat_min, lat_max : identique à crates/data/src/context.rs
CELL_M = 100.0
STAC = "https://earth-search.aws.element84.com/v1/search"
RANGES = {"ndvi": (-0.2, 1.0), "ndmi": (-0.5, 0.8), "dnbr": (-0.5, 1.5)}
INVALID_SCL = {0, 1, 3, 6, 8, 9, 10, 11}   # nodata, saturé, ombre, eau, nuages, neige


def make_domain():
    lon_min, lon_max, lat_min, lat_max = DOMAIN
    lat0 = (lat_min + lat_max) / 2
    dlon, dlat = CELL_M / (111320.0 * math.cos(math.radians(lat0))), CELL_M / 111320.0
    nx, ny = max(1, math.floor((lon_max - lon_min) / dlon + 0.5)), max(1, math.floor((lat_max - lat_min) / dlat + 0.5))
    return {"lon_min": lon_min, "lat_max": lat_min + ny * dlat, "nx": nx, "ny": ny, "dlon": dlon, "dlat": dlat}


def find_scene(day: str):
    """Scène L2A de la tuile qui couvre tout le domaine, la moins nuageuse du jour."""
    body = {"collections": ["sentinel-2-l2a"], "bbox": [DOMAIN[0], DOMAIN[2], DOMAIN[1], DOMAIN[3]], "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z", "limit": 20}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    feats = json.load(urllib.request.urlopen(req, timeout=60))["features"]
    full = [f for f in feats if f["properties"].get("s2:nodata_pixel_percentage", 100) < 5]
    if not full:
        raise SystemExit(f"aucune scène complète le {day}")
    return min(full, key=lambda f: f["properties"].get("eo:cloud_cover", 100))


def read_band(scene, name, dom, resampling=Resampling.average):
    a = scene["assets"][name]
    band = (a.get("raster:bands") or [{}])[0]
    scale, offset = band.get("scale", 1e-4), band.get("offset", -0.1)
    out = np.full((dom["ny"], dom["nx"]), np.nan, dtype=np.float32)
    with rasterio.open(a["href"]) as src:
        reproject(rasterio.band(src, 1), out, src_transform=src.transform, src_crs=src.crs, dst_transform=from_origin(dom["lon_min"], dom["lat_max"], dom["dlon"], dom["dlat"]),
                  dst_crs="EPSG:4326", resampling=resampling, src_nodata=0, dst_nodata=np.nan)
    return out if name == "scl" else out * scale + offset


def scene_arrays(scene, dom, need):
    """Bandes utiles à 100 m + masque de validité (SCL : mode des classes dans la cellule)."""
    scl = np.nan_to_num(read_band(scene, "scl", dom, Resampling.mode), nan=0).astype(int)
    valid = ~np.isin(scl, list(INVALID_SCL))
    bands = {b: read_band(scene, b, dom) for b in need}
    for b in bands.values():
        valid &= np.isfinite(b)
    return bands, valid


def nd(a, b):
    return (a - b) / np.where(np.abs(a + b) < 1e-6, np.nan, a + b)


def encode(x, key, valid):
    lo, hi = RANGES[key]
    out = np.zeros(x.shape, dtype=np.uint8)
    ok = valid & np.isfinite(x)
    out[ok] = 1 + np.clip(np.round((x[ok] - lo) / (hi - lo) * 253), 0, 253).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", default="2026-07-08")
    ap.add_argument("--mid", default="2026-07-13")
    ap.add_argument("--post", default="2026-07-20")
    ap.add_argument("--threshold", type=float, default=0.27, help="seuil de dNBR pour « brûlé »")
    ap.add_argument("--out", default="data/spectral")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dom = make_domain()
    print(f"grille {dom['nx']}x{dom['ny']} à {CELL_M:.0f} m")

    scenes, arrays = {}, {}
    for key, day in (("pre", a.pre), ("mid", a.mid), ("post", a.post)):
        sc = find_scene(day)
        scenes[key] = sc
        need = ["red", "nir", "nir08", "swir16", "swir22"] if key == "pre" else ["nir08", "swir22"]
        print(f"{key:4s} {sc['id']}  nuages {sc['properties'].get('eo:cloud_cover'):.0f} %  -> lecture des bandes {need}")
        arrays[key] = scene_arrays(sc, dom, need)

    (pb, pv) = arrays["pre"]
    ndvi, ndmi = nd(pb["nir"], pb["red"]), nd(pb["nir08"], pb["swir16"])
    nbr_pre = nd(pb["nir08"], pb["swir22"])
    files = {"ndvi_pre": encode(ndvi, "ndvi", pv), "ndmi_pre": encode(ndmi, "ndmi", pv)}
    stats = {}
    for key in ("mid", "post"):
        b, v = arrays[key]
        dnbr = nbr_pre - nd(b["nir08"], b["swir22"])
        valid = pv & v
        burnt = np.zeros(dnbr.shape, dtype=np.uint8)
        burnt[valid] = 1
        burnt[valid & (dnbr > a.threshold)] = 2
        files[f"dnbr_{key}"] = encode(dnbr, "dnbr", valid)
        files[f"burnt_{key}"] = burnt
        cell_ha = CELL_M * CELL_M / 10000
        stats[key] = {"valid_fraction": float(valid.mean()), "burnt_ha": float((burnt == 2).sum() * cell_ha), "scene": scenes[key]["id"],
                      "datetime": scenes[key]["properties"]["datetime"], "cloud_cover": scenes[key]["properties"].get("eo:cloud_cover")}
        print(f"{key:4s} valide {valid.mean() * 100:.0f} %  surface dNBR > {a.threshold} : {stats[key]['burnt_ha']:.0f} ha")
    for name, arr in files.items():
        arr.tofile(out / f"{name}.u8")

    meta = {"grid": {**dom, "cell_m": CELL_M, "domain": DOMAIN}, "ranges": RANGES, "encoding": "0 = invalide ; valeur = lo + (octet-1)/253*(hi-lo) ; burnt : 0 invalide, 1 non brûlé, 2 brûlé",
            "threshold_dnbr": a.threshold, "pre": {"scene": scenes["pre"]["id"], "datetime": scenes["pre"]["properties"]["datetime"], "cloud_cover": scenes["pre"]["properties"].get("eo:cloud_cover")},
            "mid": stats["mid"], "post": stats["post"], "provider": "Copernicus Sentinel-2 L2A (ESA), via Earth Search (Element 84, AWS)",
            "limits": "résolution moyennée à 100 m ; dNBR à seuil fixe ; zones nuageuses ou fumeuses invalidées ; NDMI corrélé (non mesure) à l'humidité du combustible"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    try:  # aperçu : image visible « après » + cicatrice
        from PIL import Image
        vis = np.zeros((3, dom["ny"], dom["nx"]), dtype=np.float32)
        with rasterio.open(scenes["post"]["assets"]["visual"]["href"]) as src:
            for i in range(3):
                reproject(rasterio.band(src, i + 1), vis[i], src_transform=src.transform, src_crs=src.crs, dst_transform=from_origin(dom["lon_min"], dom["lat_max"], dom["dlon"], dom["dlat"]),
                          dst_crs="EPSG:4326", resampling=Resampling.average)
        img = np.clip(np.moveaxis(vis, 0, -1), 0, 255).astype(np.uint8)
        img[files["burnt_post"] == 2] = (0.45 * img[files["burnt_post"] == 2] + 0.55 * np.array([255, 40, 20])).astype(np.uint8)
        Image.fromarray(img).resize((dom["nx"] * 2, dom["ny"] * 2), Image.NEAREST).save(out / "preview.png")
    except Exception as e:  # noqa: BLE001
        print("aperçu non écrit :", e)
    print("écrit dans", out)


if __name__ == "__main__":
    main()
