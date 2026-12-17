#!/usr/bin/env python3
"""Végétation avant le feu, d'après le LiDAR HD de l'IGN, avec Sylva (application du notebook vegetation_detection_sylva.ipynb).

Le notebook du cours traite un nuage terrestre (TLS) de 20 m × 20 m. Ici, on applique la même bibliothèque (Sylva, module
`sylva.als` pour le LiDAR aéroporté) à une dalle LiDAR HD de 1 km² acquise en mars 2024 sur la zone brûlée le 12 juillet 2026
à Noisy-sur-École (Fontainebleau). Le nuage est déjà classé par l'IGN (2 = sol, 3 à 5 = végétation basse, moyenne, haute).

Sorties, sur une grille de 20 m (Lambert-93) :
  - hauteur de canopée (CHM, maximum par cellule de 1 m, puis p95 par cellule de 20 m) ;
  - couvert arboré (part des retours au-dessus de 2 m) ;
  - sous-bois (part des retours entre 0,5 et 2 m parmi ceux sous 2 m) : combustible d'échelle, qui permet au feu de
    passer du sol aux houppiers ;
  - arbres (maxima locaux du CHM) ;
  - comparaison des cellules BRÛLÉES (contour EFFIS du 12/07/2026) et NON BRÛLÉES de la dalle : la structure de la
    végétation avant le feu diffère-t-elle ? (test de Mann-Whitney, taille d'effet).

Limites : une seule dalle ; acquisition en mars (feuillus sans feuilles : couvert sous-estimé hors résineux) ; les cellules voisines ne sont pas indépendantes (autocorrélation spatiale, les p-valeurs sont
optimistes) ; le contour EFFIS est une cartographie satellite à environ 20 m ; la lutte (pistes, largages) a aussi borné le feu.

    python python/vegetation_lidar.py                       # dalle 0668_6810 (49 % brûlée)
    python python/vegetation_lidar.py --tile 0666_6809      # autre dalle (nom IGN : X km _ Y km du coin nord-ouest)
Sorties : results/lidar_<dalle>/ (metrics.csv, summary.json, figure.png, chm.tif)
"""
import argparse, json, sys, urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WFS = ("https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=IGNF_LIDAR-HD_METADONNEE:metadata"
       "&OUTPUTFORMAT=application/json&BBOX={y0},{x0},{y1},{x1},urn:ogc:def:crs:EPSG::4326&COUNT=20")
CELL = 20.0
UA = {"User-Agent": "firewatch-research/0.2"}   # l'IGN refuse l'agent par défaut de urllib (403)


def tile_url(tile: str) -> dict:
    """Interroge l'index IGN autour du centre de la dalle et renvoie ses métadonnées (URL du nuage COPC)."""
    from pyproj import Transformer
    X, Y = (int(v) for v in tile.split("_"))
    lon, lat = Transformer.from_crs(2154, 4326, always_xy=True).transform(X * 1000 + 500, Y * 1000 - 500)
    with urllib.request.urlopen(urllib.request.Request(WFS.format(x0=lon - 0.002, y0=lat - 0.002, x1=lon + 0.002, y1=lat + 0.002), headers=UA), timeout=60) as r:
        feats = json.load(r)["features"]
    for f in feats:
        if f["properties"]["coordonnees_nw"] == f"{X:04d}-{Y:04d}":
            return f["properties"]
    raise SystemExit(f"dalle {tile} absente de l'index LiDAR HD")


def download(url: str, dest: Path):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"téléchargement {url.rsplit('/', 1)[-1]} ...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            f.write(chunk)
    tmp.rename(dest)


def burnt_mask(x0: float, y1: float, nx: int, ny: int) -> np.ndarray | None:
    """Cellules de 20 m dont le centre est dans le contour EFFIS du feu de Noisy-sur-École (12/07/2026)."""
    from pyproj import Transformer
    from shapely import contains_xy
    from shapely.geometry import shape
    from shapely.ops import transform
    src = ROOT / "public/mock/effis_2026.json"
    cache = sorted(Path.home().glob(".cache/fr.efrei.firewatch/data/effis_fr_2026.json"))
    path = src if src.exists() else (cache[0] if cache else None)
    if path is None:
        print("contour EFFIS absent : lancez l'application (France, 2026) ou `fw-cli effis .cache public/mock 2026`")
        return None
    fc = json.loads(path.read_text())
    f = next((f for f in fc["features"] if f["properties"]["commune"] == "Noisy-sur-École" and f["properties"]["date"] == "2026-07-12"), None)
    if f is None:
        return None
    g = transform(Transformer.from_crs(4326, 2154, always_xy=True).transform, shape(f["geometry"]))
    xs = x0 + (np.arange(nx) + 0.5) * CELL
    ys = y1 - (np.arange(ny) + 0.5) * CELL
    gx, gy = np.meshgrid(xs, ys)
    return contains_xy(g, gx, gy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", default="0668_6810")
    a = ap.parse_args()

    import sylva
    from sylva import ground

    meta = tile_url(a.tile)
    laz = ROOT / "data/lidar" / meta["url_npl"].rsplit("/", 1)[-1]
    download(meta["url_npl"], laz)
    out = ROOT / "results" / f"lidar_{a.tile}"
    out.mkdir(parents=True, exist_ok=True)

    cloud = sylva.read(laz)
    cls = np.asarray(cloud.attrs["classification"]) if "classification" in cloud.attrs else None
    print(f"{len(cloud.x):,} points ; acquisition {meta['date_debut_acquisition'][:10]} ; classes : "
          f"{dict(zip(*np.unique(cls, return_counts=True))) if cls is not None else 'aucune'}")
    keep = np.isin(cls, [2, 3, 4, 5]) if cls is not None else np.ones(len(cloud.x), bool)   # sol + végétation (sans bâti, eau, bruit)
    cloud = cloud[keep]
    cls = cls[keep] if cls is not None else None

    X, Y = (int(v) for v in a.tile.split("_"))
    x0, y1 = X * 1000.0, Y * 1000.0
    bounds = (x0, y1 - 1000.0, x0 + 1000.0, y1)
    # sol : classement IGN (classe 2, lu par Sylva dans l'attribut « classification ») -> MNT à 1 m, puis hauteur au-dessus du sol
    dtm = ground.make_dtm(cloud if cls is not None else ground.classify_ground_csf(cloud), 1.0, bounds=bounds)
    cloud = ground.normalize_height(cloud, dtm)
    h = np.clip(np.asarray(cloud.attrs["height"], dtype=float), 0, 60)
    chm = ground.make_chm(cloud, 1.0, bounds=bounds)
    chm.to_geotiff(out / "chm.tif")

    # métriques par cellule de 20 m
    n = int(1000 / CELL)
    ix = np.clip(((np.asarray(cloud.x) - x0) // CELL).astype(int), 0, n - 1)
    iy = np.clip(((y1 - np.asarray(cloud.y)) // CELL).astype(int), 0, n - 1)
    k = iy * n + ix
    cnt = np.bincount(k, minlength=n * n).astype(float)
    above2 = np.bincount(k, weights=(h > 2), minlength=n * n)
    below2 = np.bincount(k, weights=(h <= 2), minlength=n * n)
    under = np.bincount(k, weights=((h > 0.5) & (h <= 2)), minlength=n * n)
    cover = np.where(cnt > 0, above2 / np.maximum(cnt, 1), np.nan).reshape(n, n)
    understory = np.where(below2 > 0, under / np.maximum(below2, 1), np.nan).reshape(n, n)
    # Sylva : ligne 0 = sud (origine en bas) et une ligne / colonne de plus que l'emprise (floor(1000 / 1) + 1)
    c = np.nan_to_num(np.asarray(chm.data, dtype=float))[:1000, :1000]
    c = np.flipud(c)                                                           # lignes du nord vers le sud, comme la grille de 20 m
    blocks = c[: n * 20, : n * 20].reshape(n, 20, n, 20).transpose(0, 2, 1, 3).reshape(n, n, -1)
    h95 = np.percentile(blocks, 95, axis=2)

    # arbres : maxima locaux du CHM (fenêtre 5 m) au-dessus de 5 m
    from scipy.ndimage import maximum_filter
    tops = (c == maximum_filter(c, size=5)) & (c > 5)
    trees_per_ha = tops[: n * 20, : n * 20].reshape(n, 20, n, 20).sum(axis=(1, 3)) / (CELL * CELL / 1e4)

    burnt = burnt_mask(x0, y1, n, n)
    rows = []
    for j in range(n):
        for i in range(n):
            rows.append({"x_l93": x0 + (i + 0.5) * CELL, "y_l93": y1 - (j + 0.5) * CELL, "canopy_h95_m": round(float(h95[j, i]), 2),
                         "cover_gt2m": round(float(cover[j, i]), 3), "understory_0p5_2m": round(float(understory[j, i]), 3),
                         "trees_per_ha": round(float(trees_per_ha[j, i]), 1), "burnt_effis_2026": None if burnt is None else bool(burnt[j, i])})
    import csv
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = {"tile": a.tile, "acquisition": meta["date_debut_acquisition"][:10], "points": int(len(cloud.x)), "cell_m": CELL,
               "source": "IGN LiDAR HD (Licence Ouverte 2.0), Sylva " + getattr(sylva, "__version__", "?"),
               "tile_means": {"canopy_h95_m": float(np.nanmean(h95)), "cover_gt2m": float(np.nanmean(cover)),
                              "understory": float(np.nanmean(understory)), "trees_per_ha": float(np.nanmean(trees_per_ha))}}
    if burnt is not None and burnt.any() and (~burnt).any():
        from scipy.stats import mannwhitneyu
        comp = {}
        for name, arr in [("canopy_h95_m", h95), ("cover_gt2m", cover), ("understory_0p5_2m", understory), ("trees_per_ha", trees_per_ha)]:
            b, u = arr[burnt], arr[~burnt]
            b, u = b[np.isfinite(b)], u[np.isfinite(u)]
            stat, p = mannwhitneyu(b, u)
            comp[name] = {"burnt_median": float(np.median(b)), "unburnt_median": float(np.median(u)),
                          "effect_auc": float(stat / (len(b) * len(u))), "p_value_naive": float(p), "n_burnt": int(len(b)), "n_unburnt": int(len(u))}
        summary["burnt_vs_unburnt"] = comp
        summary["burnt_fraction"] = float(burnt.mean())
        summary["note"] = "AUC = P(valeur d'une cellule brûlée > valeur d'une cellule non brûlée) ; p-valeurs naïves (autocorrélation spatiale ignorée)."
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    figure(h95, cover, understory, burnt, out / "figure.png", a.tile, summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


def figure(h95, cover, under, burnt, path, tile, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    for a_, arr, title, cmap, vmax in [(ax[0], h95, "Hauteur de canopée p95 (m)", "viridis", 30), (ax[1], cover, "Couvert > 2 m", "Greens", 1),
                                        (ax[2], under, "Sous-bois 0,5-2 m", "YlOrBr", 1)]:
        im = a_.imshow(arr, cmap=cmap, vmin=0, vmax=vmax, extent=(0, 1000, 0, 1000))
        if burnt is not None:
            a_.contour(np.flipud(burnt.astype(float)), levels=[0.5], colors="red", linewidths=1.2, extent=(0, 1000, 0, 1000))
        a_.set_title(title, fontsize=10); a_.set_xticks([]); a_.set_yticks([])
        fig.colorbar(im, ax=a_, fraction=0.046)
    fig.suptitle(f"LiDAR HD IGN, dalle {tile} (acquis le {summary['acquisition']}) ; rouge : contour EFFIS du feu du 12/07/2026", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    sys.exit(main())
