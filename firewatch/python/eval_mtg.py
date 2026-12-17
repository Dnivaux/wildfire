#!/usr/bin/env python3
"""Validation du signal feu Météosat MTG-FCI sur les feux EFFIS de France (même règle que la vue France de l'application).

Signal d'un point à un instant : image « Fire Temperature RGB » (EUMETView, EUMETSAT) de 24 x 24 px autour du point
(environ 20 x 22 km) ; canal rouge = température de brillance à 3,8 µm.
  règle « écart » : pixel le plus chaud - médiane >= --thr ;
  règle « écart et intensité » (celle de l'application) : en plus, pixel le plus chaud >= --abs. Des nuages froids sur une
  partie de la fenêtre font baisser la médiane : un sol chauffé par le soleil (100 à 120) dépasse alors l'écart seul.

Feux : surfaces brûlées EFFIS en France d'au moins --min-ha, datées après le début des images (5 août 2025).
Pour chaque feu, une image par heure de la veille à 12 h UTC jusqu'au jour de détection EFFIS à 23 h UTC (36 images).
Témoin : le même point et les mêmes heures 30 jours plus tôt (ou plus tard), sans feu EFFIS à moins de 25 km à cette date.
Mesures : part des feux dont le signal dépasse le seuil, part des témoins qui le dépassent (fausses alarmes), AUC du
signal maximal, délai entre le premier dépassement et l'heure de détection EFFIS.

    python python/eval_mtg.py --min-ha 100
Sortie : results/eval_mtg.json

Limites : nuages (le canal 3,8 µm ne voit pas à travers), date EFFIS = première cartographie (pas l'allumage), petits feux
sous le pixel de 1 à 2 km ; le seuil 70 a été fixé sur le feu de Fontainebleau du 12/07/2026 et un point témoin.
"""
import argparse, io, json, math, random, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WMS = "https://view.eumetsat.int/geoserver/wms?service=WMS&version=1.3.0&request=GetMap&styles=&format=image/png&layers=mtg_fd:rgb_firetemperature&crs=EPSG:4326"
START = date(2025, 8, 5)
UA = {"User-Agent": "firewatch-research/0.2"}


def stats(lon, lat, t):
    u = f"{WMS}&bbox={lat - 0.1},{lon - 0.14},{lat + 0.1},{lon + 0.14}&width=24&height=24&time={t:%Y-%m-%dT%H:%M:00Z}"
    for _ in range(3):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
            r = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))[..., 0].astype(int)
            return int(r.max()), int(np.median(r))
        except Exception:
            continue
    return None


def km(a, b):
    return 6371 * math.acos(min(1, math.sin(math.radians(a[1])) * math.sin(math.radians(b[1])) + math.cos(math.radians(a[1])) * math.cos(math.radians(b[1])) * math.cos(math.radians(a[0] - b[0]))))


def auc(pos, neg):
    if not pos or not neg:
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-ha", type=float, default=100)
    ap.add_argument("--thr", type=int, default=70)
    ap.add_argument("--abs", type=int, default=150)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    feats = []
    for y in (2025, 2026):
        p = ROOT / f"public/mock/effis_{y}.json"
        if p.exists():
            feats += [f["properties"] for f in json.loads(p.read_text())["features"]]
    today = datetime.now(timezone.utc).date()
    fires = [f for f in feats if f["area_ha"] >= a.min_ha and START + timedelta(days=1) <= date.fromisoformat(f["date"][:10]) < today]
    print(f"{len(fires)} feux >= {a.min_ha} ha")

    def no_fire_near(lon, lat, d):
        return not any(abs((date.fromisoformat(g["date"][:10]) - d).days) <= 2 and km((lon, lat), (g["lon"], g["lat"])) < 25 for g in feats)

    jobs = []
    for f in fires:
        d = date.fromisoformat(f["date"][:10])
        ctrl = next((d + timedelta(days=k) for k in (-30, 30, -60, 60) if START + timedelta(days=1) <= d + timedelta(days=k) < today and no_fire_near(f["lon"], f["lat"], d + timedelta(days=k))), None)
        for kind, day in (("feu", d), ("témoin", ctrl)):
            if day is None:
                continue
            t0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=12)
            jobs.append((f, kind, day, [t0 + timedelta(hours=h) for h in range(36)]))
    flat = [(j, t) for j in range(len(jobs)) for t in jobs[j][3]]
    with ThreadPoolExecutor(a.workers) as ex:
        vals = list(ex.map(lambda jt: stats(jobs[jt[0]][0]["lon"], jobs[jt[0]][0]["lat"], jt[1]), flat))
    series = {}
    for (j, t), v in zip(flat, vals):
        series.setdefault(j, []).append((t, v))

    rules = {"ecart": lambda mx, md: mx - md >= a.thr, "ecart_et_intensite": lambda mx, md: mx - md >= a.thr and mx >= a.abs}
    # score continu pour l'AUC de la règle 2 : écart, compté seulement si le pixel est assez chaud
    scores = {"ecart": lambda mx, md: mx - md, "ecart_et_intensite": lambda mx, md: (mx - md) * (mx >= a.abs)}
    rows = []
    for j, (f, kind, day, _) in enumerate(jobs):
        s = [(t, v) for t, v in series[j] if v is not None]
        if not s:
            continue
        effis_t = datetime.fromisoformat(f["time"].replace("Z", "+00:00")) if f.get("time") else None
        row = {"id": f["id"], "commune": f.get("commune"), "area_ha": f["area_ha"], "kind": kind, "day": day.isoformat(), "valid_images": len(s),
               "effis_time": f.get("time"), "series": [[t.strftime("%Y-%m-%dT%H:%MZ"), mx, md] for t, (mx, md) in s]}
        for k, rule in rules.items():
            first = next((t for t, (mx, md) in s if rule(mx, md)), None)
            row[k] = {"max_score": max(scores[k](mx, md) for _, (mx, md) in s), "detected": first is not None,
                      "first": first.isoformat() if first else None,
                      "delay_vs_effis_h": round((first - effis_t).total_seconds() / 3600, 1) if first and effis_t and kind == "feu" else None}
        rows.append(row)
    out = {"source": "EUMETView, mtg_fd:rgb_firetemperature (MTG-I1 FCI)", "threshold_contrast": a.thr, "threshold_abs": a.abs, "min_ha": a.min_ha,
           "fires": sum(r["kind"] == "feu" for r in rows), "controls": sum(r["kind"] == "témoin" for r in rows), "rules": {}}
    for k in rules:
        fire = [r[k] for r in rows if r["kind"] == "feu"]; ctrl = [r[k] for r in rows if r["kind"] == "témoin"]
        delays = [x["delay_vs_effis_h"] for x in fire if x["delay_vs_effis_h"] is not None]
        by_size = {}
        for lo, hi in ((100, 200), (200, 500), (500, 1e9)):
            sel = [r[k]["detected"] for r in rows if r["kind"] == "feu" and lo <= r["area_ha"] < hi]
            if sel:
                by_size[f"{lo:.0f}-{hi:.0f} ha" if hi < 1e9 else f">= {lo:.0f} ha"] = {"n": len(sel), "detected": float(np.mean(sel))}
        out["rules"][k] = {"detection_rate": float(np.mean([x["detected"] for x in fire])), "false_alarm_rate_controls": float(np.mean([x["detected"] for x in ctrl])),
                           "auc_max_score": auc([x["max_score"] for x in fire], [x["max_score"] for x in ctrl]),
                           "delay_vs_effis_h_median": float(np.median(delays)) if delays else None,
                           "delay_vs_effis_h_q25_q75": [float(np.percentile(delays, 25)), float(np.percentile(delays, 75))] if delays else None,
                           "by_size": by_size}
    out["rows"] = rows
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/eval_mtg.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
