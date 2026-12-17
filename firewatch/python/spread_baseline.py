#!/usr/bin/env python3
"""Modèle de propagation « appris » (consigne §5) : exemples construits à l'instant t, cible = cellule touchée à +1 / +3 / +6 h.

Entrée : examples.csv produit par `fw-cli examples <cache> examples.csv` (Rust). Chaque ligne = une cellule non brûlée à
l'instant t, avec uniquement des prédicteurs connus à t (distance au front, vent ERA5 projeté, ISI/BUI/FFMC, combustible,
pente, heure) et trois cibles (touchée avant t+1 h, t+3 h, t+6 h). La colonne p_phys_* est la probabilité du modèle physique
(ensemble Monte-Carlo) pour la même cellule.

Contrôle des fuites : validation croisée GROUPÉE par réalisation (truth_id) : aucune réalisation n'est à la fois dans
l'apprentissage et dans le test ; la cible n'entre jamais dans les prédicteurs.

AVERTISSEMENT : les étiquettes viennent du simulateur (réalisations perturbées), pas d'observations. Ce script valide la chaîne
« exemples → modèle → métriques » ; remplacez les cibles par des périmètres datés réels (EFFIS, Copernicus EMS, Sentinel-2)
avant d'en tirer une conclusion sur le feu réel.

    pip install pandas scikit-learn
    python python/spread_baseline.py examples.csv --out models/spread_baseline_report.json
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

FEATURES = ["d_front_m", "bearing_from_front_deg", "wind_ms", "wind_along_ms", "ffmc", "isi", "bui", "fuel_class", "ros_head_mmin",
            "slope_pct", "elev_m", "hour_of_day", "hours_since_ignition", "burned_ha"]
HORIZONS = {"1h": 1, "3h": 3, "6h": 6}


def evaluate(df: pd.DataFrame, h: str, use_phys: bool, folds: int = 4):
    cols = FEATURES + ([f"p_phys_{h}"] if use_phys else [])
    y = df[f"y_{h}"].to_numpy()
    pred = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=folds).split(df, y, groups=df["truth_id"]):
        m = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=200, categorical_features=[cols.index("fuel_class")], random_state=0)
        m.fit(df.iloc[tr][cols], y[tr])
        pred[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    return pred


def metrics(y, p):
    return {"auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"), "brier": float(brier_score_loss(y, p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="spread_baseline_report.json")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    print(f"{len(df):,} exemples · {df.truth_id.nunique()} réalisations · {df.t_obs_min.nunique()} instants d'observation")
    report = {"n_examples": int(len(df)), "n_truth": int(df.truth_id.nunique()), "note": "étiquettes synthétiques (simulateur)", "horizons": {}}
    print(f"{'horizon':8}{'positifs':>9}   {'physique (ensemble)':>24}   {'ML (prédicteurs seuls)':>24}   {'ML + physique':>20}")
    for h in HORIZONS:
        y = df[f"y_{h}"].to_numpy()
        phys = metrics(y, df[f"p_phys_{h}"].to_numpy())
        ml = metrics(y, evaluate(df, h, False))
        both = metrics(y, evaluate(df, h, True))
        report["horizons"][h] = {"positive_rate": float(y.mean()), "physics": phys, "ml": ml, "ml_plus_physics": both}
        f = lambda m: f"AUC {m['auc']:.3f} Brier {m['brier']:.3f}"
        print(f"{h:8}{y.mean():9.3f}   {f(phys):>24}   {f(ml):>24}   {f(both):>20}")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print("rapport écrit :", a.out)


if __name__ == "__main__":
    main()
