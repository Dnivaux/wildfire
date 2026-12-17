//! Couche spectrale Sentinel-2 (produite par python/sentinel2_fire.py) : lecture des grilles et validation de la simulation.
//! La validation est restreinte aux cellules FORESTIÈRES (BD Forêt) : en juillet, les moissons font aussi varier le dNBR.
use crate::model::Raster8;
use anyhow::{anyhow, Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use serde::Serialize;
use serde_json::Value;
use std::path::Path;

pub struct Spectral {
    pub meta: Value, pub nx: usize, pub ny: usize,
    pub ndvi: Vec<u8>, pub ndmi: Vec<u8>, pub dnbr_mid: Vec<u8>, pub dnbr_post: Vec<u8>, pub burnt_mid: Vec<u8>, pub burnt_post: Vec<u8>,
}

impl Spectral {
    pub fn load(dir: &Path, nx: usize, ny: usize) -> Result<Spectral> {
        let meta: Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).context("meta.json absent : lancez python/sentinel2_fire.py")?)?;
        let rd = |n: &str| -> Result<Vec<u8>> {
            let b = std::fs::read(dir.join(format!("{n}.u8"))).with_context(|| format!("{n}.u8 absent"))?;
            if b.len() != nx * ny { return Err(anyhow!("{n}.u8 : {} octets, {} attendus (la grille a changé ?)", b.len(), nx * ny)); }
            Ok(b)
        };
        Ok(Spectral { meta, nx, ny, ndvi: rd("ndvi_pre")?, ndmi: rd("ndmi_pre")?, dnbr_mid: rd("dnbr_mid")?, dnbr_post: rd("dnbr_post")?, burnt_mid: rd("burnt_mid")?, burnt_post: rd("burnt_post")? })
    }
}

#[derive(Serialize, Default, Clone)]
pub struct Score {
    pub obs_ha: f64, pub sim_ha: f64, pub tp: usize, pub fp: usize, pub fneg: usize,
    pub precision: f64, pub recall: f64, pub iou: f64, pub dice: f64,
    /// aire sous la courbe ROC de la probabilité d'ensemble contre la cicatrice observée
    pub auc: f64, pub brier: f64, pub forest_valid_cells: usize,
}

#[derive(Serialize)]
pub struct SpectralValidation { pub t_mid_min: f64, pub t_post_min: f64, pub mid: Score, pub post: Score, pub n_members: usize, pub threshold: f64 }

#[derive(Serialize)]
pub struct SpectralPayload {
    pub meta: Value, pub validation: SpectralValidation,
    pub ndvi: Raster8, pub ndmi: Raster8, pub dnbr_mid: Raster8, pub dnbr_post: Raster8,
    pub burnt_mid: Raster8, pub burnt_post: Raster8,
    /// 0 : rien ; 1 : brûlé observé ET simulé ; 2 : simulé seulement ; 3 : observé seulement
    pub agree_mid: Raster8, pub agree_post: Raster8,
}

pub fn raster(nx: usize, ny: usize, v: &[u8]) -> Raster8 { Raster8 { nx, ny, b64: B64.encode(v) } }

/// Aire sous la courbe ROC (rangs, ex æquo traités par rang moyen)
pub fn auc(scores: &[f32], labels: &[bool]) -> f64 {
    let (np, nn) = (labels.iter().filter(|&&l| l).count(), labels.iter().filter(|&&l| !l).count());
    if np == 0 || nn == 0 { return f64::NAN; }
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap());
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && scores[idx[j + 1]] == scores[idx[i]] { j += 1; }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j { if labels[idx[k]] { rank_sum += r; } }
        i = j + 1;
    }
    (rank_sum - np as f64 * (np as f64 + 1.0) / 2.0) / (np as f64 * nn as f64)
}

/// Compare simulation (booléens) et cicatrice observée (1 non brûlé, 2 brûlé) sur les cellules forestières valides.
pub fn score(obs: &[u8], forest: &[bool], sim: &[bool], prob: &[f32], cell_ha: f64) -> (Score, Vec<u8>) {
    let n = obs.len();
    let mut s = Score::default();
    let mut agree = vec![0u8; n];
    let (mut sc, mut lb) = (Vec::new(), Vec::new());
    let mut brier = 0.0;
    for i in 0..n {
        if !forest[i] || obs[i] == 0 { continue; }
        let (o, m) = (obs[i] == 2, sim[i]);
        s.forest_valid_cells += 1;
        if o { s.obs_ha += cell_ha; }
        if m { s.sim_ha += cell_ha; }
        match (o, m) { (true, true) => { s.tp += 1; agree[i] = 1; } (false, true) => { s.fp += 1; agree[i] = 2; } (true, false) => { s.fneg += 1; agree[i] = 3; } _ => {} }
        sc.push(prob[i]); lb.push(o);
        brier += ((prob[i] as f64) - if o { 1.0 } else { 0.0 }).powi(2);
    }
    let (tp, fp, fnn) = (s.tp as f64, s.fp as f64, s.fneg as f64);
    s.precision = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
    s.recall = if tp + fnn > 0.0 { tp / (tp + fnn) } else { 0.0 };
    s.iou = if tp + fp + fnn > 0.0 { tp / (tp + fp + fnn) } else { 0.0 };
    s.dice = if 2.0 * tp + fp + fnn > 0.0 { 2.0 * tp / (2.0 * tp + fp + fnn) } else { 0.0 };
    s.auc = auc(&sc, &lb);
    s.brier = if sc.is_empty() { f64::NAN } else { brier / sc.len() as f64 };
    (s, agree)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auc_perfect_random_ties() {
        assert!((auc(&[0.1, 0.2, 0.8, 0.9], &[false, false, true, true]) - 1.0).abs() < 1e-12);
        assert!((auc(&[0.9, 0.8, 0.2, 0.1], &[false, false, true, true]) - 0.0).abs() < 1e-12);
        assert!((auc(&[0.5, 0.5, 0.5, 0.5], &[false, true, false, true]) - 0.5).abs() < 1e-12);
    }
    #[test]
    fn score_counts_only_valid_forest_cells() {
        let obs = [2, 2, 1, 1, 0, 2];
        let forest = [true, true, true, true, true, false];
        let sim = [true, false, true, false, true, true];
        let prob = [0.9, 0.2, 0.8, 0.1, 0.5, 0.5];
        let (s, a) = score(&obs, &forest, &sim, &prob, 1.0);
        assert_eq!((s.tp, s.fp, s.fneg, s.forest_valid_cells), (1, 1, 1, 4));
        assert_eq!(a, vec![1, 3, 2, 0, 0, 0]);
        assert!((s.iou - 1.0 / 3.0).abs() < 1e-12 && (s.obs_ha - 2.0).abs() < 1e-12);
    }
}
