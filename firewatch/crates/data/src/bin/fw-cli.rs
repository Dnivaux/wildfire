//! Outil en ligne de commande : chargement, banc d'essai et génération de maquettes pour l'interface.
use anyhow::Result;
use firewatch_data::model::SimRequest;
use firewatch_data::service::{Progress, Service};
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    let cache = args.get(2).cloned().unwrap_or_else(|| "./cache".into());
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let progress = Arc::new(|p: Progress| eprintln!("[{:5.1}%] {}", p.pct, p.msg));
    match cmd {
        "effis" => {
            // fw-cli effis <cache> <dossier maquette> <année> : feux EFFIS en France (sert aussi de maquette navigateur)
            let out = args.get(3).cloned().unwrap_or_else(|| "./mock".into());
            let year: i32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2026);
            let c = firewatch_data::cache::Cache::new(&cache)?;
            let v = rt.block_on(firewatch_data::effis::fires_year(&c, year, year))?;
            eprintln!("EFFIS {year} : {} feux", v["count"]);
            std::fs::create_dir_all(&out)?;
            std::fs::write(format!("{out}/effis_{year}.json"), serde_json::to_vec(&v)?)?;
        }
        "bench" | "mock" => {
            let t = Instant::now();
            let svc = rt.block_on(Service::load(&cache, progress, firewatch_data::region::Region::fontainebleau()))?;
            eprintln!("chargement : {:.1} s", t.elapsed().as_secs_f64());
            let init = svc.init_payload();
            eprintln!("grille {}x{} à {} m | k calibré = {:.3} (cible {} ha -> {:.0} ha)", init.domain.nx, init.domain.ny, init.domain.cell_m,
                init.calibration.k.value, init.calibration.k.target_ha, init.calibration.k.area_ha);
            for c in &init.checks { eprintln!("  [{:10}] {:34} cible {:6.0} ha | avec lutte {:6.0} ha | feu libre {:7.0} ha", c.role, c.label, c.target_ha, c.sim_ha, c.free_ha); }
            let req = SimRequest::default();
            for cell in [100.0, 50.0] {
                let r = svc.simulate(&SimRequest { cell_m: Some(cell), ..req.clone() })?;
                eprintln!("simulation à {cell:.0} m : {:.0} ms | {} ha brûlés à 168 h | {} communes atteintes", r.elapsed_ms, r.burned_ha.round(), r.communes.len());
            }
            let e = svc.ensemble(&req)?;
            eprintln!("ensemble ({} membres) : {:.0} ms | {} communes avec P>0", e.n, e.elapsed_ms, e.communes.len());
            for c in e.communes.iter().take(8) { eprintln!("   {:25} P={:.0}% | arrivée médiane +{:.1} h après l'origine", c.name, c.p_touch * 100.0, c.eta[1] / 60.0); }
            if cmd == "mock" {
                let out = args.get(3).cloned().unwrap_or_else(|| "./mock".into());
                std::fs::create_dir_all(&out)?;
                std::fs::write(format!("{out}/init.json"), serde_json::to_vec(&*init)?)?;
                std::fs::write(format!("{out}/sim.json"), serde_json::to_vec(&svc.simulate(&req)?)?)?;
                std::fs::write(format!("{out}/simfree.json"), serde_json::to_vec(&svc.simulate(&SimRequest { free: Some(true), ..req.clone() })?)?)?;
                std::fs::write(format!("{out}/ens.json"), serde_json::to_vec(&e)?)?;
                let t21 = firewatch_data::context::local_to_min("2026-07-12T21:00");
                std::fs::write(format!("{out}/forecast.json"), serde_json::to_vec(&svc.forecast(&firewatch_data::model::ForecastRequest { t_min: t21, ..Default::default() })?)?)?;
                std::fs::write(format!("{out}/calib.json"), serde_json::to_vec(&svc.calibrate(&req)?)?)?;
                eprintln!("maquettes écrites dans {out}");
            }
        }
        "explore" => {
            let svc = rt.block_on(Service::load(&cache, progress, firewatch_data::region::Region::fontainebleau()))?;
            let init = svc.init_payload();
            let w = &init.weather;
            eprintln!("heure locale  T    HR  vent(m/s) d'ou  FFMC  ISI   BUI  FWI");
            for h in (4 * 24 + 12..4 * 24 + 56).step_by(2) {
                eprintln!("j+{:3} {:02}h  {:4.1} {:4.0} {:5.1}   {:4.0} {:5.1} {:5.1} {:5.1} {:5.1}", h / 24, h % 24, w.temp[h], w.rh[h], w.wind_ms[h], w.wind_dir[h], w.ffmc[h], w.isi[h], w.bui[h], w.fwi[h]);
            }
            let c = svc.calibrate(&SimRequest::default())?;
            eprintln!("calage : k = {:.3} | facteur de lutte = {:.3} (à partir de +{:.1} h) | fixation à +{:.0} h", c.calibration.k.value, c.calibration.supp.value, c.params.supp_from_min / 60.0, c.params.fix_min / 60.0);
            for k in &c.checks { eprintln!("   [{:10}] {:34} cible {:6.0} ha | avec lutte {:6.0} ha | feu libre {:7.0} ha", k.role, k.label, k.target_ha, k.sim_ha, k.free_ha); }
            let sim = svc.simulate(&SimRequest::default())?;
            let a: Vec<String> = [3, 6, 12, 20, 30, 40, 55, 70].iter().map(|h| format!("+{h}h:{:.0}", sim.area_h[4 * 24 + 17 + h])).collect();
            eprintln!("   surface simulée (avec lutte) depuis 17 h le 12/07 : {}", a.join("  "));
        }
        "spectral" => {
            let svc = rt.block_on(Service::load(&cache, progress, firewatch_data::region::Region::fontainebleau()))?;
            let dir = args.get(3).cloned().unwrap_or_else(|| "data/spectral".into());
            eprintln!("sensibilité au seuil de dNBR (forêt seulement, simulation à deux foyers, 200 membres) :");
            eprintln!("seuil | 13/07 12:57 : observé / simulé ha, IoU, AUC | 20/07 : observé / simulé ha, précision, rappel, IoU, AUC");
            let mut keep = None;
            for thr in [0.10, 0.15, 0.20, 0.27, 0.35] {
                let p = svc.spectral(std::path::Path::new(&dir), 200, thr)?;
                let (m, f) = (&p.validation.mid, &p.validation.post);
                eprintln!("{thr:.2}  | {:5.0} / {:4.0}  IoU {:.2}  AUC {:.2} | {:5.0} / {:4.0}  P {:.2}  R {:.2}  IoU {:.2}  AUC {:.2}", m.obs_ha, m.sim_ha, m.iou, m.auc, f.obs_ha, f.sim_ha, f.precision, f.recall, f.iou, f.auc);
                if (thr - 0.27).abs() < 1e-9 { keep = Some(p); }
            }
            if let (Some(o), Some(p)) = (args.get(4), keep) { std::fs::write(o, serde_json::to_vec(&p)?)?; eprintln!("écrit {o} (seuil 0,27)"); }
        }
        "examples" => {
            let svc = rt.block_on(Service::load(&cache, progress, firewatch_data::region::Region::fontainebleau()))?;
            let out = args.get(3).cloned().unwrap_or_else(|| "examples.csv".into());
            let t = Instant::now();
            let csv = svc.export_examples(8, 48, 11)?;
            std::fs::write(&out, &csv)?;
            eprintln!("{} lignes écrites dans {out} en {:.1} s", csv.lines().count() - 1, t.elapsed().as_secs_f64());
        }
        "region" => {
            // fw-cli region <cache> <lon> <lat> [AAAA-MM-JJTHH:00 UTC] : simulation non calibrée n'importe où en France
            let lon: f64 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(-1.2);
            let lat: f64 = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(44.4);
            let t = args.get(5).and_then(|v| firewatch_core::time::parse_hour(v)).unwrap_or_else(firewatch_core::time::now_hour_utc);
            let region = firewatch_data::region::Region::free(lon, lat, t)?;
            eprintln!("zone « {} » : emprise {:?}, {} h à partir de {}", region.name, region.bbox, region.hours, firewatch_core::time::fmt_hour(region.origin_h));
            let t0 = Instant::now();
            let svc = rt.block_on(Service::load(&cache, progress, region))?;
            let init = svc.init_payload();
            eprintln!("chargé en {:.1} s : grille {}x{}, {} communes, {} caméras, météo du {}", t0.elapsed().as_secs_f64(), init.domain.nx, init.domain.ny, init.communes["features"].as_array().map(|a| a.len()).unwrap_or(0), init.cameras.len(), init.origin_utc);
            let fwi_h: Vec<String> = [0usize, 6, 12, 24, 48].iter().filter(|&&h| h < init.weather.fwi.len()).map(|&h| format!("+{h}h:{:.0}", init.weather.fwi[h])).collect();
            eprintln!("FWI horaire : {} | T {:.0} °C, HR {:.0} %, vent {:.1} m/s à l'allumage", fwi_h.join(" "), init.weather.temp[6], init.weather.rh[6], init.weather.wind_ms[6]);
            let r = svc.simulate(&SimRequest::default())?;
            eprintln!("simulation non calibrée : {:.0} ms, {:.0} ha brûlés à +72 h, {} communes atteintes", r.elapsed_ms, r.burned_ha, r.communes.len());
            let f = svc.forecast(&firewatch_data::model::ForecastRequest { t_min: 360.0 + 180.0, ..Default::default() })?;
            eprintln!("prévision 1/3/6 h depuis +3 h : surface nouvelle p50 = {:?} ha", f.new_area_q.iter().map(|q| q[1].round()).collect::<Vec<_>>());
            if let Some(o) = args.get(6) { std::fs::write(o, serde_json::to_vec(&*init)?)?; eprintln!("charge utile écrite : {o}"); }
        }
        "national" => {
            // fw-cli national <cache> [résolution en degrés, 1.0 par défaut]
            let res: f64 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let c = firewatch_data::cache::Cache::new(&cache)?;
            let t0 = Instant::now();
            let nat = rt.block_on(firewatch_data::national::National::load(&c, progress, res))?;
            let p = nat.payload();
            eprintln!("carte nationale ({} nœuds, {res}°) en {:.0} s | mise à jour {} | partiel : {:?}", p.nodes, t0.elapsed().as_secs_f64(), p.updated_utc, p.partial);
            for (i, d) in p.days.iter().enumerate() {
                let s = p.class_share[i];
                eprintln!("{d}{} FWI max {:5.1} | très faible {:3.0} % · faible {:3.0} · modéré {:3.0} · élevé {:3.0} · très élevé {:3.0} · extrême {:3.0}", if i as i32 == p.today_idx { " (aujourd'hui)" } else { "              " }, p.max_fwi[i], s[0] * 100.0, s[1] * 100.0, s[2] * 100.0, s[3] * 100.0, s[4] * 100.0, s[5] * 100.0);
            }
            if let Some(d) = args.get(5) {
                let q = nat.payload_at(d);
                eprintln!("carte du {d} : FWI max {:?}", q.max_fwi.iter().map(|v| v.round()).collect::<Vec<_>>());
                for (i, day) in q.days.iter().enumerate() { let s = q.class_share[i]; eprintln!("  {day} : modéré+ {:3.0} % | élevé+ {:3.0} % | très élevé+ {:3.0} % | extrême {:3.0} %", (s[2] + s[3] + s[4] + s[5]) * 100.0, (s[3] + s[4] + s[5]) * 100.0, (s[4] + s[5]) * 100.0, s[5] * 100.0); }
                if let Some(o) = args.get(4) { std::fs::write(o, serde_json::to_vec(&q)?)?; eprintln!("écrit {o} (centre {d})"); }
            } else if let Some(o) = args.get(4) {
                std::fs::write(o, serde_json::to_vec(&p)?)?;
                if let Some(cs) = nat.cell_series(6.4, 43.3, &firewatch_core::time::date_string(firewatch_core::time::now_hour_utc())) { std::fs::write(format!("{o}.cell.json"), serde_json::to_vec(&cs)?)?; }
                eprintln!("écrit {o} et {o}.cell.json");
            }
            if let Some(cs) = nat.cell_series(2.6, 48.4, &firewatch_core::time::date_string(firewatch_core::time::now_hour_utc())) { eprintln!("point 48.4N 2.6E -> nœud {:.1}N {:.1}E à {:.0} km ; FWI : {:?}", cs.node_lat, cs.node_lon, cs.dist_km, cs.rows.iter().map(|r| r.fwi.round()).collect::<Vec<_>>()); }
        }
        "forecast" => {
            let svc = rt.block_on(Service::load(&cache, progress, firewatch_data::region::Region::fontainebleau()))?;
            let t0 = firewatch_data::context::local_to_min("2026-07-12T21:00");
            let f = svc.forecast(&firewatch_data::model::ForecastRequest { t_min: t0, ..Default::default() })?;
            eprintln!("prévision depuis 12/07 21:00 (état simulé, {:.0} ha brûlés) : {} membres, {:.0} ms", f.observed_ha, f.n, f.elapsed_ms);
            for (i, h) in f.horizons_h.iter().enumerate() { eprintln!("   +{h} h : surface nouvelle p10/p50/p90 = {:.0} / {:.0} / {:.0} ha", f.new_area_q[i][0], f.new_area_q[i][1], f.new_area_q[i][2]); }
            for c in f.communes.iter().take(5) { eprintln!("   {:22} P = {:.0} %", c.name, c.p_touch * 100.0); }
            // graine issue d'une caméra : direction connue, distance inconnue
            let o = firewatch_data::model::ObsSeed { lon: 2.43, lat: 48.30, az_deg: 55.0, d_min_km: 3.0, d_max_km: 12.0, t_min: t0 };
            let f = svc.forecast(&firewatch_data::model::ForecastRequest { t_min: t0, obs: Some(o), ..Default::default() })?;
            eprintln!("prévision depuis une détection (rayon 3-12 km) : dans la zone = {} ; surface p50 +1/+3/+6 h = {:?}", f.inside_domain, f.new_area_q.iter().map(|q| q[1].round()).collect::<Vec<_>>());
        }
        _ => eprintln!("usage : fw-cli <bench|mock|explore|forecast|examples|spectral|region|national> [dossier_cache] [dossier_sortie]"),
    }
    Ok(())
}
