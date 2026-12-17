//! Contexte de l'étude : emprise, chronologie des foyers, observations de référence. Les faits viennent de la presse
//! et de la synthèse Wikipédia consultées en 2026 ; les positions sont approchées (échelle du secteur).
use crate::model::{DataCard, Event, Reference};
use firewatch_core::time::{parse_hour, parse_minute};

/// Emprise d'étude (lon_min, lon_max, lat_min, lat_max)
pub const DOMAIN: [f64; 4] = [2.30, 2.82, 48.22, 48.52];
pub const BASE_CELL_M: f64 = 100.0;
/// Point d'allumage du foyer principal : milieu de l'A6 sur la commune de Noisy-sur-École (BD CARTO)
pub const A6: (f64, f64) = (2.5585, 48.3835);
/// Secteur de la Faisanderie (centre-ville de Fontainebleau, BD CARTO)
pub const FAISANDERIE: (f64, f64) = (2.6979, 48.4074);
pub const APREMONT: (f64, f64) = (2.6295, 48.4354);
pub const ARBONNE: (f64, f64) = (2.561, 48.4104);

pub const SEASON_START: &str = "2026-02-28";
pub const SEASON_END: &str = "2026-07-16";
/// minute 0 de la fenêtre : 8 juillet 2026 00:00, heure d'été (UTC+2)
pub const ORIGIN_UTC: &str = "2026-07-07T22:00";
pub const WINDOW_HOURS: usize = 192;
pub const UTC_OFFSET_H: i64 = 2;

pub fn origin_h() -> i64 { parse_hour(ORIGIN_UTC).unwrap() }

/// minutes depuis l'origine d'un instant local « YYYY-MM-DDTHH:MM » (heure d'été)
pub fn local_to_min(local: &str) -> f64 {
    (parse_minute(local).unwrap() - UTC_OFFSET_H * 60 - origin_h() * 60) as f64
}

pub fn events() -> Vec<Event> {
    let ev = |id: &str, kind: &str, local: &str, uncertain: bool, ll: Option<(f64, f64)>, label: &str, note: &str, area: Option<f64>| Event {
        id: id.into(), kind: kind.into(), t_min: local_to_min(local), local: local.into(), uncertain_time: uncertain,
        lon: ll.map(|p| p.0), lat: ll.map(|p| p.1), label: label.into(), note: note.into(), area_ha: area,
    };
    vec![
        ev("apremont-1", "earlier", "2026-07-08T13:00", false, Some(APREMONT), "Gorges d'Apremont, parcelle 713",
           "Feu de sous-bois dans un chaos rocheux ; environ 200 pompiers se relaient.", Some(1.7)),
        ev("apremont-2", "earlier", "2026-07-11T02:15", false, Some(APREMONT), "Gorges d'Apremont, autre parcelle",
           "Fixé dans l'après-midi après 12 largages d'hélicoptère (eau prélevée dans la Seine).", Some(4.5)),
        ev("a6", "main", "2026-07-12T17:30", true, Some(A6), "A6, Noisy-sur-École : foyer principal",
           "Départ sur le bas-côté de l'A6, en fin d'après-midi ; environ six départs identifiés dont deux de part et d'autre de l'autoroute. Cause : travaux à proximité (enquête en cours).", None),
        ev("arbonne", "secondary", "2026-07-13T12:00", true, Some(ARBONNE), "Arbonne-la-Forêt : départ de feu",
           "Départ signalé dans la commune ; date et heure non précisées dans les sources (placé à midi le 13/07). Enquête en cours.", None),
        ev("faisanderie", "secondary", "2026-07-13T15:00", false, Some(FAISANDERIE), "Faisanderie, Fontainebleau : second foyer",
           "Nouveaux départs derrière le campus de l'INSEAD à partir de 15 h ; départ distinct selon l'enquête (cause accidentelle rapportée).", None),
        ev("fixation", "info", "2026-07-15T00:00", true, None, "Feux déclarés fixés (14-15 juillet)",
           "Les sources divergent entre le 14 et le 15 juillet ; les feux ne sont déclarés éteints que le 28 août.", Some(2050.0)),
        ev("reprises", "resume", "2026-07-15T12:00", true, Some(FAISANDERIE), "Grand Parquet : reprises de feu",
           "Trois nouveaux foyers le 15/07 ; heure non précisée (placée à midi).", None),
    ]
}

pub fn references() -> Vec<Reference> {
    vec![
        Reference { id: "soir-12".into(), role: "calage-1".into(), label: "Soirée du 12/07 (provisoire)".into(), t_min: local_to_min("2026-07-12T22:00"), area_ha: 800.0,
            note: "« Plus de 800 ha » en soirée (estimation provisoire ; heure non précisée : 22 h supposée). Sert à caler la vitesse de propagation (feu libre).".into() },
        Reference { id: "soir-13".into(), role: "calage-2".into(), label: "22 h le 13/07 (secteur de Noisy)".into(), t_min: local_to_min("2026-07-13T22:00"), area_ha: 1200.0,
            note: "Préfecture, 22 h : plus de 1 300 ha dont environ 1 200 ha dans le secteur de Noisy-sur-École et 120 ha autour de la Faisanderie. Sert à caler l'effet de la lutte.".into() },
        Reference { id: "fixation".into(), role: "validation".into(), label: "Fixation, 14-15/07 (deux foyers)".into(), t_min: local_to_min("2026-07-15T00:00"), area_ha: 2000.0,
            note: "Environ 2 000 ha au total selon l'ONF et les médias (1 900 à 2 050 selon les sources). Non utilisé au calage : validation indépendante.".into() },
    ]
}

/// Communes citées comme évacuées par la presse (vérification croisée)
pub fn evacuated() -> Vec<String> { vec!["Achères-la-Forêt".into(), "Le Vaudoué".into()] }

pub fn sources() -> Vec<(String, String)> {
    vec![
        ("Wikipédia : Incendies de 2026 dans le massif forestier de Fontainebleau".into(), "https://fr.wikipedia.org/wiki/Incendies_de_2026_dans_le_massif_forestier_de_Fontainebleau".into()),
        ("Euronews : incendie d'ampleur exceptionnelle (13/07/2026)".into(), "https://fr.euronews.com/2026/07/13/un-incendie-dampleur-exceptionnelle-sevit-dans-la-foret-de-fontainebleau-des-habitants-eva".into()),
        ("ERA5 (ECMWF / Copernicus), via Open-Meteo".into(), "https://open-meteo.com/en/docs/historical-weather-api".into()),
        ("IGN BD CARTO® : communes, routes, occupation du sol".into(), "https://www.data.gouv.fr/datasets/bd-carto-r-1".into()),
        ("IGN BD Forêt® V2 : types de formations végétales".into(), "https://geoservices.ign.fr/bdforet".into()),
        ("IGN RGE ALTI® : altitudes".into(), "https://geoservices.ign.fr/rgealti".into()),
        ("Caméras de surveillance en France (OpenStreetMap)".into(), "https://www.data.gouv.fr/api/1/datasets/r/61fb14bf-ca9d-4f66-a7f8-736aa90c5795".into()),
    ]
}

/// Fiches de données : fournisseur, licence, couverture temporelle, date d'acquisition, SCR, résolution, variables, limites.
pub fn data_cards() -> Vec<DataCard> {
    let c = |id: &str, name: &str, provider: &str, license: &str, cover: &str, acq: &str, crs: &str, res: &str, vars: &str, lim: &str, url: &str| DataCard {
        id: id.into(), name: name.into(), provider: provider.into(), license: license.into(), time_coverage: cover.into(), acquisition: acq.into(),
        crs: crs.into(), resolution: res.into(), variables: vars.into(), limitations: lim.into(), url: url.into() };
    vec![
        c("era5", "ERA5, réanalyse atmosphérique horaire", "ECMWF / Copernicus C3S, via l'API d'archive Open-Meteo",
          "Licence Copernicus ; API Open-Meteo : CC BY 4.0 (usage non commercial)", "1940 à aujourd'hui (latence ~5 jours) ; utilisé : 28/02-16/07/2026",
          "horaire, assimilation d'observations", "WGS 84 (lat/lon), nœuds à 0,25°", "≈ 25-30 km, 1 h",
          "température 2 m, humidité relative 2 m, vent 10 m (vitesse, direction), précipitations",
          "Maille grossière : ne voit ni les brises locales ni la convection du feu ; vent à 10 m, pas en forêt.", "https://open-meteo.com/en/docs/historical-weather-api"),
        c("fwi", "Indice forêt-météo canadien (FWI) : FFMC, DMC, DC, ISI, BUI", "Calculé ici (Van Wagner & Pickett 1985 ; FFMC horaire Van Wagner 1977)",
          "produit dérivé d'ERA5", "28/02-16/07/2026", "midi solaire (11 h UTC) + horaire", "sans objet (série au point d'allumage)", "journalier / horaire",
          "FFMC, DMC, DC, ISI, BUI, FWI ; classes de danger EFFIS", "Démarrage standard (FFMC 85, DMC 6, DC 15) ; entrées de maille 25 km ; l'hydrologie du sol local n'est pas connue.", ""),
        c("bdforet", "BD Forêt® V2 : types de formations végétales", "IGN",
          "Licence Ouverte 2.0 (Etalab), à vérifier sur le catalogue IGN", "inventaire par département, millésimes variables", "photo-interprétation de prises de vue aériennes",
          "RGF93 / Lambert-93 (EPSG:2154), réexporté en WGS 84", "unité minimale de collecte ≈ 0,5 ha", "type de formation, essence dominante",
          "Données datées (peuplements coupés ou brûlés depuis) ; pas de hauteur ni de densité de sous-bois ; classes traduites en modèles FBP approchés.", "https://geoservices.ign.fr/bdforet"),
        c("bdcarto", "BD CARTO® : communes, routes, occupation du sol", "IGN", "Licence Ouverte 2.0 (Etalab)", "millésime courant du service WFS", "mise à jour continue par l'IGN",
          "RGF93 / Lambert-93, réexporté en WGS 84", "échelle ≈ 1:50 000 (précision métrique à décamétrique)", "communes (population), tronçons de route (importance, numéro), occupation du sol",
          "Généralisée : les petits chemins, coupe-feux et plans d'eau étroits manquent ; la classe « prairie » mêle cultures et herbe.", "https://www.data.gouv.fr/datasets/bd-carto-r-1"),
        c("rgealti", "RGE ALTI® : altitudes", "IGN", "Licence Ouverte 2.0 (Etalab)", "millésime variable selon la zone", "lidar et photogrammétrie",
          "RGF93 / Lambert-93, altitudes NGF", "1 m à la source ; rééchantillonné à 200 m puis à la maille de simulation", "altitude du sol",
          "Sol nu : la hauteur de la canopée n'est pas incluse ; pentes lissées par le rééchantillonnage.", "https://geoservices.ign.fr/rgealti"),
        c("sentinel2", "Sentinel-2 L2A : indices spectraux et cicatrice brûlée (dNBR)", "ESA / Copernicus, via le catalogue Earth Search (Element 84, AWS)",
          "Données Sentinel de Copernicus : accès libre, complet et ouvert (avec mention de la source)", "2015 à aujourd'hui, revisite ≈ 5 jours ; utilisé : 8/07, 13/07 et 20/07/2026 (tuile 31UDP)",
          "8/07 10:57 UTC (S2C), 13/07 10:57 UTC (S2B, feu en cours), 20/07 (S2A)", "UTM 31N, réexporté en WGS 84", "10-20 m à la source, moyenné à 100 m",
          "B04 rouge, B08/B8A proche IR, B11/B12 SWIR, masque SCL ; NDVI, NDMI, NBR, dNBR",
          "Nuages, ombres et fumée invalidés ou faussés ; moissons de juillet = faux positifs hors forêt ; seuil de dNBR statistique (0,27 = USGS modéré-faible) ; un feu de sous-bois sous canopée change peu le NBR ; NDMI corrèle l'humidité de la végétation sans la mesurer.",
          "https://registry.opendata.aws/sentinel-2-l2a-cogs/"),
        c("cameras", "Caméras de surveillance en France (OpenStreetMap)", "contributeurs OpenStreetMap, extraction data.gouv.fr", "ODbL 1.0 (OpenStreetMap contributors)",
          "instantané publié en 2024 (fichier du 27/10/2024)", "saisie bénévole, dates variables", "WGS 84", "position au mètre près si bien saisie",
          "étiquettes man_made=surveillance, camera:direction, camera:type", "Couverture incomplète ; surtout de la vidéosurveillance urbaine ; azimut renseigné pour une minorité.",
          "https://www.data.gouv.fr/api/1/datasets/r/61fb14bf-ca9d-4f66-a7f8-736aa90c5795"),
        c("press", "Chronologie et surfaces de l'incendie", "presse (Euronews, Le Monde…), synthèse Wikipédia, communiqués de la préfecture", "texte : CC BY-SA 4.0 (Wikipédia) ; faits cités",
          "8 juillet - 28 août 2026", "heures rapportées, parfois approximatives", "sans objet (positions placées d'après BD CARTO)", "surface en hectares, estimations provisoires",
          "date, heure, lieu, surface, communes évacuées", "Les surfaces et heures se contredisent parfois d'une source à l'autre ; aucune n'est un périmètre cartographié.", "https://fr.wikipedia.org/wiki/Incendies_de_2026_dans_le_massif_forestier_de_Fontainebleau"),
        c("yolo", "Détecteur YOLO feu / fumée", "fiacecson20/cctv-ai-fire-smoke (YOLOv8n) ou votre modèle YOLO11 entraîné sur Roboflow / D-Fire", "MIT (modèle fourni) ; jeu Roboflow : licence de la plateforme",
          "entraînement de démonstration (12 époques, CPU)", "images fixes, 320 px", "coordonnées image (pixels)", "320 × 320 (YOLOv8n fourni)",
          "boîtes, classe fire / smoke, confiance", "mAP@0,5 ≈ 0,74 d'après l'auteur ; confiance non calibrée ; fausses détections (nuages, brume) ; le jeu Roboflow du cours ne compte que 3 images.", "https://huggingface.co/fiacecson20/cctv-ai-fire-smoke"),
        c("sam31", "SAM 3.1 (segmentation et suivi vidéo par texte)", "Meta AI, exécuté sur votre PC serveur", "licence Meta SAM (accès restreint sur Hugging Face)",
          "mars 2026", "à l'exécution, sur les images ou la vidéo fournies", "coordonnées image (pixels)", "résolution de la vidéo envoyée (réduite avant envoi)",
          "masques et boîtes pour les textes « fire », « smoke », « forest »", "Masques candidats, à valider par un humain ; GPU CUDA requis ; ne donne aucune position géographique.", "https://huggingface.co/facebook/sam3.1"),
    ]
}
