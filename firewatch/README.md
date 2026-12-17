# Fontainebleau FireWatch

Détection de feu et de fumée, puis estimation de la propagation, appliquées aux **incendies de juillet 2026 en forêt de
Fontainebleau**. Application de bureau (Rust + Tauri 2, interface MapLibre) en **deux espaces**, plus un serveur Python pour
les modèles lourds (SAM 3.1) sur un PC avec GPU.

| Espace | Contenu |
|---|---|
| **Carte · Propagation** | météo ERA5, indice forêt-météo (FWI), combustibles BD Forêt, relief, simulation du feu, ensemble Monte-Carlo, **prévision à 1 / 3 / 6 h**, **couche spectrale Sentinel-2 (NDVI, NDMI, cicatrice dNBR) et validation de la simulation**, communes exposées, caméras, fiches de données |
| **Vidéo · Détection** | une vidéo ou une photo → **YOLO** (local, Rust) et **SAM 3.1** (sur votre serveur) pour *fire*, *smoke*, *forest* ; observations avec heure et confiance, alertes, statut de géolocalisation, passage à la prévision |

## Correspondance avec la consigne (« Fire Detection and Spread Prediction »)

| § de la consigne | Où c'est traité |
|---|---|
| 1-2 Deux modèles, question : quelles cellules touchées dans 1, 3, 6 h ? | modèle 1 = espace Vidéo ; modèle 2 = espace Carte (bouton « Prévoir depuis l'instant affiché ») |
| 3 Données : fournisseur, licence, couverture, acquisition, SCR, résolution, variables, limites | bouton **Fiches de données** (onglet Couches) ; mêmes fiches ci-dessous |
| 4 Détecteur « fire, smoke, forest » | YOLO11 (`python/train_yolo11.py`, ONNX dans l'application) pour *fire*/*smoke* ; SAM 3.1 avec le texte *forest* pour la forêt |
| 3 Données spectrales (consigne : végétation) | `python/sentinel2_fire.py` : Sentinel-2 L2A libre, indices NDVI / NDMI / dNBR sur la grille de l'application |
| 5 Exemples aux instants t : prédicteurs connus à t, cible « touchée dans l'horizon » | `fw-cli examples` (Rust) + `python/spread_baseline.py` ; le modèle physique donne la même probabilité |
| 6 Couplage : garder observation ≠ sortie de modèle ; pas de front précis si incertain | une détection ne donne qu'une **direction** ; elle n'alimente la prévision que si la caméra est connue et la confiance suffisante ; la graine est un rayon (distance tirée au hasard), pas un point |
| 7 Open badge : Python, GitHub + README, présentation | voir « Open badge » plus bas |

## Lancer

```bash
# application de bureau
npm install
npm run tauri dev            # premier lancement : compilation + ~45 Mo de données ouvertes, puis cache

# serveur d'inférence (PC avec GPU) : voir « Serveur SAM 3.1 »
# entraînement YOLO11 : voir « Entraîner YOLO11 »

cargo test --workspace       # 33 tests (calcul, données, vision, client serveur)
npm run bench                # temps de calcul sans interface
```

Prérequis : Rust ≥ 1.77, Node ≥ 20 (Xcode sous macOS). Aucune clé d'API pour la carte : ERA5 (Open-Meteo), IGN et data.gouv.fr
sont ouverts.

## Couche spectrale Sentinel-2

`python python/sentinel2_fire.py` télécharge (sans clé) trois scènes Sentinel-2 L2A de la tuile 31UDP et écrit des grilles à 100 m, alignées sur la
carte, dans `data/spectral/` : **8/07** (avant, 0 % de nuages), **13/07 à 10:57 UTC** (feu en cours) et **20/07** (après, 0 % de nuages).
L'application les affiche (NDVI, NDMI avant le feu ; dNBR aux deux dates ; cicatrice ; carte d'**accord simulation / observation**) et valide la
simulation : cellules de forêt seulement (en juillet, les moissons font aussi varier le dNBR), deux foyers avec lutte.

| Seuil dNBR | 13/07 12:57 : observé / simulé (ha) | 20/07 : observé / simulé (ha) | précision · rappel · IoU | AUC de l'ensemble |
|---|---|---|---|---|
| 0,15 | 2 174 / 334 | 1 017 / 722 | 0,47 · 0,33 · 0,24 | 0,79 |
| 0,20 | 1 247 / 334 | 840 / 722 | 0,46 · 0,39 · 0,27 | 0,83 |
| **0,27** (USGS) | 864 / 334 | 698 / 722 | 0,42 · 0,44 · 0,27 | **0,86** |
| 0,35 | 754 / 334 | 604 / 722 | 0,39 · 0,47 · 0,27 | 0,87 |

Ce que cela dit, honnêtement :
- le 13/07, la cicatrice (≈ 860 ha à 0,27) rejoint le « plus de 800 ha » de la presse ; mais le dNBR de cette date est faussé par la fumée (7 000 ha à
  seuil 0,10) et la simulation n'en couvre qu'environ un tiers ;
- le 20/07, la **surface** simulée (722 ha) est proche de la surface observée (≈ 700 ha à 0,27) mais le **recouvrement** est modeste (IoU ≈ 0,27) :
  la forme et l'emplacement diffèrent ; l'ensemble classe pourtant les cellules brûlées avant les autres (AUC 0,83-0,87) ;
- les ~2 000 ha de la presse ne se retrouvent **pas** dans le dNBR forestier (600 à 1 450 ha selon le seuil) : un feu de sous-bois sous canopée
  change peu le NBR. Sentinel-2 sous-estime donc probablement la surface réellement parcourue ; la presse, elle, n'est pas un périmètre cartographié.

## Espace « Vidéo · Détection »

1. **Source** : une vidéo (MP4/WebM) ou une image ; l'**heure de début** (heure locale) fixe l'heure d'observation de chaque détection.
2. **YOLO local** : une image toutes les *x* secondes est envoyée au moteur Rust (`tract`, CPU, ~55 ms pour un YOLOv8n à 320 px).
   Le modèle est lu dans `models/` ; la fiche `models/<nom>.json` (écrite par `train_yolo11.py`) affiche ses métriques et un
   avertissement si le jeu d'entraînement était minuscule.
3. **SAM 3.1 sur votre serveur** : adresse + jeton, « Tester la connexion », textes `fire, smoke, forest`, puis « Segmenter ». Les
   images sont extraites dans l'application, envoyées au serveur (tâche asynchrone), les masques reviennent et se superposent à la vidéo.
4. **Observations** : heure, source, classe, **confiance**, surface du masque ; export JSON / CSV.
5. **Alertes** : règle de persistance *K détections sur N images* au-dessus d'un seuil de confiance.
6. **Du pixel à la carte** : azimut = azimut de la caméra + (position horizontale − ½) × champ de vision. Statuts affichés :
   *aucune* (caméra inconnue, ou classe « forest »), *faible* (confiance < seuil : non retenue comme front), *direction*
   (utilisable). Le bouton « Prévoir à 1 / 3 / 6 h » n'est actif que pour une observation utilisable ; il bascule sur la carte et
   lance l'ensemble à partir d'un **rayon** (distance inconnue : 1 à 15 km par défaut, tirée au hasard).

## Serveur SAM 3.1 (votre PC)

SAM 3.1 demande un GPU NVIDIA (CUDA), l'accès aux dépôts Hugging Face [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) et
`facebook/sam3` (accès restreint), Python 3.12+ et PyTorch 2.7+.

```bash
git clone https://github.com/facebookresearch/sam3 && pip install -e sam3
hf auth login                                   # jeton Hugging Face (lecture)
pip install -r python/server/requirements.txt
export FIREWATCH_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(24))')"
python python/server/firewatch_server.py --backend sam3 --host 0.0.0.0 --port 8765
```

Dans l'application, saisir `http://adresse-du-pc:8765` et le jeton, puis « Tester la connexion ». Sans jeton, le serveur refuse d'écouter
hors de `127.0.0.1`. Sur un réseau, préférez un tunnel SSH (`ssh -L 8765:localhost:8765 serveur`) ou un VPN. Le jeton est stocké en
clair dans le dossier de données de l'application (permissions 0600).

Routes : `GET /health`, `POST /v1/segment/image`, `POST /v1/segment/video` + `GET /v1/jobs/{id}`, `POST /v1/detect/yolo`.
`--backend mock` renvoie des masques **factices** pour tester toute la chaîne sans GPU (c'est ainsi que l'interface a été vérifiée) :
le seul élément non testé de bout en bout est donc le chargement réel de SAM 3 / 3.1, dont l'API suit le dépôt officiel.

## Entraîner YOLO11

```bash
pip install ultralytics roboflow pyyaml
python python/train_yolo11.py --roboflow myprojects-20ycu/fire-0fmjn/1      # clé : variable ROBOFLOW_API_KEY ou saisie masquée
python python/train_yolo11.py --data D-Fire/data.yaml --epochs 50            # jeu local (D-Fire, Pyro-SDIS…)
```

⚠️ **Le jeu Roboflow du notebook (`fire-0fmjn` v1) ne contient que 2 images d'entraînement et 1 de validation** : toutes les métriques
du notebook valaient 0 (précision, rappel, mAP). Le script refuse d'entraîner sous 100 images (`--force` pour un essai technique).
Il faut un jeu bien plus grand : une version plus fournie du projet Roboflow, [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset)
(~21 000 images, fire et smoke) ou [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) (fumée seulement, pas de flammes).
Le script exporte en ONNX (opset 12) dans `models/` ; l'application relit les noms de classes et la taille d'entrée dans le fichier.
YOLO11 (avec ses blocs d'attention) a été vérifié dans le moteur Rust avec un export public.
Le modèle fourni (`models/fire_smoke_cctv_yolov8n.onnx`, MIT, mAP@0,5 ≈ 0,74 d'après son auteur) sert de démonstration.

## Fiches de données

| Source | Fournisseur · licence | Couverture · acquisition | SCR · résolution | Variables | Limites |
|---|---|---|---|---|---|
| ERA5 | ECMWF / Copernicus, via Open-Meteo · licence Copernicus, API CC BY 4.0 (non commercial) | 1940 → aujourd'hui ; utilisé 28/02-16/07/2026 · horaire | WGS 84, 0,25° ≈ 25 km | T 2 m, HR, vent 10 m, précipitations | maille grossière, vent à 10 m, pas de couplage feu-atmosphère |
| FWI (FFMC, DMC, DC, ISI, BUI) | calculé (Van Wagner & Pickett 1985 ; FFMC horaire 1977) | idem · midi solaire + horaire | point d'allumage | indices, classes EFFIS | démarrage standard, entrées 25 km |
| BD Forêt® V2 | IGN · Licence Ouverte 2.0 (à confirmer sur le catalogue) | inventaire par département, millésimes variables | Lambert-93, unité ≈ 0,5 ha | type de formation, essence | datée, sans hauteur ni sous-bois |
| BD CARTO® | IGN · Licence Ouverte 2.0 | millésime courant | Lambert-93, ≈ 1:50 000 | communes, routes, occupation du sol | généralisée (chemins, plans d'eau étroits manquants) |
| RGE ALTI® | IGN · Licence Ouverte 2.0 | millésime variable | Lambert-93, 1 m → 200 m | altitude du sol | sol nu, pentes lissées |
| Sentinel-2 L2A | ESA / Copernicus, via Earth Search · données Sentinel libres | 8/07, 13/07, 20/07/2026 (tuile 31UDP) | UTM 31N → WGS 84, 10-20 m → 100 m | B04, B08/B8A, B11, B12, SCL → NDVI, NDMI, dNBR | nuages et fumée, moissons (faux positifs hors forêt), seuil statistique, sous-bois peu visible |
| Caméras OSM | contributeurs OpenStreetMap, data.gouv.fr · ODbL | instantané du 27/10/2024 | WGS 84 | `man_made=surveillance`, azimut | vidéosurveillance urbaine, azimut rare |
| Chronologie | presse, Wikipédia (CC BY-SA 4.0) | 8 juillet → 28 août 2026 | — | dates, heures, surfaces | contradictions entre sources, aucun périmètre cartographié |
| YOLO | modèle fourni : MIT ; vos poids : licence de votre jeu | démonstration (12 époques, CPU) | image, 320 px | boîtes, classe, confiance | confiance non calibrée ; jeu du cours trop petit |
| SAM 3.1 | Meta · licence Meta SAM, accès restreint | mars 2026 | image, résolution envoyée | masques par texte | candidats à valider ; aucune position géographique |

## Méthode (espace Carte)

1. **Météo** : ERA5 horaire de février à juillet 2026 à 4 nœuds de la grille, interpolés bilinéairement au point d'allumage.
2. **FWI canadien** (celui d'EFFIS) : FFMC, DMC, DC, ISI, BUI, FWI journaliers à midi solaire, plus un FFMC horaire. Le code reproduit les
   six valeurs de référence du jeu de test cffdrs.
3. **Combustibles** : BD Forêt (essence, type de formation) complétée par l'occupation du sol de BD CARTO, traduits en modèles FBP approchés.
4. **Propagation** : temps de parcours minimal (Dijkstra, 16 directions), 100 m ou 50 m ; vitesse en tête FBP(ISI, BUI), ellipse de
   rapport L/l FBP, pente RGE ALTI, temps de traversée continu entre les heures.
5. **Calage en deux temps** : k sur « plus de 800 ha » le soir du 12/07 (feu libre) ; efficacité de la lutte sur ~1 200 ha à 22 h le 13/07 ;
   surface finale (~2 000 ha) en **validation indépendante**.
6. **Prévision 1 / 3 / 6 h** : l'état observé à t est figé (cellules brûlées = sources) ; seuls vent, vitesse et lutte varient sur 200 membres.
   Depuis une détection : graine en **rayon** (position inconnue le long de la visée) au lieu d'un point.
7. **Exemples d'apprentissage** : pour chaque réalisation « vérité » (paramètres perturbés) et chaque instant t, 2 500 cellules non brûlées
   proches du front avec des prédicteurs connus à t (distance au front, vent projeté, ISI/BUI/FFMC, combustible, pente, heure) et trois cibles
   (touchée avant t+1 h, +3 h, +6 h) : `fw-cli examples` puis `python/spread_baseline.py` (validation croisée groupée par réalisation).

## Résultats

| | Observé (presse) | Simulé |
|---|---|---|
| Soirée du 12/07, 22 h | > 800 ha | 800 ha (calage, k = 1,07) |
| 13/07, 22 h, secteur de Noisy | ~ 1 200 ha | 1 199 ha (calage de la lutte : 2,9 % de la vitesse libre) |
| Fixation 14-15/07, deux foyers | ~ 2 000 ha | 1 455 ha (validation : −27 %) |
| Même scénario sans lutte | | 18 150 ha le 13/07 à 22 h |

- **Validation indépendante (Sentinel-2)** : AUC 0,83-0,87 de la probabilité d'ensemble contre la cicatrice du 20/07, IoU ≈ 0,27 (voir plus haut).
- Ensemble : bande p10-p90 de 216 à 2 083 ha à 22 h le 12/07 (observé : 800). Communes évacuées d'après la presse : Le Vaudoué (P = 88 %),
  Achères-la-Forêt (32 %).
- Prévision depuis l'état de 21 h le 12/07 (432 ha brûlés) : surface nouvelle médiane +693 / +729 / +783 ha à +1 / +3 / +6 h (p10-p90 très large).
- **Modèle appris** (160 000 exemples, 8 réalisations, étiquettes synthétiques) : AUC ≈ 0,98-0,99 pour le modèle physique *et* le modèle appris ;
  la probabilité physique est mal calibrée (Brier 0,014-0,017 contre 0,004-0,008 pour le modèle appris), car peu de cellules sont touchées après
  l'effet de la lutte (0,7-1,7 % de positifs). Avec des étiquettes simulées, le modèle appris imite le simulateur : ce n'est pas une preuve de
  performance sur le feu réel.

## Limites à garder en tête

- Chronologie et surfaces viennent de la presse et de Wikipédia (heures parfois estimées, signalées) ; positions des foyers approchées.
- ERA5 : maille de 25 km, vent à 10 m. AROME, ICON-D2 et IFS donnent un vent du même secteur (est-nord-est) : l'idée d'un feu « poussé vers
  Fontainebleau » le 13/07 n'apparaît pas dans ces données.
- La lutte est un seul facteur de vitesse après le 12/07 22 h ; FBP est conçu pour des forêts canadiennes ; les étiquettes de l'étape 7 sont simulées.
- Les caméras OSM sont de la vidéosurveillance urbaine, pas des vigies feu. Une détection image → carte donne une direction, jamais une position.
- Les détections YOLO fournies sont celles d'un petit modèle de démonstration (fausses alarmes dans les nuages) ; SAM produit des masques candidats.
- La fenêtre Tauri elle-même (WebView) n'a pas pu être lancée dans l'environnement de développement ; l'interface a été vérifiée dans Chrome avec
  les données du vrai moteur et le serveur en mode simulé.

## Open badge

La consigne demande : **implémenter le projet en Python**, créer un **GitHub avec un README**, **présenter le GitHub**, **expliquer les idées**, puis
partager le badge sur LinkedIn. Ce dépôt est construit en Rust pour l'application, mais la partie Python est complète et autonome :
`python/server/` (inférence SAM 3.1 / YOLO), `python/train_yolo11.py` (entraînement Roboflow / D-Fire), `python/export_onnx.py`,
`python/sentinel2_fire.py` (indices et cicatrice Sentinel-2), `python/spread_baseline.py` (exemples → modèle de propagation). Vérifiez auprès de votre encadrant que ce découpage répond bien au critère
« Python » (sinon, le modèle de propagation et le détecteur existent aussi sous forme de scripts Python ici ; seule la simulation physique
de référence est en Rust).

Pour publier :

```bash
git init && git add . && git commit -m "Fontainebleau FireWatch"
git remote add origin https://github.com/<vous>/fontainebleau-firewatch.git && git push -u origin main
```

Vérifiez avant de publier : les poids ou jeux de données tiers (licences), l'absence de jeton dans les fichiers, `models/*.onnx` (ignorés par git).

## Structure

```
crates/core    moteur de calcul pur (FWI, météo, combustibles, rasters, propagation, ensembles, prévision) + tests
crates/data    téléchargements, cache disque, service (init, simulate, ensemble, calibrate, forecast, export d'exemples), fw-cli
crates/vision  inférence YOLO (ONNX, tract), NMS, fw-detect
crates/remote  client du serveur d'inférence, réglages (jeton en 0600), fw-remote
src-tauri      commandes Tauri (init, simulate, ensemble, calibrate, forecast, detect, import_model, remote_call, réglages, export)
src            interface TypeScript : carte MapLibre, frise, panneaux, espace Vidéo
python         serveur d'inférence, entraînement YOLO11, export ONNX, grilles Sentinel-2, modèle de propagation appris
data/spectral  grilles Sentinel-2 produites par python/sentinel2_fire.py (ignorées par git)
models         modèle ONNX de démonstration
```

Sources : [Wikipédia](https://fr.wikipedia.org/wiki/Incendies_de_2026_dans_le_massif_forestier_de_Fontainebleau),
[Euronews](https://fr.euronews.com/2026/07/13/un-incendie-dampleur-exceptionnelle-sevit-dans-la-foret-de-fontainebleau-des-habitants-eva),
ERA5 (ECMWF / Copernicus) via Open-Meteo, IGN (BD CARTO®, BD Forêt® V2, RGE ALTI®), OpenStreetMap contributors, SAM 3.1 (Meta),
Ultralytics YOLO, [Sentinel-2 / Copernicus](https://commons.wikimedia.org/wiki/File:Wildfire_burns_in_Fontainebleau_Forest,_France_(P-070474-00-14).tiff)
(image du 13/07/2026, CC BY 4.0, non utilisée par les modèles).
