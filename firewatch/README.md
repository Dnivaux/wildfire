# FireWatch : détection de feu et de fumée, estimation de la propagation

Prototype réalisé pour le projet EFREI « Fire Detection and Spread Prediction ». Deux modèles distincts, reliés par des
observations datées et géoréférencées :

- **Modèle 1, détection** : feu, fumée et forêt visibles dans une image ou une vidéo (SAM 3.1 par invite texte, YOLO), avec
  position dans l'image, confiance et heure d'observation.
- **Modèle 2, propagation** : à partir de l'état du feu à l'instant *t*, probabilité que chaque cellule de 100 m soit touchée
  dans les **1, 3 et 6 heures** suivantes (combustibles, météo horaire, relief, ensemble Monte-Carlo).

Cas d'étude : les incendies de juillet 2026 en forêt de Fontainebleau (Noisy-sur-École, environ 2 000 ha).

## L'application en trois vues

| Vue | Contenu |
|---|---|
| **France** | Feux cartographiés par EFFIS, points chauds VIIRS 375 m et image satellite du jour (NASA GIBS), danger météo FWI, **Météosat MTG-FCI toutes les 10 min** (température du feu à 3,8 µm ou couleurs vraies). Frise annuelle des surfaces brûlées, lecture jour par jour ou par pas de 10 min. Un clic sur la carte simule un départ de feu au point choisi ou trace le signal feu Météosat de la journée en ce point. |
| **Fontainebleau 2026** | Simulation calée sur les surfaces rapportées, ensemble de 200 membres, prévision à 1, 3 et 6 h, validation Sentinel-2, couche Météosat à l'heure de la simulation. Frise : FWI, température, humidité, vent, surface brûlée. |
| **Détection vidéo** | Vidéo ou photo : feu et fumée (SAM 3.1 sur un serveur GPU, YOLO Pyronear local), **forêt et végétation** (segmentation de scène ADE20K dans l'image, part de forêt BD Forêt dans le champ de la caméra, structure LiDAR HD et Sylva), **vidéo thermique synchronisée** (points chauds, alertes RGB confirmées par le thermique), **analyse spectrale RGB** d'une vidéo classique (couleur et scintillement des flammes, sans serveur) ; observations horodatées, alertes par persistance, passage d'une observation à la prévision. |

![France](docs/france.png)
![Fontainebleau](docs/fontainebleau.png)
![Détection vidéo](docs/video.png)
![Forêt et végétation](docs/video_vegetation.png)
![RGB et thermique](docs/video_thermal.png)
![Météosat](docs/france_mtg.png)
![Analyse spectrale RGB](docs/video_spectral.png)

## Correspondance avec la consigne

| § | Exigence | Réalisation |
|---|---|---|
| 1 | Deux modèles connectés ; une détection décrit le visible, une estimation décrit un futur possible | Vue Détection vidéo (modèle 1), vue Fontainebleau (modèle 2). Les observations sont exportées à part (JSON, CSV) ; les probabilités sont affichées dans une couche distincte de l'état observé. |
| 2 | Quelles cellules seront touchées dans 1, 3 ou 6 h ? | Bouton « Prévoir depuis l'instant affiché » : 200 membres, carte de probabilité par cellule et surface nouvelle (médiane, p10-p90) à +1, +3, +6 h. |
| 3 | Pour chaque source : fournisseur, licence, couverture, acquisition, SCR, résolution, variables, limites | Bouton « Fiches de données » de l'application et tableau ci-dessous (21 sources). |
| 4 | Détecter feu, fumée et forêt | Vue Détection vidéo, bouton « Détecter feu, fumée et forêt ». **Feu et fumée** : SAM 3.1 (invites texte) et YOLO (Pyronear YOLO11s par défaut). **Forêt** : segmentation de scène ADE20K à chaque image (part d'arbres, d'herbe, de cultures, masque vert, observations `forest` exportées avec heure et confiance), part de forêt BD Forêt dans le champ de la caméra, structure de la végétation avant le feu (LiDAR HD et Sylva). **Multispectral** : vidéo thermique synchronisée avec la vidéo RGB (FLAME 2), Météosat 3,8 µm toutes les 10 min sur toute la France, et analyse spectrale RGB d'une vidéo classique (couleur et spectre temporel, scintillement des flammes à 1,5-12 Hz). Évaluations sur vidéos et images réelles (ci-dessous). |
| 5 | Grille de cellules ; exemples aux instants *t* ; prédicteurs connus à *t* ; cible « touchée pendant l'horizon » | Grille de 100 m (ou 50 m). `fw-cli examples` exporte, pour chaque *t*, des cellules non brûlées avec des prédicteurs connus à *t* (distance au front, vent projeté, ISI, BUI, FFMC, combustible, pente, heure) et trois cibles (+1, +3, +6 h) ; `python/spread_baseline.py` entraîne et valide (validation croisée groupée). |
| 6 | Garder la distinction observation / sortie de modèle ; pas de front précis si la détection est incertaine ou non géolocalisable | Une détection ne donne qu'une **direction** (azimut caméra + position horizontale × champ de vision). Elle n'alimente la prévision que si la caméra est connue et la confiance au-dessus du seuil ; la graine est un **rayon** dont la distance est tirée au hasard (1 à 15 km), jamais un point. Classe `forest` : contexte, jamais une graine. |
| 7 | Dépôt GitHub avec README, présentation, explication des idées | Ce fichier et le `README.md` à la racine du dépôt. |
| 8 | Références (Ultralytics, Pyro-SDIS, D-Fire, Sylva, article) | Utilisées et citées : voir « Références ». |

## Résultats

### Détection sur vidéo réelle (HPWREN FIgLib)

Six séquences de caméras fixes de surveillance des feux (Californie), une image par minute, 40 min avant et après l'allumage.
La vérité terrain est l'**instant d'allumage** (pas de boîtes). Alerte : 2 détections sur 3 images consécutives, seuil 0,35,
classe `smoke`. Commande : `python python/eval_video.py`.

| Détecteur | Séquences détectées | Fausses alarmes avant allumage | Délai médian | Rappel par image après allumage |
|---|---|---|---|---|
| SAM 3.1 (`smoke`, RTX 5090, 75 ms/image) | **6 / 6** | **0 / 6** | **8,5 min** | 0,80 |
| YOLOv8n de démonstration (CPU, 10 ms/image) | 2 / 6 | 1 / 6 (87 % des images avant allumage) | 12 min | 0,23 |

![Évaluation FIgLib](results/eval_video.png)

À lire avec prudence : six séquences seulement, choisies dans une bibliothèque où l'allumage est visible ; le score de SAM 3.1
après détection est une probabilité de suivi, presque constante, et non une confiance calibrée. Le YOLO fourni est un modèle
de démonstration (12 époques) : il sert de point de comparaison, pas de référence. Un constat pratique : **SAM 3.1 a besoin
d'images rapprochées**. Sur la séquence `20190716_FIRE_bl-s-mobo-c`, rien n'est détecté avec une image toutes les 8 min, la
fumée l'est à +17 min avec une image toutes les 4 min et à +6 min avec une image par minute (le suivi confirme un objet sur
plusieurs images). L'application échantillonne donc une image toutes les 0,5 s par défaut.

### Détection sur la vigie de Fontainebleau (Pyronear, Croix d'Augas)

103 images de la caméra Pyronear du SDIS 77 à la Croix d'Augas, en forêt de Fontainebleau (8 azimuts), dont 84 avec de la
fumée annotée par Pyronear. Commande : `python python/eval_images.py --sam --veg`.

| Détecteur | Images avec fumée détectées | Dont bien localisées | Fausses détections (19 images sans fumée) |
|---|---|---|---|
| YOLO11s Pyronear (CPU, 73 ms/image) | 82 / 84 (98 %) | 82 | 5 (26 %) |
| SAM 3.1 `smoke`, image entière | 15 / 84 (18 %) | 13 | 0 |
| SAM 3.1 `smoke`, 3 tuiles | 20 / 84 (24 %) | 17 | 0 |

Les panaches de cette vigie sont petits, au ras de l'horizon : un détecteur entraîné sur ce type de vue fait beaucoup mieux que
SAM 3.1 sans entraînement, qui reste en revanche sans fausse alarme. Le YOLO Pyronear a pu voir ces images à l'entraînement :
son score est probablement optimiste. Végétation (ADE20K) : 53 à 66 % de chaque image, essentiellement « tree ».

Détection de la forêt dans l'image : SAM 3.1 ne renvoie rien pour `forest`, `trees` ou `vegetation` sur les vues de vigie
(une forêt lointaine est une surface, pas un objet) ; la segmentation de scène ADE20K la reconnaît sur le massif plat de
Fontainebleau (58 % de « tree » sur la vue de l'azimut 161°) mais classe en « mountain » les versants boisés lointains
(Alpes-Maritimes, Californie). D'où les deux sources complémentaires : la BD Forêt dans le champ de la caméra, et le LiDAR.

### RGB et thermique (FLAME 2)

`python/eval_flame2.py` : quatre paires de vidéos FLAME 2 filmées par un drone à double caméra (brûlage dirigé, Arizona,
novembre 2021), une image toutes les 2 s. Les paires 1 et 2 sont filmées avant l'allumage (témoins sans feu), les paires 6
et 7 pendant le brûlage (feu visible sur toutes les images d'après les étiquettes FLAME 2). Le seuil thermique a été choisi
sur les paires 6 et 2, puis vérifié sur les paires 7 et 1.

| Part des images | Paire 6 (feu) | Paire 2 (sans feu) | Paire 7 (feu, test) | Paire 1 (sans feu, test) |
|---|---|---|---|---|
| SAM 3.1 sur le RGB : feu ou fumée (score ≥ 0,35) | 46 % | 0 % | 38 % | 0 % |
| Thermique, toute zone chaude (≥ 0,2 % de l'image) | 100 % | 100 % | 100 % | 100 % |
| Thermique, zone chaude compacte (0,2 à 5 %) | 99 % | 8 % | 100 % | 3 % |
| RGB ou thermique compact | 99 % | 8 % | 100 % | 3 % |

La vidéo thermique de ce drone est en fausses couleurs à échelle automatique : elle ne donne pas de température. La caméra
étale sa palette entre le plus froid et le plus chaud de la scène. Avec un feu, seules les flammes atteignent le haut de la
palette (1 à 2 % de l'image) ; sans feu, c'est un grand pan de sol chauffé par le soleil (14 à 16 %). D'où la règle de la zone
chaude compacte, utilisée par l'application. Le thermique voit les flammes sous la canopée et la fumée, là où le RGB n'en
voit que 38 à 46 % ; le RGB, lui, ne donne aucune fausse alarme. Réserves : quatre vidéos d'un seul brûlage ; les vols
témoins regardent l'horizon au-dessus d'une prairie, les vols avec feu la forêt à la verticale ; deux palettes différentes.
Une caméra radiométrique (FLAME 3, °C par pixel) permettrait un seuil absolu.

### Analyse spectrale RGB d'une vidéo classique (VisiFire)

Une vidéo ordinaire n'a que trois bandes du visible : on ne peut pas en tirer d'infrarouge ni de température. On peut en
revanche analyser la couleur de chaque pixel et son **spectre dans le temps** : une flamme scintille entre 1,5 et 12 Hz
(Töreyin et al., 2006). `src/spectral.ts` et `python/eval_spectral.py` appliquent le même algorithme : fenêtres de 2,4 s
d'images consécutives, transformée de Fourier de la luminance de chaque pixel, pixel « flamme » si sa couleur est
rouge-orangé, saturée et lumineuse **et** s'il scintille dans cette bande ; fenêtre retenue si au moins 0,3 % de l'image.

| Vidéos (fenêtres de 2,4 s) | Fenêtres marquées « flamme » |
|---|---|
| 11 feux filmés par caméra fixe (VisiFire, 10-15 images/s) | 97 % en moyenne (100 % pour 10 vidéos sur 11) |
| Circulation routière, sans feu | 8 % |
| Phares de voitures la nuit (pièges) | 50 % et 100 % |
| Drone FLAME 2 à 30 images/s : feu / sans feu | 61 % / 32 % |

La méthode trouve les flammes visibles d'une caméra fixe, mais les lumières de voitures la nuit la trompent et elle ne
convient pas à une caméra qui bouge (les mouvements du drone font varier les pixels comme des flammes). Il faut au moins
10 images/s : les vidéos FIgLib (une image par minute) et les vidéos de test réduites à 4-5 images/s ne s'y prêtent pas.
Elle complète SAM 3.1 et YOLO sans les remplacer. Seuils fixés à partir de ces mêmes vidéos (pas de jeu de test séparé).

### Météosat MTG-FCI sur les feux de France (EFFIS)

`python/eval_mtg.py` : 130 feux EFFIS d'au moins 100 ha en France entre août 2025 et décembre 2026. Pour chaque feu, une
image Météosat par heure, de la veille à midi jusqu'au jour de détection EFFIS à 23 h UTC, fenêtre d'environ 20 km autour du
centre du feu. Témoin : le même point aux mêmes heures, 30 jours avant ou après, sans feu EFFIS à moins de 25 km.

| Règle (canal 3,8 µm) | Feux détectés | Fausses alarmes (témoins) | AUC |
|---|---|---|---|
| Écart pixel le plus chaud - médiane ≥ 70 | 84 % | 3 % | 0,95 |
| **Écart ≥ 70 et pixel le plus chaud ≥ 150** (application) | **76 %** | **0 %** | 0,88 |

Avec l'écart seul, des nuages froids sur une partie de la fenêtre font baisser la médiane et un sol chauffé par le soleil
passe le seuil : pour Fontainebleau, un faux signal apparaît la veille à midi. La seconde condition l'élimine ; le premier
signal du feu de Fontainebleau tombe alors le 12/07 à 16 h UTC en images horaires (15 h 40 en images toutes les 10 min dans
l'application), environ 2 h avant la cartographie EFFIS. Délai médian par rapport à l'heure EFFIS : +1,3 h (quartiles -7 h et
+2,5 h), l'heure EFFIS étant celle de la première cartographie, pas de l'allumage. Détection selon la taille : 79 % entre 100
et 200 ha, 69 % entre 200 et 500 ha, 82 % au-delà. Réserves : les seuils 70 et 150 ont été fixés sur le seul feu de
Fontainebleau ; le canal 3,8 µm ne voit pas sous les nuages ; l'image est une composition colorée, pas une
température calibrée (le produit FRP d'EUMETSAT n'est disponible sur EUMETView que depuis le 23/07/2026).

### Propagation (Fontainebleau)

| | Observé (presse) | Simulé |
|---|---|---|
| Soirée du 12/07, 22 h | > 800 ha | 800 ha (calage de la vitesse, k = 1,07) |
| 13/07, 22 h | ~ 1 200 ha | 1 199 ha (calage de la lutte : 2,9 % de la vitesse libre) |
| Fixation 14-15/07, deux foyers | ~ 2 000 ha | 1 455 ha (validation indépendante : -27 %) |
| Sans lutte, 13/07 22 h | | 18 150 ha |

Validation par la cicatrice Sentinel-2 (dNBR > 0,27, forêt seulement) : AUC 0,86 de la probabilité d'ensemble contre la
cicatrice du 20/07 ; surface proche (722 ha simulés, environ 700 ha observés) mais recouvrement modeste (IoU 0,27).
Modèle appris sur les exemples de l'étape 5 : AUC 0,98 à 0,99, mieux calibré que la probabilité physique (Brier 0,004 à 0,008
contre 0,014 à 0,017). Les étiquettes étant simulées, le modèle appris imite le simulateur : ce n'est pas une preuve sur le feu réel.

### Végétation avant le feu (LiDAR HD IGN et Sylva)

`python/vegetation_lidar.py` applique la bibliothèque Sylva (notebook `vegetation_detection_sylva.ipynb`) au LiDAR aéroporté :
dalle `0668_6810` de 1 km², acquise le 7 mars 2024, brûlée à 49 % le 12 juillet 2026 (contour EFFIS). Grille de 20 m.

| Variable (médiane) | Cellules brûlées | Non brûlées | AUC |
|---|---|---|---|
| Hauteur de canopée p95 | 18,1 m | 16,6 m | 0,65 |
| Couvert au-dessus de 2 m | 0,63 | 0,58 | 0,64 |
| Sous-bois 0,5-2 m | 0,039 | 0,049 | 0,42 |

Le feu a parcouru la partie la plus haute et la plus fermée de la dalle. C'est une association sur une seule dalle (cellules
voisines non indépendantes, acquisition hivernale sans feuilles, lutte non prise en compte), pas une relation causale.

![LiDAR](results/lidar_0668_6810/figure.png)

## Entraînements

Machine : RTX 5090 (32 Go), 24 cœurs, 62 Go de RAM, environnement `.venv-sam3` (PyTorch 2.11, Ultralytics 8.4).
Les détecteurs utilisés jusqu'ici (YOLO Pyronear, YOLO de démonstration, SAM 3.1, ADE20K) sont **pré-entraînés** ; les
modèles ci-dessous sont entraînés dans ce dépôt.

| Modèle | Données | Réglages | Durée | État |
|---|---|---|---|---|
| Propagation : gradient boosting (`spread_baseline.py`) | 160 000 cellules simulées (8 réalisations × 8 instants, `fw-cli examples`) | 3 horizons × 2 variantes × 4 plis groupés = 24 ajustements | **2,4 s** d'export + **10 s** d'apprentissage et validation (CPU) | terminé |
| YOLO11s feu et fumée | D-Fire : 15 499 entraînement, 1 722 validation, 4 306 test | 640 px, lots de 32, 50 époques max, arrêt après 10 sans progrès, cache RAM | **25 min** (48 époques × 31 s) | terminé, arrêt anticipé (meilleure époque : 38) |
| YOLO11s fumée de vigie | Pyro-SDIS **sans la Croix d'Augas** : 10 276 entraînement, 1 009 validation | 1024 px (comme Pyronear), lots de 16, mêmes règles | **35 min** (42 époques × 50 s, interrompu à la 37e puis repris) | terminé, arrêt anticipé (meilleure époque : 32) |
| YOLO11n (notebook du cours) | Roboflow `fire-0fmjn` v1 : 2 images | 20 époques | 18 s | sans valeur : toutes les métriques à 0 |

### YOLO11s sur D-Fire

| Époque | Temps écoulé | mAP50 | mAP50-95 |
|---|---|---|---|
| 1 | 48 s | 0,381 | 0,184 |
| 10 | 5,3 min | 0,667 | 0,366 |
| 20 | 10,4 min | 0,759 | 0,434 |
| 30 | 15,5 min | 0,794 | 0,463 |
| **38 (meilleure)** | 19,5 min | **0,797** | **0,471** |
| 47 | 24,0 min | 0,787 | 0,465 |

Courbe d'apprentissage en validation : le modèle plafonne dès la 30e époque, l'arrêt anticipé coupe à la 48e et garde
la 38e. Meilleur modèle, sur la validation et sur le **test** réservé (4 306 images jamais vues) :

| Jeu | Précision | Rappel | mAP50 | mAP50-95 | mAP50 fumée | mAP50 feu |
|---|---|---|---|---|---|---|
| Validation (1 722) | 0,787 | 0,743 | 0,797 | 0,471 | 0,837 | 0,758 |
| **Test (4 306)** | **0,782** | **0,719** | **0,778** | **0,449** | **0,837** | **0,719** |

L'écart entre validation et test est faible (mAP50 -0,02) : pas de surapprentissage notable. Fiche : `models/yolo11s_dfire.json`.

### YOLO11s sur Pyro-SDIS

| Époque | mAP50 | mAP50-95 |
|---|---|---|
| 1 | 0,436 | 0,208 |
| 10 | 0,683 | 0,370 |
| 20 | 0,744 | 0,441 |
| **32 (meilleure)** | **0,772** | **0,473** |
| 42 (arrêt) | 0,770 | 0,468 |

Meilleur modèle en validation (1 009 images, 1024 px) : précision 0,778, rappel 0,708, mAP50 0,771, mAP50-95 0,472.
Pyro-SDIS n'a pas de jeu de test séparé : le test est la caméra de la Croix d'Augas, retirée de l'entraînement (ci-dessous).
L'entraînement, coupé à la 37e époque, a été repris depuis `last.pt` (`--resume`) sans perte. Fiche : `models/yolo11s_pyrosdis.json`.

### Les modèles entraînés sur les jeux de test du projet

Évaluation par les mêmes scripts que plus haut, YOLO en ONNX sur CPU, classe fumée, seuil 0,35, alerte 2 images sur 3
(FIgLib) ; seuil 0,25 par image (Croix d'Augas).

| Détecteur | FIgLib : séquences détectées | FIgLib : fausses alarmes | FIgLib : délai médian | FIgLib : rappel par image | Croix d'Augas : fumée détectée (84) | Croix d'Augas : fausses détections (19) |
|---|---|---|---|---|---|---|
| **YOLO11s Pyro-SDIS (entraîné ici, Croix d'Augas exclue)** | **6 / 6** | **0 / 6** | **3 min** | 0,68 | **67 (80 %)**, dont 64 bien localisées | 5 (26 %) |
| **YOLO11s D-Fire (entraîné ici)** | **6 / 6** | **0 / 6** | **6 min** | 0,66 | 20 (24 %) | 5 (26 %) |
| YOLO11s Pyronear (pré-entraîné) | 6 / 6 | 1 / 6 | 3 min | 0,70 | 82 (98 %), probablement optimiste | 5 (26 %) |
| SAM 3.1 `smoke` (sans entraînement) | 6 / 6 | 0 / 6 | 8,5 min | 0,80 | 15 (18 %) | 0 |
| YOLOv8n de démonstration | 2 / 6 | 1 / 6 | 12 min | 0,23 | | |

Le modèle D-Fire, appris sur des images prises au sol et de près, transpose bien aux caméras HPWREN (aucune fausse alarme,
2,5 min plus tôt que SAM 3.1) mais rate les panaches minuscules au ras de l'horizon de la Croix d'Augas : à 640 px, un
panache de quelques pixels disparaît. C'est ce que vise le second entraînement (Pyro-SDIS, vues de vigie, 1024 px).

Le modèle Pyro-SDIS, entraîné **sans aucune image de la Croix d'Augas**, y détecte 80 % des images avec fumée (contre 24 %
pour D-Fire et 18 % pour SAM 3.1), pour le même nombre de fausses détections. Sur FIgLib, il alerte aussi vite que le
YOLO11s de Pyronear (3 min) sans sa fausse alarme. Le YOLO de Pyronear reste devant à la Croix d'Augas (98 %), mais il a
probablement vu ces images : notre 80 % est mesuré sur une caméra inconnue du modèle, c'est le chiffre honnête.
Résultats : `results/train/`. Inférence CPU : 86 ms par image à 640 px (D-Fire), 80 à 98 ms à 1024 px (Pyro-SDIS).

### Précision : par boîte ou par image

Les précisions d'Ultralytics (0,78 sur D-Fire, 0,78 sur Pyro-SDIS) se comptent **par boîte** : une boîte prédite n'est
juste que si elle recouvre une boîte annotée à 50 % (IoU 0,5). Sur un panache aux bords flous, une alerte correcte mais
mal cadrée compte comme une erreur. Pour une alerte, la question est « y a-t-il de la fumée dans cette image ? » : on mesure
donc aussi la précision **par image** (`python/eval_thresholds.py` sur les jeux d'entraînement, `python/eval_images.py`
sur la Croix d'Augas).

| Jeu | Modèle | Précision par boîte (seuil F1) | Précision par image | Rappel par image | Seuil |
|---|---|---|---|---|---|
| D-Fire test (4 306 images, 2 005 sans feu ni fumée) | YOLO11s D-Fire | 0,78 | **0,977** | 0,976 | 0,20 |
| Pyro-SDIS validation (1 009, dont 133 sans fumée) | YOLO11s Pyro-SDIS | 0,78 | **0,962** | 0,946 | 0,10 |
| Croix d'Augas (103, dont 19 sans fumée), caméra jamais vue | YOLO11s Pyro-SDIS | | **0,931** | 0,798 | 0,25 |
| Croix d'Augas | YOLO11s Pyro-SDIS | | **0,951** | 0,690 | 0,35 |
| FIgLib (6 séquences, 1 alerte = 2 images sur 3) | YOLO11s Pyro-SDIS | | **6 alertes justes sur 6**, 0 fausse | 6 / 6 | 0,35 |

Par image, l'objectif de 90 % de précision est atteint sur tous les jeux avec le modèle adapté ; le modèle D-Fire, lui, reste
entre 0,80 et 0,89 à la Croix d'Augas (tableau ci-dessous). Par boîte, il faut monter le seuil à 0,54 (fumée D-Fire,
rappel 0,68) ou 0,59 (Pyro-SDIS, rappel 0,48) : `results/train/thresholds_*.json`.

Précision et rappel par image à la Croix d'Augas selon le seuil (84 images avec fumée, 19 sans) :

| Seuil | 0,25 | 0,35 | 0,45 | 0,55 | 0,65 |
|---|---|---|---|---|---|
| YOLO11s Pyro-SDIS : précision / rappel | 0,93 / 0,80 | 0,95 / 0,69 | 0,96 / 0,54 | 0,97 / 0,40 | 1,00 / 0,20 |
| YOLO11s D-Fire : précision / rappel | 0,80 / 0,24 | 0,80 / 0,19 | 0,86 / 0,14 | 0,89 / 0,10 | 1,00 / 0,05 |

Limites : ces précisions dépendent de la part d'images avec fumée (82 % à la Croix d'Augas, bien plus qu'en surveillance
réelle, où presque toutes les images sont vides) ; seules 19 images sans fumée et 6 séquences vidéo les mesurent. Trois des
cinq « fausses » détections de la Croix d'Augas sont aussi signalées par le YOLO de Pyronear, entraîné séparément, et
deux montrent un petit panache blanc à l'horizon (azimut 161, images 13 et 22) : probablement de la fumée non annotée, ce qui
sous-estimerait la précision.

### Fuite de données évitée (Pyro-SDIS)

Pyro-SDIS contient la caméra de la **Croix d'Augas** (27 vues, 1 093 images), celle du jeu de test de Fontainebleau. Ces
images sont retirées de l'entraînement et de la validation (`python/prepare_datasets.py`) : le modèle est testé sur une
caméra qu'il n'a jamais vue. Le YOLO11s officiel de Pyronear, lui, a probablement vu ces images (voir plus haut).

### Propagation

Le modèle appris (résultats dans « Propagation (Fontainebleau) ») s'entraîne en quelques secondes : 160 000 exemples et
14 prédicteurs suffisent à un gradient boosting sur CPU. Le coût est dans la simulation qui produit les étiquettes, pas dans
l'apprentissage. Rapport : `results/spread_baseline.json`.

### Reproduire

```bash
hf download pyronear/pyro-sdis --repo-type dataset --local-dir datasets/raw/pyro-sdis      # 1,3 Go
hf download Stevebirth/fire-ulm-dfire --repo-type dataset --local-dir datasets/raw/dfire   # 3,1 Go (copie vérifiée SHA-256)
python python/prepare_datasets.py pyro-sdis
python python/prepare_datasets.py dfire
python python/train_yolo11.py --data datasets/dfire_yolo/data.yaml --model yolo11s.pt --imgsz 640 --batch 32 --cache ram --name yolo11s_dfire
python python/train_yolo11.py --data datasets/pyro_sdis/data.yaml --model yolo11s.pt --imgsz 1024 --batch 16 --cache ram --name yolo11s_pyrosdis
python python/eval_thresholds.py runs/yolo11s_dfire/weights/best.pt datasets/dfire_yolo/data_portable.yaml --split test --imgsz 640
python python/eval_thresholds.py runs/yolo11s_pyrosdis/weights/best.pt datasets/pyro_sdis/data_portable.yaml --split val --imgsz 1024
python python/eval_images.py --model models/yolo11s_pyrosdis.onnx --out results/train/eval_fontainebleau_yolo11s_pyrosdis.json
python python/eval_video.py --no-sam --model models/yolo11s_pyrosdis.onnx --out results/train/eval_video_yolo11s_pyrosdis
target/release/fw-cli examples ~/.cache/fr.efrei.firewatch/data datasets/examples.csv
python python/spread_baseline.py datasets/examples.csv --out results/spread_baseline.json
```

Chaque entraînement YOLO écrit `models/<nom>.onnx` et une fiche `models/<nom>.json` : jeu, durée, époques, métriques en
validation et en test. Un entraînement interrompu se reprend avec `--resume` (mêmes réglages, lus dans `runs/<nom>/args.yaml`) ;
`--export-only` refait validation, test et export ONNX sans réentraîner.

## Installation et lancement

```bash
# application de bureau (Rust + Tauri 2, interface MapLibre)
npm install
npm run tauri dev            # premier lancement : compilation et environ 45 Mo de données ouvertes, puis cache
cargo test --workspace       # 40 tests (FWI, propagation, données, vision, client serveur)
```

Prérequis : Rust 1.77 ou plus, Node 20 ou plus. Aucune clé d'API. Sous Linux avec un GPU NVIDIA, l'application désactive le
rendu DMA-BUF de WebKitGTK (`WEBKIT_DISABLE_DMABUF_RENDERER=1`), qui laisse souvent la carte WebGL noire.

### Serveur SAM 3.1 (PC avec GPU NVIDIA)

Accès accordé au dépôt Hugging Face [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) (accès sur demande), puis :

```bash
uv venv --python 3.12 .venv-sam3 && export VIRTUAL_ENV=$PWD/.venv-sam3
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # cu128 : nécessaire pour les RTX 50xx
git clone https://github.com/facebookresearch/sam3 third_party/sam3 && uv pip install -e third_party/sam3
uv pip install einops pycocotools psutil scipy onnxruntime matplotlib onnx onnxslim -r python/server/requirements.txt
hf auth login
.venv-sam3/bin/python python/server/firewatch_server.py --port 8765      # environ 25 s de chargement, 7 Go de mémoire GPU
```

L'application teste le serveur au démarrage (`http://127.0.0.1:8765`). Pour un serveur distant : `FIREWATCH_TOKEN`, `--host
0.0.0.0`, de préférence derrière un tunnel SSH. `python/sam31.py` contourne deux défauts du dépôt `sam3` de décembre 2026 : un
argument `offload_state_to_cpu` refusé par le modèle multiplex, et des branches du détecteur exécutées hors du contexte bfloat16.
`--backend mock` renvoie des masques factices pour tester l'interface sans GPU.

### Jeux de test et évaluations

```bash
python python/test_data.py models             # modèles ONNX (YOLO Pyronear et démonstration), ignorés par git
python python/test_data.py fontainebleau      # vigie Pyronear de la Croix d'Augas, par azimut, avec boîtes de fumée
python python/test_data.py figlib --n 6       # HPWREN FIgLib : images, vidéo MP4 reconstruite, instant d'allumage
python python/test_data.py pyronear --n 200   # Pyronear, caméras françaises, boîtes de fumée (format YOLO)
python python/test_data.py flame2 --pair 6    # FLAME 2 : vidéos RGB et thermique synchronisées (paires 1 à 7)
python python/eval_flame2.py                  # FLAME 2 : SAM 3.1 sur le RGB, points chauds thermiques, fusion
python python/eval_mtg.py --min-ha 100        # Météosat MTG-FCI : signal feu sur les feux EFFIS de France
python python/test_data.py visifire           # VisiFire : feux filmés par caméra fixe et pièges sans feu (MP4)
python python/eval_spectral.py                # analyse spectrale RGB : couleur et scintillement des flammes
python python/eval_video.py                   # FIgLib : YOLO et SAM 3.1, délai de détection et fausses alarmes
python python/eval_images.py --sam --veg      # Croix d'Augas : détection par image, localisation, végétation
python python/vegetation_lidar.py             # LiDAR HD et Sylva sur la zone brûlée
python python/train_yolo11.py --data D-Fire/data.yaml --epochs 50   # entraînement YOLO11 (D-Fire, Pyro-SDIS)
```

Les vidéos du jeu Pyronear 2025 (9,3 Go, `pyronear/wildfires2025`, dossier `videos`) conviennent pour une évaluation plus large.

### Tester la vue Détection vidéo

1. Lancer le serveur SAM 3.1 (ci-dessus), puis l'application : `npm run tauri dev`. La pastille en haut à droite doit
   afficher « SAM 3.1 : NVIDIA … » ; sinon, dans la vue, « Tester la connexion ».
2. **Fumée et forêt sur Fontainebleau** : « Choisir une vidéo ou une image », prendre
   `data/test/fontainebleau/azimut_161/croix_augas_azimut_161.mp4` (ou une photo de `data/test/pyro25/` dont le nom contient
   `croix-augas`). La caméra et son azimut sont reconnus d'après le nom du fichier. Cliquer « Détecter feu, fumée et forêt » :
   masque vert de végétation, observations `forest`, section « Forêt et végétation » (image, champ de la caméra, LiDAR).
   Puis « Analyser avec YOLO » : boîtes de fumée du modèle Pyronear. Ces vidéos assemblent des images prises à des jours
   différents : préférer YOLO ou l'analyse image par image au suivi vidéo de SAM.
3. **Départ de feu réel** : `data/test/figlib/20170520_FIRE_lp-s-iqeye/20170520_FIRE_lp-s-iqeye.mp4`, « Détecter feu, fumée
   et forêt » : la fumée apparaît vers la moitié de la vidéo (l'allumage), l'alerte se déclenche après 3 détections sur 5 images.
4. **Couplage avec la propagation** : avec la vidéo de la Croix d'Augas chargée, régler « Début (heure locale) » sur
   12/07/2026 21:00 (fenêtre du cas d'étude), cliquer une observation `smoke` (baisser « Confiance min. » à 0,30 si le bouton reste grisé), puis « Prévoir à 1, 3 et
   6 h » : la carte Fontainebleau s'ouvre avec le rayon de visée et la probabilité de propagation. C'est un test fonctionnel
   (images de 2024 rejouées à la date du feu), pas une observation réelle du feu de 2026.
5. **RGB et thermique (FLAME 2)** : « Choisir une vidéo ou une image », sélectionner ensemble
   `data/test/flame2/pair6/flame2_pair6_rgb.mp4` et `flame2_pair6_ir.mp4` (Ctrl + clic). La vidéo thermique s'affiche en
   vignette synchronisée (clic pour l'agrandir). « Analyser le thermique » (local, sans serveur) ou « Détecter feu, fumée et
   forêt » : zone chaude en orange, observations `hotspot`, courbe thermique dans la frise, alertes « confirmées thermique »
   et tableau RGB / thermique / les deux. Témoin sans feu : `data/test/flame2/pair2` (peu de points chauds compacts).
6. **Analyse spectrale RGB** (vidéo classique, sans serveur) : charger `data/test/visifire/forest2.mp4`. Les images/s sont
   mesurées au chargement (15). « Analyser le spectre RGB » : flammes qui scintillent en orange sur l'image, spectre moyen
   des pixels flamme et des autres pixels, fréquence dominante, végétation verte, observations `spectre RGB`. Pièges :
   `CarLights2.mp4` (fausse alarme attendue), `Car_Counting.mp4` (peu de fenêtres marquées).
7. **Exports** : « Exporter JSON / CSV » (observations avec heure, classe, confiance, boîte, azimut et statut de géolocalisation).
8. **Sans GPU** : `python python/server/firewatch_server.py --backend mock` (masques factices) pour vérifier l'interface.

### Tester Météosat (vue France)

1. Vue **France**, couche « Météosat MTG, toutes les 10 min ». Le curseur sous la couche règle l'heure (UTC) ; la lecture
   et les flèches du clavier avancent de 10 min (Maj + flèche : un jour).
2. Choisir le 12/07/2026 vers 16 h UTC : le feu de Fontainebleau apparaît en rouge vif au sud-ouest de Melun.
3. Cliquer la carte à cet endroit, puis « Signal Météosat de la journée » : courbe des 144 images du jour, premier signal feu
   à 15 h 40 UTC. Fonctionne partout en France (et en Europe) depuis le 5 août 2025, sans compte ni clé.
4. Dans la vue Fontainebleau 2026, la même couche suit l'heure de la simulation (Couches > Données).

## Fiches de données

| Source | Fournisseur, licence | Couverture, acquisition | SCR, résolution | Variables | Limites |
|---|---|---|---|---|---|
| ERA5 | ECMWF / Copernicus via Open-Meteo ; licence Copernicus | 1940 à aujourd'hui, horaire | WGS 84, 0,25° | T 2 m, HR, vent 10 m, pluie | maille de 25 km, vent à 10 m |
| FWI (FFMC, DMC, DC, ISI, BUI) | calculé (Van Wagner et Pickett 1985) | midi solaire et horaire | point d'allumage | indices, classes EFFIS | entrées à 25 km |
| BD Forêt V2 | IGN ; Licence Ouverte 2.0 | millésimes départementaux | Lambert-93, 0,5 ha | formation, essence | datée, sans sous-bois |
| BD CARTO | IGN ; Licence Ouverte 2.0 | millésime courant | Lambert-93, 1:50 000 | communes, routes, occupation du sol | généralisée |
| RGE ALTI | IGN ; Licence Ouverte 2.0 | millésime variable | Lambert-93, 1 m à 200 m | altitude | pentes lissées |
| LiDAR HD | IGN ; Licence Ouverte 2.0 | dalle acquise le 07/03/2024 | Lambert-93, environ 10 pts/m² | hauteur, couvert, sous-bois | hiver, 2 ans avant le feu |
| Sentinel-2 L2A | ESA / Copernicus via Earth Search ; libre | 8, 13 et 20/07/2026 | UTM 31N, 10-20 m vers 100 m | NDVI, NDMI, dNBR | nuages, fumée, moissons |
| EFFIS, surfaces brûlées | JRC / Copernicus EMS ; citation | 2000 à aujourd'hui, quotidien | WGS 84 ; MODIS, VIIRS, Sentinel-2 | contour, date, surface, occupation | feux de moins de 30 ha souvent absents |
| Points chauds VIIRS | NASA FIRMS via GIBS ; NASA ouvert | NOAA-20 et 21, 2 passages par jour | Web Mercator, 375 m | anomalie thermique | nuages ; sources industrielles |
| Image VIIRS couleurs vraies | NASA GIBS ; NASA ouvert | quotidienne, vers 13 h 30 | Web Mercator, 375 m | réflectance | contexte visuel seulement |
| Caméras OSM | contributeurs OpenStreetMap ; ODbL | instantané du 27/10/2024 | WGS 84 | position, azimut | vidéosurveillance urbaine |
| Chronologie | presse, Wikipédia (CC BY-SA 4.0) | 8/07 au 28/08/2026 | sans objet | dates, heures, surfaces | sources parfois contradictoires |
| Météosat MTG-FCI | EUMETSAT, MTG-I1, via EUMETView ; citation | température du feu depuis le 05/08/2025, toutes les 10 min | géostationnaire, 1 à 2 km | composition 3,8, 2,2 et 1,6 µm | image composée, nuages, petits feux sous le pixel |
| FLAME 2 | Northern Arizona University ; CC BY 4.0 | brûlage dirigé, novembre 2021 | image aérienne ; RGB 1080p ou 4K, thermique 640×512 | vidéos RGB et thermique synchronisées, étiquettes feu et fumée | thermique sans température, palettes différentes |
| VisiFire | Université Bilkent (B. U. Töreyin) ; aucune licence indiquée, usage local de test | extraits de démonstration, 2006-2009 | image 320×240 à 400×256, 10-15 images/s | feux et pièges sans feu | peu de vidéos ; seuils fixés sur ces mêmes vidéos |
| HPWREN FIgLib | UC San Diego ; crédit HPWREN | 2016-2026, 528 séquences | image, réduite à 1280 px | instant d'allumage | Californie, pas de boîtes |
| Pyronear samples-francia | Pyronear ; Apache 2.0 | caméras françaises | image | boîtes de fumée | pas de flammes |
| Segmentation de scène ADE20K | OpenMMLab, UperNet ConvNeXt-S ; MIT | modèle 2022 | image, 512 px | arbres, herbe, plantes, cultures | forêt lointaine classée « mountain » |
| YOLO11s Pyronear | Pyronear, rapid-raccoon v8.1.0 ; AGPL-3.0 | entraîné en mai 2026 | image, 1024 px | boîtes de fumée | a pu voir les images de test |
| Modèle YOLO de démonstration | Hugging Face `fiacecson20/cctv-ai-fire-smoke` | 12 époques, CPU | 320 px | fire, smoke | carte du dépôt : MIT ; métadonnées ONNX : AGPL-3.0 (Ultralytics), à vérifier avant diffusion |
| SAM 3.1 | Meta ; licence SAM, accès sur demande | mars 2026 | image envoyée | masques par texte | candidats à valider ; aucune position géographique |

## Méthode de propagation

1. Météo ERA5 horaire interpolée au point d'allumage ; FWI canadien (celui d'EFFIS), vérifié sur les valeurs de référence de cffdrs.
2. Combustibles BD Forêt et BD CARTO traduits en modèles FBP approchés ; pente RGE ALTI.
3. Temps de parcours minimal (Dijkstra, 16 directions) ; vitesse en tête FBP(ISI, BUI), ellipse de rapport L/l FBP.
4. Calage en deux temps (vitesse sur 800 ha, lutte sur 1 200 ha), validation sur la surface finale et la cicatrice Sentinel-2.
5. Prévision : état à *t* figé ; vent, vitesse et lutte perturbés sur 200 membres.

## Limites

- Chronologie et surfaces viennent de la presse ; positions des foyers approchées.
- ERA5 à 25 km ; FBP est conçu pour les forêts canadiennes ; la lutte est un seul facteur de vitesse.
- Une détection d'image donne une direction, jamais une position ; les caméras OSM ne sont pas des vigies feu.
- Les étiquettes du modèle appris sont simulées ; l'évaluation vidéo porte sur six séquences californiennes.
- Le thermique FLAME 2 n'est pas radiométrique : un point chaud est relatif à la scène. Le signal Météosat est tiré d'une
  image composée (pas d'une température calibrée) et ne voit pas sous les nuages.
- La fenêtre Tauri n'a pas été ouverte pendant ces vérifications : l'interface a été contrôlée dans Chromium avec les données
  réelles du moteur (maquettes `fw-cli mock` et `fw-cli effis`) et le vrai serveur SAM 3.1.

## Structure

```
crates/core     calcul pur : FWI, météo, combustibles, rasters, propagation, ensembles, prévision (tests)
crates/data     téléchargements, cache, service, EFFIS, carte nationale ; fw-cli (mock, effis, examples, bench)
crates/vision   inférence YOLO (ONNX, tract) ; crates/remote : client du serveur d'inférence
src-tauri       commandes Tauri ; src : interface (france.ts, app.ts, video.ts, spectral.ts, charts.ts, mapview.ts)
python          serveur SAM 3.1 (server/), sam31.py, test_data.py, eval_video.py, eval_images.py, eval_flame2.py,
                eval_mtg.py, eval_spectral.py, vegetation_lidar.py, vegetation_seg.py,
                train_yolo11.py, export_onnx.py, sentinel2_fire.py, spread_baseline.py
results         évaluations versionnées (eval_video.*, eval_fontainebleau, eval_flame2, eval_mtg, eval_spectral, lidar_0668_6810/)
docs            captures d'écran
```

## Références

- Ultralytics, entraînement et test des modèles : https://docs.ultralytics.com/modes/train/ , https://docs.ultralytics.com/guides/model-testing/
- Pyro-SDIS (fumée, caméras SDIS) : https://huggingface.co/datasets/pyronear/pyro-sdis ; Pyronear 2025 : https://arxiv.org/abs/2402.05349
- D-Fire (feu et fumée) : https://github.com/gaia-solutions-on-demand/DFireDataset
- Sylva (LiDAR) : https://uq-eorc.github.io/Sylva/
- Article de référence de la consigne : https://www.sciencedirect.com/science/article/pii/S1574013726001929
- HPWREN FIgLib : https://www.hpwren.ucsd.edu/FIgLib/ (Dewangan et al., 2022, *Remote Sensing* 14(4), 1007)
- SAM 3 / 3.1 : https://github.com/facebookresearch/sam3
- EFFIS : https://forest-fire.emergency.copernicus.eu/ ; NASA GIBS : https://www.earthdata.nasa.gov/data/tools/gibs
- FLAME 2 : Hopkins B. et al. (2022), *IEEE Access*, doi:10.1109/ACCESS.2022.3222805 ; données doi:10.21227/krde-h753
- FLAME 3 (thermique radiométrique) : https://arxiv.org/abs/2412.02831
- Töreyin B. U., Dedeoğlu Y., Güdükbay U., Çetin A. E. (2006), *Computer vision based method for real-time fire and flame
  detection*, Pattern Recognition Letters 27(1) ; VisiFire : http://signal.ee.bilkent.edu.tr/VisiFire/
- Météosat MTG-FCI, EUMETView : https://view.eumetsat.int/ ; https://www.eumetsat.int/meteosat-third-generation-imaging-services
- Van Wagner C.E., Pickett T.L. (1985), *Equations and FORTRAN program for the Canadian Forest Fire Weather Index System*
- Forestry Canada (1992), *Development and structure of the Canadian Forest Fire Behavior Prediction System*
