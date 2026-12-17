# FireWatch : détecter les incendies et prévoir leur propagation

Projet EFREI « Fire Detection and Spread Prediction ». L'outil répond à deux questions :

1. **Que voit-on maintenant ?** Du feu, de la fumée, de la forêt, dans une vidéo, une photo ou une image satellite.
2. **Où le feu sera-t-il dans 1, 3 et 6 heures ?** Une carte de probabilité, cellule par cellule.

Les deux restent séparés : une détection décrit ce qui est visible, une prévision décrit un futur possible.
Cas d'étude : le feu de la forêt de Fontainebleau du 12 juillet 2026 (environ 1 300 ha).

![FireWatch](firewatch/docs/france.png)

## L'outil en trois onglets

| Onglet | Ce qu'on y fait |
|---|---|
| **France** | Voir les feux de France au fil de l'année : surfaces brûlées (EFFIS), points chauds satellite (VIIRS), image du jour, danger météo. Une couche **Météosat** montre les feux toutes les 10 minutes. Un clic sur la carte simule un départ de feu ou trace le signal satellite de la journée en ce point. |
| **Fontainebleau 2026** | Rejouer le feu heure par heure et prévoir sa propagation à 1, 3 et 6 h. La simulation est comparée à la cicatrice vue par le satellite Sentinel-2. |
| **Détection vidéo** | Charger une vidéo ou une photo et y détecter feu, fumée et forêt. Les détections sont horodatées, déclenchent des alertes et peuvent lancer une prévision sur la carte. |

## Ce qui a été fait, techniquement

**L'application.** Une application de bureau : calculs en Rust (rapides, testés), interface web (TypeScript, cartes
MapLibre), le tout assemblé avec Tauri. Les modèles d'IA lourds (SAM 3.1) tournent sur un petit serveur Python avec carte
graphique ; l'application l'appelle par le réseau.

**La détection dans les images (onglet Détection vidéo).**
- **SAM 3.1** (Meta) : on lui écrit « fire » ou « smoke », il découpe les zones correspondantes, image par image.
- **YOLO** (modèle Pyronear, entraîné sur des caméras de surveillance françaises) : encadre la fumée, directement sur le
  processeur.
- **Forêt** : un modèle de segmentation de scène (ADE20K) classe chaque pixel (arbres, herbe, champs). On y ajoute la part
  de forêt dans le champ de la caméra (carte IGN BD Forêt) et la structure de la végétation avant le feu (LiDAR de l'IGN,
  bibliothèque Sylva).
- **Thermique** : une vidéo infrarouge filmée en même temps que la vidéo couleur (drone à double caméra) repère les
  zones chaudes, même sous la fumée ; elle confirme les alertes.
- **Analyse spectrale RGB** : une vidéo classique n'a que trois couleurs, pas d'infrarouge. On analyse donc la couleur de
  chaque pixel et la façon dont elle varie dans le temps : une flamme scintille entre 1,5 et 12 fois par seconde.
- **Alertes** : une alerte n'est donnée que si la détection se répète sur plusieurs images (par exemple 3 sur 5).
- **De l'image à la carte** : une détection donne seulement une **direction** depuis la caméra, jamais une position
  exacte ; la prévision part d'un rayon, avec une distance tirée au hasard.

**Les satellites (onglet France).**
- EFFIS (Copernicus) : contours des surfaces brûlées en France depuis 2000.
- VIIRS (NASA) : points chauds deux fois par jour, à 375 m.
- **Météosat de troisième génération** : une image toutes les 10 minutes. Le canal à 3,8 µm fait ressortir les feux.
- Sentinel-2 : indices de végétation et cicatrice du feu (avant et après).

**La propagation (onglet Fontainebleau 2026).**
1. Météo heure par heure (ERA5) et indices de danger feu (FWI canadien, celui utilisé en Europe).
2. Carte des combustibles (forêts, landes, champs) et pente du relief (IGN).
3. Le feu avance de cellule en cellule (100 m) selon le vent, la pente et le combustible.
4. Le modèle est calé sur les surfaces brûlées rapportées par la presse, puis vérifié sur la cicatrice Sentinel-2.
5. Pour prévoir, on relance 200 simulations avec un vent et une vitesse légèrement différents : la part des simulations
   qui atteignent une cellule donne sa probabilité.

**Les données.** 21 sources ouvertes, toutes décrites dans une fiche : fournisseur, licence, couverture, résolution,
limites. Bouton « Fiches de données » dans l'application.

## Résultats principaux

| Test | Résultat |
|---|---|
| Départs de feu réels en vidéo (6 séquences HPWREN) | SAM 3.1 voit la fumée dans les 6, sans fausse alarme avant l'allumage, 8,5 min après l'allumage en médiane |
| Vigie de Fontainebleau (Pyronear, 103 images) | YOLO Pyronear trouve 98 % des fumées (26 % de fausses détections) ; SAM 3.1 18 à 24 %, sans fausse détection |
| Couleur et thermique (FLAME 2, drone) | Le thermique voit les flammes sur 99 à 100 % des images avec feu, la caméra couleur sur 38 à 46 % |
| Analyse spectrale RGB (11 feux en caméra fixe) | Flammes repérées dans 97 % des fenêtres de 2,4 s ; trompée par les phares de voitures la nuit |
| Météosat (130 feux de France de plus de 100 ha) | 76 % des feux détectés, aucune fausse alarme ; Fontainebleau visible à 15 h 40 UTC |
| Propagation (Fontainebleau) | Surface finale sous-estimée de 27 % ; la carte de probabilité classe bien les zones brûlées (AUC 0,86) |
| Végétation avant le feu (LiDAR) | Les zones brûlées avaient une forêt plus haute et plus fermée (AUC 0,64 à 0,65) |

Une AUC de 0,5 correspond au hasard, 1 à un classement parfait.

## Limites à garder en tête

- Une détection dans une image donne une direction, pas une position.
- Le thermique du drone n'est pas une mesure de température : un point chaud est relatif à la scène.
- L'analyse spectrale RGB demande une caméra fixe et au moins 10 images par seconde.
- Météo à 25 km de résolution ; chronologie du feu tirée de la presse ; une partie des seuils a été réglée sur peu
  d'exemples (détails dans la documentation).

## Lancer et tester

```bash
cd firewatch
npm install
npm run tauri dev                                          # l'application
.venv-sam3/bin/python python/server/firewatch_server.py    # le serveur SAM 3.1 (PC avec carte graphique)
python python/test_data.py figlib                          # données de test (voir aussi fontainebleau, flame2, visifire)
```

Pas à pas pour chaque onglet, installation du serveur, toutes les évaluations et la correspondance avec la consigne :
[`firewatch/README.md`](firewatch/README.md).

## Contenu du dépôt

| Élément | Rôle |
|---|---|
| [`firewatch/`](firewatch/README.md) | L'application et les scripts Python (détection, évaluations, données de test). **Documentation détaillée.** |
| `Forest_Fire_Detection_YOLO11_using_roboflow.ipynb` | Entraînement YOLO11 feu et fumée (Ultralytics, Roboflow). |
| `Roadside_Wildfire_Computer_Vision_YOLO_SAM3_4h_Colab.ipynb`, `Roadside_Wildfire_Fontainebleau_2026.ipynb` | Détection YOLO et SAM 3, couplage détection et propagation (Colab). |
| `05_era5_and_integration.ipynb`, `05_era5_fontainebleau_2026.ipynb` | Météo ERA5 et intégration au modèle de propagation. |
| `vegetation_detection_sylva.ipynb` | Détection de la végétation dans un nuage LiDAR avec Sylva, appliquée à la zone brûlée. |
| `cameras_osm_france.geojson` | Caméras OpenStreetMap (data.gouv.fr, ODbL). |
| `Efrei_curso-1.pdf` | Consigne du projet. |
