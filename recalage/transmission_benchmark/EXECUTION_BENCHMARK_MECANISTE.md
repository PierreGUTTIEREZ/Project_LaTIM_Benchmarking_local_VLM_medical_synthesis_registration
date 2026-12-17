# Benchmark mécaniste des encodeurs visuels DIR-Lab

Le lanceur prépare et valide les entrées, mesure un lot pilote sur chaque encodeur, remplit le cache, entraîne les probes hors patient, puis produit les tableaux et les figures. Il utilise les six encodeurs déjà qualifiés pour les embeddings visuels **Qwen, Gemma, MiniCPM, Nemotron, Tencent WeMM‑Ecom et Muse Glimmer**.

## Exécution sur la station

Utiliser le fichier de réservation convenu du groupe 32. Le lancement complet utilise la commande `run`. Le bloc ci-dessous indique la release de rejeu historique.

```bash
cd ~/projets/groupe32/releases/embeddings-mecanistes-305865e5c728
bash scripts/mechanistic_station.sh run --reservation "$RESERVATION_G32"
```

Le dossier de campagne par défaut est `~/projets/groupe32/runs/embeddings-mecanistes-20261204`. Depuis ce checkout, exécuter le même lanceur avec `--output /chemin/de/campagne` pour ouvrir un autre dossier. `LATIM_PROJECT_DIR` désigne la racine du groupe et `LATIM_REGISTRATION_DIR` la racine des données pTVreg. La station contient les CT, masques, champs et jugements sources. Conserver les panneaux, cartes et prédictions au même endroit.

Le manifeste validé sur la station couvre les 10 cas DIR-Lab, 3 814 exemples et 2 707 panneaux distincts. Il comprend 682 exemples d’ablation de résolution. Les six adaptateurs ont passé le contrôle de parité sur CPU. Le parcours Qwen sur 36 exemples a produit les scores, les probes, les baselines HOG/CNN et les figures. Le pilote de la campagne fournit les premières mesures sur RTX 5090.

Les étapes s’enchaînent automatiquement. Le lanceur traite un seul encodeur à la fois, recycle le processus entre modèles et rend le GPU après la dernière extraction. Il écrit le suivi dans `campaign.json`, les profils dans `smoke/cuda/` et les journaux dans `logs/`. Les mesures du pilote séparent le prétraitement, le graphe visuel, les copies d’activation et le temps total par panneau. L’estimation extrapolée est un ordre de grandeur du temps d’extraction. Le calcul des scores, des probes et du rapport s’exécute ensuite sur CPU. Le disque a un budget de 100 Gio pour les activations et une réserve de 32 Gio libres, configurés dans `mechanistic_config.json`.

Pour interrompre la campagne en session `tmux`, utiliser **Ctrl+C**. Pour la reprendre, relancer la même commande depuis la même release, avec les mêmes filtres, dans le même dossier et avec le créneau de reprise. Les panneaux, shards et branches d’analyse déjà validés sont réutilisés. Un échec est inscrit dans le suivi. Quand au moins un modèle a terminé, le rapport couvre les modèles complets et le lanceur signale les modèles restants. Une nouvelle sélection de données, de couches ou de configuration demande un autre dossier.

### Exécution en parallèle

Quand le créneau prévoit explicitement un partage avec l’autre groupe, activer le mode propre au benchmark mécaniste.

```bash
bash scripts/mechanistic_station.sh run --shared-gpu --reservation "$RESERVATION_G32"
```

Le mode partagé accepte les processus GPU déjà présents si la marge de VRAM est suffisante. Il demande **12 Gio libres avant de charger un encodeur**. Pendant l’extraction, il mesure la marge entre les panneaux, à deux secondes d’intervalle au minimum. En dessous de **4 Gio libres**, il arrête nos calculs, libère la VRAM du processus et conserve les panneaux déjà écrits. Relancer la même commande quand la marge revient. Ces seuils sont des marges de fonctionnement initiales. Une autre tâche peut allouer de la mémoire entre deux mesures.

Le fichier de réservation documente le créneau partagé convenu. Le verrou commun continue de bloquer le démarrage lorsqu’une autre campagne l’a pris. Le rapport de profilage identifie le mode du pilote. En mode partagé, le pic VRAM est celui de la carte entière et le débit reflète la charge au moment de la mesure. L’option `--shared-gpu` est également disponible sur `smoke`, `profile` et `extract`.

### Contrôles et exécution par étape

```bash
bash scripts/mechanistic_station.sh build-manifest --device cpu
bash scripts/mechanistic_station.sh validate --device cpu
bash scripts/mechanistic_station.sh plan
bash scripts/mechanistic_station.sh run --dry-run --device cpu
```

`plan` lit un manifeste préparé. `run --dry-run` prépare, vérifie et fige les jugements disponibles, puis affiche la charge prévue. Les étapes `smoke`, `profile`, `extract`, `score`, `evaluate`, `pixel-heads` et `report` sont aussi accessibles individuellement. Les filtres `--models`, `--tasks` (`alignment folds`), `--regimes` (`controlled vlm_native`) et `--stages` permettent de définir une campagne réduite dans son propre dossier. `score --allow-partial` est prévu pour un diagnostic et les évaluations partielles vont dans un sous-dossier `partial/`.

### Environnement

Le lanceur réutilise la version llama.cpp et les poids du benchmark visuel précédent. La bibliothèque instrumentée et son empreinte sont dans `~/projets/groupe32/cache/embeddings-mecanistes-20261204`. Le code de compilation est dans `scripts/mechanistic/build_native.py`. Il vérifie l’empreinte de l’archive source et épingle la révision `79c69f4b0`. La comparaison avec l’extracteur précédent couvre l’identité, la sortie projetée et le format panoramique de chacun des six modèles.

Le petit CNN utilise PyTorch sur CPU. Sur la station, `MECH_TORCH_SITE` pointe sur l’environnement du projet qui contient PyTorch. Les dépendances des probes sont isolées dans `probe-deps` et épinglées dans `scripts/mechanistic/requirements.txt`. Si PyTorch est indisponible, le bilan du contrôle pixel le signale et le HOG ainsi que les autres baselines restent calculés.

## Jeux d’entrées et cibles

| Tâche | Régime contrôlé | Régime VLM |
|---|---|---|
| Alignement | Référence T00 et candidat pTVreg à la même coupe. Deux positions axiales et deux positions coronales par série, choisies d’après les repères T00. Une paire de coupes par exemple. | Rejeu d’un PNG qui assemble trois fusions rouge/cyan. Les repères visibles sont rattachés aux positions effectivement affichées. |
| Plis | Une coupe par exemple, en plein champ ou recadrée autour des compressions provoquées sur une base pTVreg. Plan factoriel de diamètres 2, 4, 8, 16, 32 mm et d’amplitudes 0,5, 1, 2, 4 mm, avec témoin, compression, expansion et cisaillement. | Rejeu des mosaïques de trois coupes en gris. Les témoins associés sont encodés séparément pour les distances. |

La TRE visible est la cible primaire de l’alignement. Le champ pTVreg tire les coordonnées fixes T00 vers T50. La préparation vérifie la TRE globale archivée et inverse localement le champ autour de chaque repère pour vérifier sa visibilité dans les deux images. La règle demande au moins deux repères et une distance hors plan d’au plus un demi-voxel. La TRE globale figure dans une analyse secondaire dédiée.

Pour les plis, la préparation relie le masque où `J < 0` à la coupe réellement rendue. Elle distingue pli visible, pli hors coupe, déformation valide, témoin et ambiguïté autour de zéro. Dans le plan factoriel, le masque positif retient l’accord entre le Jacobien analytique et les différences finies. Compression, expansion et cisaillement sont des noms de générateurs. Le label vient du Jacobien mesuré. Les tableaux conservent volume, intégrale de la partie négative, minimum de J, déplacement et dimensions observées. Les cellules qui manquent de couples positifs et négatifs valides restent sans valeur dans les heatmaps.

Le [cahier des charges adapté au corpus](benchmark_mecaniste_encodeurs_VLM_CT.md) détaille les effectifs et les limites de comparabilité. Les taux de fausses alertes face aux déformations valides proviennent du régime contrôlé. Dans le rejeu VLM, les fausses alertes sont mesurées sur les témoins.

## Expériences et sorties

| Question | Comparaison |
|---|---|
| Le signal est-il déjà mesurable dans les pixels ? | L1, L2, LNCC, SSIM et gradients sur les coupes HU, les panneaux fenêtrés et les pixels réellement préparés par chaque encodeur. HOG et petit CNN sur des panneaux réduits à 64 × 64, sur la sélection contrôlée. |
| À quelle étape le signal devient-il exploitable ? | Pixels, stem, trois profondeurs relatives, fin de l’encodeur, merger et tokens visuels remis au LLM. Les étapes disponibles et leur géométrie sont conservées par modèle. |
| Le signal est-il décodable ou localisable ? | Distances brutes, Ridge et logistique, MLP de capacité fixe, compression signée fixe à 64 dimensions et probes spatiaux. Comparaison côté candidat seul, avec témoin, avec ou sans accès à la localisation du foyer selon l’expérience. |
| Les correspondances ont-elles un sens en mm ? | Matching des tokens et des patches de pixels sur les repères visibles. Erreurs globales et avec rayon local de 12 mm, comparées au déplacement nul et à l’erreur minimale imposée par la grille. |
| L’effet tient-il hors patient et hors générateur ? | Cas 1 et 2 pour le développement, huit patients évalués en leave-one-patient-out avec réglages sur groupes internes. Contrôles par permutation et classification de la famille, et expérience avec famille de déformation tenue à l’écart. |
| Que retrouve-t-on dans les notes existantes ? | Rapprochement par identifiant de requête exact et mode demandé, avec statut et effectif commun. Les embeddings proviennent de l’étage visuel et les comparaisons comportementales exploitent les réponses existantes. |

Le cache conserve les pixels traités et les cartes spatiales à leur résolution de grille, avec des canaux projetés et une sélection d’audit dense en FP32. Les probes spatiaux communs restituent sur 16 × 16, avec un support qui exclut le padding. Le matching exploite les centres natifs des tokens mappables. Les blocs précoces de Muse alimentent les comparaisons globales, car leur ordre spatial est celui du graphe par fenêtres. MiniCPM sépare sa vue d’ensemble et ses tuiles.

L’ablation de résolution passe par 256 ou 128 pixels puis revient à la dalle de 512 pixels, à champ et position fixes. Elle utilise les coupes d’alignement avec TRE visible et deux cellules du plan factoriel. Les probes s’entraînent sur les dalles d’origine. Le rapport compare ensuite les versions sur les mêmes exemples hors patient. Cette ablation mesure la perte de détail avant le processeur du modèle. La géométrie des crops est étudiée à part.

`rapport/` contient notamment `figures.pdf`, `couverture.csv`, `ablation-resolution.csv`, les contrastes appariés par étape, les comparaisons entre modèles et avec les notes VLM, les erreurs de correspondance et les limites expérimentales de détection. Les poids, partitions internes, prédictions hors patient et cartes restent disponibles dans `evaluation/`. Le bootstrap rééchantillonne les patients en conservant toutes leurs observations appariées. Les intervalles réutilisent les prédictions déjà entraînées.

Les réponses à comparer sont la TRE prédite en fonction de la TRE visible, la sensibilité aux tailles et amplitudes réellement testées, les fausses alertes sur les compressions valides et les écarts entre étapes sur les mêmes patients. Un signal dans les pixels puis faible après preprocessing motive une vérification de la résolution et du cadrage. Un signal retrouvé par un probe sur les tokens finaux rend plausible une difficulté de lecture par le système complet. Une absence de précision statistique laisse la question ouverte.

Le protocole actuel couvre DIR-Lab, pTVreg pour le recalage et deux familles de plis provoqués sur les acquisitions. La généralisation à une cohorte indépendante et aux repliements spontanés, les comparaisons DINOv3/MIND, l’entraînement d’un probe de déplacement dense et les autres interpolateurs restent des extensions. La proportion pulmonaire et la proportion dans le support local sont des dénominateurs différents, indiqués dans les exports.
