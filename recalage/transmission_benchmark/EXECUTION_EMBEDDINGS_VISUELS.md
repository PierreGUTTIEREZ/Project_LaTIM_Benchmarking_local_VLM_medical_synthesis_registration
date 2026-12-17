# Exécuter le benchmark des embeddings visuels

L'expérience reprend les cas, les coupes et les références de la campagne pTVreg. Les figures et les cartes restent sur `latim5090`, avec les volumes et les journaux. [Note d’expérience](04_EXPERIENCE_EMBEDDINGS_VISUELS.md)

## Hypothèses du pilote

- **Alignement.** Le CT fixe T00 et chaque recalage pTVreg sont comparés aux mêmes positions. Le socle garde les positions de la mosaïque de trois coupes utilisée dans le rapport Qwen. Le second bras garde les 16 coupes ordonnées. Les panneaux gris récupérés de la fusion rouge/cyan sont vérifiés en rejouant le rendu natif. Quand le manifeste contient les 32 fichiers séparés, leur contenu est également vérifié et leurs notes constituent une comparaison supplémentaire.
- **Scores.** Chaque patch ayant au moins 50 % de pixels dans le masque contribue au même poids à la moyenne, toutes coupes confondues. Le cosinus utilise les 5 120 dimensions projetées. La corrélation locale des HU est calculée sur ces mêmes patches, avec exclusion des voisinages de variance nulle. L’alignement est évalué par paires de réglages du même patient. Un écart de TRE ≤ 0,05 mm constitue une quasi-égalité de référence. Deux cosinus ou corrélations à ≤ 10⁻⁵ sont à égalité. Les égalités des notes Qwen utilisent les entiers d’origine.
- **Compressions.** Chaque variante est appariée à son témoin rééchantillonné. Le masque d’analyse est le support ellipsoïdal prévu, partagé entre toutes les forces d’un foyer. La fraction de `J < 0` reste mesurée sur le masque pulmonaire. Le rapport enregistre séparément les coupes couvrant le support, celles traversant `J < 0` et le nombre de patches éligibles. Plein champ et zoom 128 mm utilisent les mêmes trois positions. La compression sans pli, la pénalité de note Qwen et l’écart d’intensité en HU aident à interpréter la réponse à la compression. Une conclusion de détection nécessiterait un seuil défini sur pilote et une relecture visuelle.
- **Partition.** Les cas 1–2 qualifient les réglages. Le gel vérifie la présence de toutes leurs séries et de scores exploitables. Les cas 3–10 constituent l’extension exploratoire et réutilisent les paramètres gelés. Les intervalles rééchantillonnent les patients. Les scores et paires indisponibles gardent leur statut.

## Projecteurs et coût

Le pipeline utilise les projecteurs GGUF de la campagne et ne charge que le vocabulaire du modèle de langage. Pour Qwen, le projecteur est le blob déclaré par Ollama. Pour les autres, son empreinte est vérifiée contre l’inventaire pTVreg. Les grilles projetées sont produites en float32 par llama.cpp `b12721` à partir des mêmes panneaux RGB de 512 × 512. La concordance numérique avec les activations de la campagne de jugement reste à mesurer, notamment lorsque le VLM a reçu une fusion ou une mosaïque. [API visuelle de llama.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/79c69f4b0/tools/mtmd/mtmd.h)

| Encodeur | Grille sur un panneau | Dimensions par jeton |
|---|---:|---:|
| Qwen | 16 × 16 | 5 120 |
| Gemma | 11 × 11 | 5 376 |
| MiniCPM | 8 × 8, vue d’ensemble | 2 048 |
| Nemotron | 16 × 16 | 2 688 |
| Tencent WeMM-Ecom | 16 × 16 | 2 048 |
| Muse Glimmer | 19 × 19 | 6 656 |

Chaque modèle effectue une passe visuelle indépendante du mode de raisonnement. Pour MiniCPM, seuls les jetons spatiaux de la vue d’ensemble alimentent le score. Les jetons des tuiles et de séparation sont exclus, même si le projecteur les calcule. Pour les autres architectures, la grille couvre le panneau entier. Les tests contrôlent la forme et l’ordre attendu des jetons puis vérifient sur CPU que l’image répétée donne la même représentation et qu’un miroir donne une représentation différente. [Disposition des jetons dans llama.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/79c69f4b0/tools/mtmd/mtmd.cpp)

Les panneaux sont assemblés par lots de quatre. Le runtime peut encoder les panneaux d’un lot individuellement, comme observé au contrôle CPU. Le cache RAM de 768 Mio réutilise les grilles par empreinte des pixels. L’ordre de passage réutilise les volumes décompressés et les panneaux témoins. Les coupes dont aucun patch n’atteint le seuil de couverture sont recensées avant l’inférence. Les sorties conservent les scores, la couverture et une carte d’exemple par série exploitable. Le rapport mesure le nombre d’images distinctes, les réencodages, le débit d’extraction, le temps de bout en bout, le pic VRAM échantillonné et le volume des sorties.

## Sur la station

Les commandes historiques ci-dessous désignent la release de la campagne d’origine. Pour préparer une campagne depuis ce checkout, choisir un dossier neuf via `EMBEDDINGS_OUTPUT` avant de lancer les mêmes commandes depuis `recalage/`. Le cache des moteurs et les entrées de référence restent sur la station.

Le cache `~/projets/groupe32/cache/embeddings-visuels-20261204` réutilise l’environnement isolé, le runtime llama.cpp et les bibliothèques CUDA du groupe. `bash scripts/install_embeddings.sh` reconstruit l’installation à partir des modèles de la campagne. La release déployée se trouve sous `~/projets/groupe32/releases/embeddings-visuels-c1a8e2876286`.

```bash
cd ~/projets/groupe32/releases/embeddings-visuels-c1a8e2876286
bash scripts/embedding_station.sh check-inputs --partition pilot
bash scripts/embedding_station.sh --encoder qwen qualify-cpu
```

Le prévol a vérifié les empreintes des fichiers nécessaires et rejoué un exemple de chaque présentation par patient. Le plan compte par modèle 340 séries et 2 398 positions sur le pilote et 1 364 séries et 9 630 positions sur l’extension. Les deux phases donnent 24 056 emplacements de panneaux, dont 10 834 distincts par volume, plan, index et cadrage avant application du masque. Le nombre d’encodages dépend du masque, des doublons de pixels et des évictions du cache.

Les six encodeurs ont passé le contrôle synthétique CPU et produit un score valide sur la même paire de panneaux DIR-Lab du pilote. Les restitutions Qwen et Gemma ont été vérifiées sur des données de test. Un test du comparatif a vérifié l’exclusion d’une série absente du périmètre commun.

La préparation et l’écriture des cartes ont pris 2,89 s sur un échantillon de 12 séries pilotes et 88 positions avec des vecteurs de substitution. Une extrapolation linéaire donne environ 7 min par modèle pour cette partie. À un débit hypothétique de 25 à 50 panneaux par seconde, les six modèles représenteraient **environ 1 h à 2 h 15** pour l’encodage et la préparation, selon la réutilisation des panneaux. Cette estimation exclut la vérification initiale des fichiers, le chargement des projecteurs et le rapport. Le débit, la VRAM et les scores de l’expérience restent à mesurer sur le premier créneau GPU.

Après la fin de `g32-recalage-continu-20261129`, utiliser le fichier de réservation du créneau embeddings convenu. Le lanceur prend le verrou `~/coordination/gpu0.lock` et contrôle l’activité GPU et les modèles Ollama avant de charger le projecteur.

```bash
reservation=/chemin/de/la/reservation-convenue.json
encodeur=qwen
bash scripts/embedding_station.sh --encoder "$encodeur" run pilot "$reservation" --limit 8
bash scripts/embedding_station.sh --encoder "$encodeur" report pilot --allow-partial
bash scripts/embedding_station.sh --encoder "$encodeur" run pilot "$reservation"
bash scripts/embedding_station.sh --encoder "$encodeur" report pilot
```

`--limit 8` termine après huit nouvelles séries pour mesurer le coût et vérifier le rapport avant de poursuivre. La commande suivante reprend les séries restantes dans le même dossier. Lancer dans `tmux` si le terminal doit pouvoir se déconnecter. Après vérification du pilote, exécuter le gel et l’extension dans un créneau qui couvre cette phase.

```bash
bash scripts/embedding_station.sh --encoder "$encodeur" freeze
bash scripts/embedding_station.sh --encoder "$encodeur" run exploratory "$reservation"
bash scripts/embedding_station.sh --encoder "$encodeur" report exploratory
bash scripts/embedding_station.sh compare exploratory --encoders qwen gemma minicpm nemotron tencent muse
```

Les résultats Qwen restent sous `~/projets/groupe32/runs/embeddings-ptvreg-20261130/`. Les cinq autres jeux de résultats utilisent chacun un sous-dossier nommé selon `--encoder`. Le pilote et le gel sont propres à chaque encodeur. Le rapport individuel compare les notes disponibles du même modèle, le score cosinus et la référence en HU. `rapport-<partition>/comparaisons.pdf` contient les nuages TRE, les courbes de compression et les cartes locales. Les journaux servent en lecture seule et le rapport distingue les formats absents, les entrées écartées et les réponses invalides.

Le rapport inter-encodeurs vérifie les empreintes des entrées et les règles. Il conserve les mêmes séries et les mêmes paires valides pour les encodeurs sélectionnés. Il écrit `classement-commun.csv`, `niveaux-plis-communs.csv` et `bilan.json` dans `comparaison-<partition>/`. Les grilles et les supports de patch diffèrent entre modèles, ce qui fait partie de la chaîne évaluée. La valeur brute du cosinus n’est pas calibrée entre projecteurs. On compare donc les classements selon la TRE et les tendances avec la gravité sur les mêmes séries. Un effet présent dès la compression sans pli indique une sensibilité à la déformation. L’établissement d’un seuil de détection nécessiterait de mesurer les erreurs sur ces contrôles et de vérifier la localisation des alertes.
