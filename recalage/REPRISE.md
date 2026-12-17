# Reprendre le code sur LATIM 5090

Les commandes Linux ci-dessous partent de `recalage/`. Le [README](README.md) installe l’environnement. L’accès SSH se fait avec les paramètres fournis à chaque membre par le LaTIM. Sur la station, lire `~/vqa/README_STARTUP.md` et utiliser un dossier de travail propre à la campagne.

## Socle itk-elastix

`data.py` attend, sous une même racine, les volumes bruts DIR-Lab 4DCT T00 et T50 des dix cas et leurs fichiers de 300 repères. Les noms admis et les dimensions sont dans `data.py`. T00 est l’image fixe et T50 l’image mobile. Les repères bruts ont pour origine l’indice 1. Le champ du socle est défini sur la grille fixe et échantillonne le mobile en coordonnées physiques millimétriques. Voir le [protocole](PROTOCOLE.md) pour le sens du champ inverse et le calcul des mesures.

```bash
export LATIM_PROJECT_DIR="$HOME/projets/groupe32"
export LATIM_RUN_DIR="$(mktemp -d "$LATIM_PROJECT_DIR/runs/reprise-itk.XXXXXX")"
export LATIM_PREPARED_DIR="$LATIM_RUN_DIR/prepared"
bash scripts/run.sh prepare
```

Le dossier de préparation reçoit les NIfTI et leurs métadonnées. Le run reçoit `bank-v1/` et `renders-v1/` avec leurs manifestes, champs et rendus. `LATIM_PYTHON` peut désigner un interpréteur dédié si le venv du checkout n’est pas à l’emplacement par défaut.

Pour la campagne historique de jugement, `bash scripts/run.sh inventory --download-tencent` demande l’inventaire Ollama et prépare le snapshot Tencent. La préparation du modèle se fait avec les accès et le cache autorisés. `bash scripts/run.sh seal` vérifie les empreintes des fichiers préparés. Après avoir renseigné `LATIM_RESERVATION` avec le chemin du fichier de réservation convenu, les sous-commandes `pilot`, `freeze`, `final` et `learning` enchaînent le jugement, l’analyse et l’apprentissage. Contrôler le pilote avant le gel. `reservation.example.json` documente le format. `scripts/reserver.ps1` renseigne la réservation standard de la station depuis une session PowerShell avec la destination SSH personnelle.

## Outils pTVreg

Les scripts repris de la station sont dans `scripts/ptvreg/`. L’implémentation pTVreg est une dépendance séparée. La station utilisait [vhxjaouen/pTVreg](https://github.com/vhxjaouen/pTVreg/tree/b89481bf645bee93fd652dc331407e9cf70015d8), installée dans son propre environnement. `--ptvreg` accepte le chemin de son exécutable. Les mesures et rendus Python utilisent l’extra `benchmark` de ce dépôt.

```text
racine-pTVreg/
  data/CaseN/T00.nii.gz
  data/CaseN/T50.nii.gz
  data/landmarks/CaseN/T00.txt
  data/landmarks/CaseN/T50.txt
  results_variantes/VARIANTE/CaseN/T50_registered.nii.gz
  results_variantes/VARIANTE/CaseN/flow.nii.gz
```

Les déplacements pTVreg sont en **voxels** `(x, y, z)` sur la grille fixe. Pour la TRE, le code interpole le déplacement au repère fixe puis convertit la position prédite avec l’affine de T50. Le Jacobien est celui de `x + u(x)` sur la grille pTVreg, calculé par différences finies. L’évaluation historique exclut cinq voxels à chaque bord. Le seuil `J ≤ 0` du suivi volumique inclut les zéros. L’audit décompte aussi les `J < 0` dans le masque pulmonaire.

Exemple de réévaluation CPU des dix cas d’une variante existante, à adapter à la banque disponible :

```bash
export LATIM_REGISTRATION_DIR="$HOME/registration"
sortie=$(mktemp -d)
.venv/bin/python scripts/ptvreg/relance_recalage.py \
  --results-root "$LATIM_REGISTRATION_DIR/results_variantes/serie_v2_masque_i20_10_5" \
  --variant serie_v2_masque_i20_10_5 --cases 1 2 3 4 5 6 7 8 9 10 \
  --metrics-csv "$sortie/metrics.csv"
```

Pour un nouveau calcul, utiliser `--variants-dir` avec un dossier distinct et choisir `--cpu` ou `--reservation CHEMIN`. `--diagnostic` affiche la géométrie des entrées et `--eval-only` mesure les volumes de la variante désignée. `verif_landmarks.py` essaye les retournements pour diagnostiquer une incohérence d’orientation. Laisser les annotations intactes et vérifier l’en-tête et les coupes d’origine avant toute correction.

`creer_masques.py --sortie DOSSIER` génère les masques de contrôle. Pour le protocole historique, les masques archivés sont sous `archives_anciens_scripts/masques/`. `preparer_png.py --entree DOSSIER --sortie DOSSIER` rend les coupes RAS et `creer_fusions.py --sortie DOSSIER` produit les fusions coronales. Pour les nouveaux benchmarks, utiliser les manifestes générés par `final_benchmark.py`.

Pour reconstruire le CSV des 50 champs nécessaires au benchmark pTVreg, la banque historique doit fournir les cinq variantes `serie_v2_masque_i*`, les masques archivés et `results_variantes/metrics_variantes.csv`. Exécuter sur CPU :

```bash
audit=$(mktemp -d)
.venv/bin/python scripts/ptvreg/auditer_ptvreg.py "$audit" --source "$LATIM_REGISTRATION_DIR"
```

L’audit sort `audit_ptvreg_50.csv` et `bilan_ptvreg_50.json`, sans lancer pTVreg. Les chemins et le CSV s’utilisent ensuite avec le [benchmark pTVreg](transmission_benchmark/EXECUTION_BENCHMARK_FINAL.md).

## Releases et campagnes de la station

| Volet | Origine du code ou version de rejeu | Dossier de résultats de la station, sous `~/projets/groupe32/runs/` |
| --- | --- | --- |
| Banque itk-elastix et complément | `20261106-7b5f15d85c19`, `20261106-00a74ec7e72f` | `bank-v1/`, `supplement-20261106/` |
| VLM sur séries de coupes | Code historique dans `volumetric.py` et `scripts/volumetric_*` | `volumetric-20261112/` |
| Audit et jugement pTVreg | Scripts de `~/registration`, release `ptvreg-final-c6dd23429412` | `audit-ptvreg-20261126/`, `benchmark-ptvreg-20261126/` |
| Embeddings, mécanismes et Qwen4 | `embeddings-visuels-c1a8e2876286`, `embeddings-mecanistes-305865e5c728`, `qwen4-benchmark-6222f86e1bbe` | `embeddings-ptvreg-20261130/`, `embeddings-mecanistes-20261204/`, `qwen4-ptvreg-20261204/`, `embeddings-mecanistes-qwen4-20261204/` |

Les versions récentes partagent le code de la release Qwen4 et les résultats antérieurs gardent leurs versions d’origine. Pour reprendre à l’identique un calcul interrompu, repartir de sa release et du chemin de sortie initial. Pour employer ce checkout, créer un autre dossier de sorties. Les wrappers historiques conservent les chemins des campagnes qui leur ont donné naissance. Les guides d’exécution indiquent les commandes explicites et les chemins à remplacer.

Les campagnes VLM et d’embeddings requièrent en plus les inventaires, projecteurs, poids autorisés et runtimes llama.cpp de leur version. Les commandes `--help` des points d’entrée sont utilisables depuis le venv du dépôt. Les wrappers de station réutilisent les runtimes déjà préparés et documentés dans leurs guides. Les tests et le fantôme synthétique couvrent la prise en main CPU.
