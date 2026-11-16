# Pipeline : banc d'essai des VLM juges

Ce dossier fait noter des images de CT synthétiques (sCT) par plusieurs VLM locaux servis par Ollama, et enregistre les scores dans un CSV.

Toutes les commandes se lancent **sur la station**, depuis ce dossier (`cd Synthesis/pipeline`), après un `uv sync` (voir le README de `Synthesis/`).

| Fichier | Rôle |
|---|---|
| `config.py` | adresse du serveur Ollama, liste des modèles, prompts, graine, réglages de l'analyse |
| `vlm_manager.py` | charger, décharger et lister les modèles (module et ligne de commande) |
| `judge.py` | faire noter une image par un VLM (score 0–100 et justification, JSON imposé) |
| `benchmark.py` | boucle complète : tous les modèles × toutes les images, vers un CSV |
| `analyze.py` | rattache les notes aux métriques et produit le leaderboard des juges |
| `compare.py` | rassemble les leaderboards de tous les rendus et prompts dans `results/analysis/configurations.csv` |

## Modèles et prompts

`MODELS` (dans `config.py`) ne garde que la version la plus récente de chaque famille : `qwen3.8:27b` (Qwen), `gemma4:latest` (Gemma), `medgemma:latest` (MedGemma, médical) et `llava:7b` (LLaVA, la baseline), plus `hf.co/mradermacher/WeVisOne-VL-4B-GGUF:Q4_K_M` (WeVisOne-VL 4B de Tencent, un Qwen3-VL affiné pour la détection et la segmentation, pris en GGUF sur Hugging Face car absent du catalogue Ollama). Environ 2 h 30 par couple (prompt, rendu) sur val, dont 1 h 10 pour Qwen3.8 et 55 min pour Gemma 4, qui réfléchissent avant de répondre. Pour garder aussi le meilleur juge du premier benchmark : `MODELS="qwen3.8:27b gemma4:latest medgemma:latest llava:7b qwen3-vl:30b"` (environ 30 min de plus). Un modèle qu'Ollama ne déclare pas capable de « vision » est sauté avec un message : c'est ce qui arriverait si la partie vision d'un GGUF de Hugging Face n'était pas chargée. La liste complète reste dans `MODELS_ALL`.

| Prompt | Idée |
|---|---|
| `realism_v1` | réalisme global, avec une liste d'artefacts (prompt par défaut) |
| `neutral_v1` | formulation neutre : « note la qualité de cette coupe », sans parler d'IA ni d'artefacts |
| `brain_rubric_v1` | barème par tranches de 20 points et points à regarder sur un crâne |
| `defects_v1` | partir de 100 et retirer des points par défaut trouvé |
| `mri_pair_v1` | rendu `mri_sct` seulement : l'IRM à gauche, le sCT à droite, le sCT est-il cohérent avec l'IRM ? |
| `volume_v1` | rendu `sct3` seulement : les 3 coupes d'un même sCT côte à côte, une note pour tout le scanner |
| `mri3_realism_v1`, `mri3_consistency_v1`, `mri3_rubric_v1`, `mri3_defects_v1`, `mri3_neutral_v1` | rendus `mri3_gray`, `mri3_brain`, `mri3_rgb3` seulement : l'IRM en haut, le sCT en bas aux 3 hauteurs ; mêmes idées que realism_v1, mri_pair_v1, brain_rubric_v1, defects_v1 et neutral_v1, et le même texte pour les trois couleurs |

`benchmark.py` refuse un prompt qui ne va pas avec le rendu du banc d'essai (`PROMPT_STYLES` dans `config.py`) et prend tout seul `mri_pair_v1` sur un banc d'essai `mri_sct` et `volume_v1` sur un banc d'essai `sct3`.

Avec `sct3`, l'unité n'est plus la coupe mais le sCT : 270 images sur val au lieu de 810. Dans le leaderboard, `spearman_mae_hu_slice` compare alors la note à la MAE moyenne des 3 coupes montrées, et `correlations.csv` donne aussi la corrélation avec la MAE du volume entier (`mae_hu`) et la dose. `spearman_intra` reste la comparaison à anatomie égale : les 10 sCT d'un même patient. On ne modifie jamais un prompt déjà utilisé : on en ajoute un nouveau (`_v2`), sinon les anciennes notes ne correspondent plus au texte.

## Gérer les modèles

```bash
uv run python vlm_manager.py list                     # modèles installés
uv run python vlm_manager.py ps                       # ce qui est en mémoire
uv run python vlm_manager.py load medgemma:latest     # charger en VRAM (affiche le temps et la VRAM)
uv run python vlm_manager.py unload medgemma:latest   # décharger
uv run python vlm_manager.py pull <modèle>            # télécharger (cache partagé : vérifier df -h / avant)
uv run python vlm_manager.py info                     # version exacte de chaque modèle → results/ollama_models.csv
```

Le GPU est partagé : avant de lancer quoi que ce soit, `ps` permet de voir si quelqu'un d'autre l'utilise. On ne décharge jamais le modèle de quelqu'un d'autre.

## Tester un modèle sur une image

```bash
uv run python judge.py medgemma:latest chemin/vers/image.png
```

## Lancer le banc d'essai

Le banc d'essai est le `testbench.csv` produit par `sct_generation/make_testbench.py`. Seules les colonnes `item_id`, `image_path` et `render_style` sont lues ici. On commence petit, sur val, avec le modèle le plus rapide :

```bash
uv run python benchmark.py --testbench ../sct_generation/work/testbench/val/gray/testbench.csv --models medgemma:latest
```

puis on lance tous les modèles de `config.py`, de préférence aux heures creuses :

```bash
uv run python benchmark.py --testbench ../sct_generation/work/testbench/val/gray/testbench.csv            # modèles déjà installés
uv run python benchmark.py --testbench ../sct_generation/work/testbench/val/gray/testbench.csv --pull     # télécharge aussi les manquants
```

Pour chaque modèle, le benchmark le télécharge si besoin (avec `--pull`), le charge en VRAM, lui fait noter toutes les images, puis le décharge avant de passer au suivant. Sans `--pull`, un modèle absent du cache est sauté avec un message. Un modèle qui ne se télécharge pas ou ne se charge pas est signalé et le benchmark passe au suivant. Pour ajouter un nouveau modèle au benchmark, il suffit de l'ajouter à `MODELS` dans `config.py` (ou de le passer avec `--models`).

Le banc d'essai de test ne se lance qu'une fois, à la fin, quand prompt et rendu ont été choisis sur val.

Les résultats sont écrits dans `Synthesis/results/judgements.csv`, une ligne par jugement :

| Colonne | Contenu |
|---|---|
| `model`, `prompt_name`, `item_id` | qui a jugé quoi, avec quel prompt |
| `score`, `reason` | réponse du VLM |
| `latency_s` | temps de réponse pour cette image |
| `vram_gb` | VRAM occupée par le modèle |
| `error` | vide si tout s'est bien passé |
| `timestamp` | date et heure du jugement |
| `attempt` | essai qui a donné la note (1 = protocole de base, 2 ou 3 = nouvel essai) |
| `tokens`, `thinking_chars` | tokens générés (réflexion comprise) et longueur de la réflexion cachée |
| `retry_errors` | erreurs des essais ratés, séparées par « \| » |
| `model_digest` | empreinte du modèle (détails dans `results/ollama_models.csv`) |

Si le script est interrompu, il suffit de le relancer avec la même commande : les jugements déjà faits sont sautés, et les images restées en erreur (ou notées sans justification) sont retentées. Un ancien `judgements.csv` reçoit automatiquement les nouvelles colonnes (une copie de l'ancien fichier est gardée à côté).

### Erreurs et nouveaux essais

Les réponses sont plafonnées à `NUM_PREDICT` tokens (2 048), ou `NUM_PREDICT_THINKING` (8 192) pour les modèles qui réfléchissent avant de répondre : un modèle qui se met à boucler est coupé au lieu de bloquer. Une image en échec est retentée aussitôt, jusqu'à `MAX_ATTEMPTS` essais au total :

| Essai | Réglage |
|---|---|
| 1 | protocole de base : consigne seule, température 0, graine 42 |
| 2 | même chose, plus un message système qui rappelle le format JSON attendu |
| 3 | en plus, température 0,7, pénalité de répétition 1,3, graine 43, et pas de réflexion si le modèle le permet |

Les erreurs rattrapées sont surtout « réponse coupée » (boucle, ou réflexion trop longue) et « token repeat limit reached (status code: 500) » (Ollama arrête lui-même une boucle). `analyze.py` compte à part les images notées après un nouvel essai (colonne `n_retried` du leaderboard).

## Analyser les notes

```bash
uv run python analyze.py --testbench ../sct_generation/work/testbench/val/gray/testbench.csv
```

Le script rattache chaque note aux métriques de l'image grâce à `item_id` (seules les notes de ce banc d'essai sont prises), puis écrit dans `results/analysis/<split>_<style>/` :

| Fichier | Contenu |
|---|---|
| `leaderboard.csv` | une ligne par (modèle, prompt), du meilleur juge au moins bon |
| `correlations.csv` | Spearman entre la note et chaque métrique (coupe et volume) |
| `filtering.csv` | gain d'un filtrage par le juge, comparé à un filtrage oracle et au hasard |
| `generators.csv` | qualité de chaque générateur de sCT, dont la MAE par centre |
| `scores_and_metrics.csv` | chaque note avec les métriques de l'image notée |
| `scatter.png` | note du VLM en fonction de la MAE de la coupe, un graphique par modèle |

Les corrélations sont **orientées** : +1 veut toujours dire « le VLM donne les meilleures notes aux meilleurs sCT », 0 « aucun lien ». Pour la MAE, où plus bas = meilleur, on change donc le signe. Les colonnes principales du leaderboard :

| Colonne | Question |
|---|---|
| `spearman_mae_hu_slice` (+ `_ci_low`, `_ci_high`) | le classement des notes suit-il celui de la MAE ? Intervalle de confiance à 95 % par bootstrap sur les patients |
| `pearson_mae_hu_slice` | relation linéaire entre note et MAE |
| `spearman_intra` | à anatomie égale (même patient, même coupe), le VLM classe-t-il bien les sCT des différents générateurs ? La mesure la plus stricte |
| `auroc` | le VLM sépare-t-il les coupes acceptables (MAE < `ACCEPTABLE_THRESHOLD`) des autres ? 0,5 = hasard |
| `auroc_80`, `auroc_120` | la même chose avec un seuil de 80 et de 120 HU : le classement des juges ne doit pas dépendre du seuil |
| `n_errors`, `n_retried` | images restées en échec (une note sans justification compte comme un échec), et images notées seulement après un nouvel essai |
| `score_std` | dispersion des notes : proche de 0, le VLM donne toujours la même note |
| `latency_s_mean`, `vram_gb` | coût du juge |

Si `sct_generation/dose.py` a tourné sur la même partie du split, ses métriques de dose (gamma, écarts de DVH, en photons et en protons) sont ajoutées automatiquement à `correlations.csv` et `generators.csv`. Il suffit de relancer `analyze.py`, sans refaire le benchmark.

## Comparer les configurations

```bash
uv run python compare.py --split val
```

rassemble les `leaderboard.csv` de tous les dossiers `results/analysis/<split>_<style>/` dans `results/analysis/configurations_val.csv` (sans `--split` : `configurations.csv`, val et test), une ligne par (rendu, modèle, prompt), de la meilleure corrélation à la moins bonne. On choisit la configuration sur val, puis on lance le test une seule fois avec elle.

La métrique de référence, le seuil d'acceptabilité, le nombre de tirages du bootstrap et la part gardée au filtrage se règlent dans la section « Analyse » de `config.py`.

## Règle importante

Le VLM ne voit que le PNG et le prompt. Les métriques (MAE, PSNR, SSIM, gamma, DVH) ne sont jamais lues par `benchmark.py`. On les rattache aux scores au moment de l'analyse, grâce à `item_id`.
