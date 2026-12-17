# Volet Synthèse

| Dossier | Rôle |
|---|---|
| [`sct_generation/`](sct_generation/) | produire les sCT (U-Net en validation croisée + 3 modèles publiés), puis le banc d'essai : métriques contre le vrai CT et images envoyées aux VLM |
| [`pipeline/`](pipeline/) | faire noter les sCT par les VLM via Ollama, puis analyser les notes (leaderboard) |
| [`results/`](results/) | jugements des VLM et analyses : campagne 1 dans `results/`, campagne 2 dans `results/v2/` |
| [`report/`](report/) | rapports et présentations : campagne 1 à la racine ; campagne 2 dans `site_campagne2/` (site final, rapport, présentation de la recette) et `rapport_synthese/` (sources du rapport) |

Le guide complet est dans [`Mode d'emploi du volet Synthèse.html`](Mode%20d'emploi%20du%20volet%20Synth%C3%A8se.html).

## Résultats de la campagne 2

Sur les 60 patients de test, le meilleur juge est `gemma4:31b` avec la consigne `mri_consistency_v1` et l'affichage `large` : corrélation à anatomie égale 0,54 [0,44 ; 0,64] et 86 % des paires bien classées. Un juge qui ne regarde pas l'image (l'ordre moyen des générateurs) fait mieux : 0,77 et 96 %. Le VLM sépare bien les grands écarts (94 % au-delà de 50 HU), pas les petits (49 % sous 10 HU, le hasard). Détails dans le [rapport de synthèse](report/site_campagne2/rapport-synthese.pdf) et le [site](report/site_campagne2/index.html) ; chiffres bruts dans [`results/v2/analysis/test/leaderboard.csv`](results/v2/analysis/test/leaderboard.csv).

## Campagne 2 (novembre 2026)

La question n'est plus « le VLM distingue-t-il un bon sCT d'un sCT raté ? », mais « parmi plusieurs
sCT **corrects** d'un même patient, le VLM sait-il dire lequel est le meilleur ? ».

- **sCT** : 5 par patient, tous corrects. Notre U-Net à 50 et 100 époques, entraîné en validation
  croisée à 5 groupes (chaque patient est prédit par un U-Net qui ne l'a jamais vu), et les trois
  modèles publiés Li, Fu et Spadea. Les 180 patients du cerveau de SynthRAD2023.
- **VLM** : 9 modèles locaux de 27 à 36 milliards de paramètres prévus, tels quels (aucun
  réentraînement) : `qwen3.8:27b`, `qwen3.6:35b-a3b`, `gemma4:31b`, `medgemma:27b`, `qwen3-vl:32b`, `qwen3-vl:30b`, MiniCPM-V 4.7 (`openbmb/minicpm-v4.7:35b-a3b-q4_K_M`), Nemotron 3 Nano Omni (`nemotron3:33b`) et Muse Glimmer 30B (`hf.co/meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M`). Les 5 derniers sont à télécharger (voir `pipeline/README.md`).
  **7 ont effectivement été évalués** : Muse Glimmer a renvoyé des réponses vides et MiniCPM-V n'a pas pu être lancé ; ils n'ont pas de résultats.
- **Ce que voit le VLM** : dans un seul message, des images séparées et décrites une à une : les 3
  coupes de l'IRM, puis les 3 mêmes coupes du sCT. 4 affichages du sCT sont comparés : `large`
  (−1000 à +1000 HU), `cerveau` (0 à 80 HU), `3canaux` (3 fenêtres dans les 3 canaux de l'image)
  et `cerveau_os` (fenêtre cerveau puis fenêtre os : 9 images). Jamais le vrai CT.
- **Réponse** : une explication courte (ce qui est correct, chaque défaut avec l'image et la région),
  puis une note sur 100 avec des repères. 3 consignes : `quality_v1`, `mri_consistency_v1`, `checklist_v1`.
- **Plan** : phase 1, les 4 affichages sur environ 40 patients de val ; phase 2, les 3 consignes sur
  l'affichage choisi et les 120 patients de val ; test final, une seule fois, sur les 60 patients de test.
- **Mesure principale** : la corrélation à anatomie égale (`spearman_intra`) : pour chaque patient,
  le classement de ses 5 sCT par le VLM suit-il celui de leur MAE ? Plus l'analyse par paires (écart
  d'au moins 10 HU), la comparaison à un juge qui ne regarde pas l'image (ordre moyen des
  générateurs), la dose, les résultats par hôpital et sans le centre C, et des intervalles de
  confiance par bootstrap sur les patients.

## Où lancer le code

Tout se lance **sur la station `latim5090`**, en SSH via Tailscale (`ssh student@<adresse Tailscale de la station>`, adresse et accès à demander à l'encadrant) :
c'est là que se trouvent le GPU, les données (`/home/student/DATA/SYNTHESIS/brain`), Ollama
(qui n'accepte que les connexions locales) et les modèles pré-entraînés installés par Vincent
(`/home/student/SYNTHETIC_CT/`).

Le compte `student` est partagé par toutes les équipes : même dossier personnel, même GPU,
même cache de modèles Ollama. On ne décharge ni ne supprime jamais un modèle qu'on n'a pas
chargé soi-même, et on lance les longs calculs aux heures creuses.

## Environnement Python

L'environnement est géré par [`uv`](https://docs.astral.sh/uv/), comme recommandé sur la station.
`pyproject.toml` liste les dépendances et `uv.lock` fige leurs versions exactes, y compris le
PyTorch compilé pour CUDA 13 dont la RTX 5090 a besoin.

```bash
cd Synthesis
uv sync                                                                  # une seule fois
uv run python -c "import torch; print(torch.cuda.is_available())"       # doit afficher True
```

Ensuite, chaque script se lance avec `uv run python ...`, depuis son dossier. Pour ajouter une
bibliothèque : `uv add <nom>` sur ton PC (et non `pip install`, qui ne serait pas enregistré),
puis commiter `pyproject.toml` **et** `uv.lock`.

## Tout lancer : `run_all.sh`

Une seule commande fait toute la campagne 2, de l'entraînement des U-Net au test final. Chaque étape
saute ce qui est déjà fait : après une coupure, on relance la même commande.

```bash
cd Synthesis
bash run_all.sh plan      # ce qui va tourner, ce qui est déjà fait, durée estimée (ne lance rien)
bash run_all.sh essai     # essai rapide de toute la chaîne, rangé à part (environ 40 min)

tmux new -s campagne2     # le vrai lancement, dans tmux (environ 4 jours)
bash run_all.sh 2>&1 | tee -a campagne2.log
```

Étapes, dans l'ordre (chacune peut aussi se lancer seule : `bash run_all.sh phase2`, par exemple) :

| Étape | Ce qu'elle fait | Durée |
|---|---|---|
| `sct` | découpage, pré-traitement, 5 U-Net de 100 époques, sCT du U-Net et de Li, Fu, Spadea, banc d'essai val et test | environ 8 h |
| `dose` | gamma et DVH en photons et protons ; avec `bash run_all.sh`, tourne en arrière-plan sur le processeur | environ 9 h, en parallèle |
| `phase1` | 4 affichages × `quality_v1` × 9 VLM, patients de la phase 1 ; choisit l'affichage | environ 26 h |
| `phase2` | 3 consignes × 9 VLM sur l'affichage choisi, 120 patients ; choisit le modèle et la consigne | environ 50 h |
| `test` | la consigne et l'affichage choisis, les 9 VLM, 60 patients de test, une seule fois | environ 9 h 30 |
| `analyse` | refait toutes les analyses (avec les doses) | quelques minutes |

Réglages à écrire devant la commande : `MODELS="..."` (limiter les VLM), `AFFICHAGE=cerveau`,
`CONSIGNE=quality_v1`, `TEST_MODELS=best`, `MAX_PATIENTS=2`, `DOSE=0`, `PULL=1` (détails en tête de
`run_all.sh`). Les durées sont des estimations : `bash run_all.sh plan` les recalcule avec les temps
réellement mesurés.

Résultats dans `results/v2/analysis/phase1/`, `phase2/` et `test/` (`leaderboard.csv` d'abord). Seule
la configuration choisie sur val compte pour le test : la choisir après coup sur le test fausserait
le résultat.

## Campagne 1

Les scripts de la campagne 1 ont été remplacés ; ses résultats restent dans `results/judgements.csv`
et `results/analysis/`, et ses rapports dans `report/`. `report/make_example_figure.py` utilise
l'ancien rendu sur une seule image : il ne marche plus avec le code actuel (le récupérer dans
l'historique git si besoin).
