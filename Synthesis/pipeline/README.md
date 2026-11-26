# Pipeline : les VLM comme juges des sCT (campagne 2)

Ce dossier fait noter les sCT du banc d'essai par des VLM locaux servis par Ollama, puis compare
leurs notes aux vraies métriques. Normalement, tout se lance avec `bash run_all.sh` (dossier
`Synthesis/`) ; les commandes ci-dessous servent à refaire une étape à la main, sur la station,
depuis ce dossier (`cd Synthesis/pipeline`), après un `uv sync`.

| Fichier | Rôle |
|---|---|
| `config.py` | serveur Ollama, modèles, consignes, nouveaux essais, réglages de l'analyse |
| `vlm_manager.py` | charger, décharger et lister les modèles (module et ligne de commande) |
| `judge.py` | faire juger un sCT (plusieurs images dans un message) : explication puis note sur 100 |
| `benchmark.py` | tous les modèles × toutes les consignes × tous les sCT, vers un CSV |
| `analyze.py` | rattache les notes aux métriques, leaderboard, choix de l'affichage ou de la configuration |
| `plan.py` | ce que va faire `run_all.sh`, avec une estimation de durée |

## Modèles

Seulement des modèles locaux de 27 à 36 milliards de paramètres, capables de lire plusieurs
images, utilisés tels quels :

| Modèle | Remarque |
|---|---|
| `qwen3.8:27b` | le meilleur juge de la campagne 1 (référence) |
| `qwen3-vl:32b` | Qwen3-VL dense, 33 milliards |
| `qwen3-vl:30b` | Qwen3-VL MoE (environ 3 milliards actifs) : rapide |
| `qwen3.6:35b-a3b` | Qwen 3.6 MoE, 36 milliards |
| `gemma4:31b` | Gemma 4 (Google) |
| `medgemma:27b` | MedGemma 27B (Google, médical) |
| `openbmb/minicpm-v4.7:35b-a3b-q4_K_M` | MiniCPM-V 4.7 MoE (OpenBMB), 3 milliards actifs |
| `nemotron3:33b` | Nemotron 3 Nano Omni MoE (NVIDIA), 3 milliards actifs |
| `hf.co/meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M` | Muse Glimmer 30B dense (Meta, GGUF officiel) |

`qwen3-vl:32b`, `qwen3-vl:30b` et les trois derniers n'étaient pas dans le cache partagé le
26/11/2026 : les télécharger avant le lancement (environ 100 Go, vérifier `df -h /` d'abord), puis
vérifier qu'Ollama leur voit la capacité « vision » :

```bash
for m in qwen3-vl:32b qwen3-vl:30b openbmb/minicpm-v4.7:35b-a3b-q4_K_M nemotron3:33b hf.co/meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M; do
    uv run python vlm_manager.py pull "$m"
done
uv run python vlm_manager.py info
```

Un modèle sans « vision » est sauté par le benchmark avec un message (pour Muse Glimmer, une autre
version existe : `odytrice/muse:30b`).

Les modèles de 4 à 13 milliards de la campagne 1 sont retirés, ainsi que les copies modifiées par
d'autres groupes (noms en `-5090` ou `odytrice/...`).

## Ce que reçoit le VLM

Un seul message avec des images séparées, dans cet ordre : les 3 coupes de l'IRM (bas, milieu,
haut), puis les mêmes coupes du sCT, dans un ou deux affichages (6 ou 9 images). Le texte commence
par la description de chaque image, écrite à partir du banc d'essai :

```
You are given 6 images of the same patient's head, in this order:
Image 1: MRI, lower slice.
...
Image 4: generated CT, brain window (0 to 80 HU), lower slice.
...
```

puis la consigne. Les trois consignes (`PROMPTS` dans `config.py`) demandent d'abord une
explication de 3 à 5 phrases (ce qui est correct, puis chaque défaut avec le numéro de l'image, la
région et la gravité), puis une note sur 100 avec des repères (100 = indiscernable d'un vrai CT,
80 = défauts mineurs, 60 = défauts visibles, 40 = défauts majeurs, 20 ou moins = inutilisable) :

| Consigne | Idée |
|---|---|
| `quality_v1` | jugement global, défauts subtils compris (consigne de la phase 1) |
| `mri_consistency_v1` | chaque structure du CT est-elle là où l'IRM la montre ? |
| `checklist_v1` | liste de contrôle région par région : crâne, cerveau, ventricules, sinus, tissus mous, artefacts |

La réponse est imposée par un schéma JSON (`{"assessment": ..., "score": ...}`, explication
d'abord). Le VLM ne voit jamais le vrai CT ni les métriques. On ne modifie jamais une consigne
déjà utilisée : on en ajoute une nouvelle (`_v2`).

## Gérer les modèles

```bash
uv run python vlm_manager.py list                     # modèles installés
uv run python vlm_manager.py ps                       # ce qui est en mémoire
uv run python vlm_manager.py load qwen3-vl:30b        # charger (affiche le temps et la VRAM)
uv run python vlm_manager.py unload qwen3-vl:30b      # décharger
uv run python vlm_manager.py info                     # version exacte de chaque modèle -> results/v2/ollama_models.csv
```

Le GPU est partagé : avant de lancer quoi que ce soit, `ps` montre si quelqu'un d'autre l'utilise.
On ne décharge jamais le modèle de quelqu'un d'autre.

## Tester un modèle sur un sCT

```bash
TB=../sct_generation/work/testbench_v2/val/cerveau/testbench.csv
uv run python judge.py qwen3-vl:30b $TB --show-prompt                           # première ligne du banc d'essai
uv run python judge.py qwen3.8:27b $TB --item 1BA001_fedsynth-li_cerveau --prompt checklist_v1
```

## Lancer le benchmark

```bash
uv run python benchmark.py --testbench $TB --models qwen3-vl:30b --max-patients 2     # essai
uv run python benchmark.py --testbench ../sct_generation/work/testbench_v2/val/*/testbench.csv --phase1
uv run python benchmark.py --testbench $TB --prompts quality_v1 mri_consistency_v1 checklist_v1
```

Chaque modèle est chargé une fois, juge tout ce qui reste à faire (toutes les consignes, tous les
bancs d'essai donnés), puis est déchargé. Résultats dans `results/v2/judgements.csv`, écrit au fur
et à mesure ; relancer la même commande saute ce qui est déjà jugé et retente les erreurs.

| Colonne | Contenu |
|---|---|
| `model`, `prompt_name`, `item_id`, `display` | qui a jugé quel sCT, avec quelle consigne et quel affichage |
| `score`, `assessment` | la note et l'explication du VLM |
| `latency_s`, `vram_gb` | temps de réponse et VRAM occupée |
| `error`, `attempt`, `retry_errors` | vide si tout va bien ; essai qui a donné la note ; erreurs des essais ratés |
| `tokens`, `prompt_tokens`, `thinking_chars` | tokens générés, tokens lus (images comprises), longueur de la réflexion cachée |
| `model_digest`, `timestamp` | empreinte du modèle (voir `results/v2/ollama_models.csv`), date |

Une réponse en échec (coupée au plafond de tokens, « token repeat limit » d'Ollama, explication vide)
est retentée jusqu'à 3 fois : protocole de base (température 0, graine 42), puis avec un rappel du
format JSON, puis avec un peu d'aléa et sans réflexion. Les modèles qui réfléchissent avant de
répondre ont un plafond de 8 192 tokens, les autres 2 048 ; le contexte est de 20 480 tokens (Qwen3-VL lit environ 1 050 tokens par image).

## Analyser

```bash
uv run python analyze.py --testbench ../sct_generation/work/testbench_v2/val/*/testbench.csv --phase1 \
    --select display --outdir ../results/v2/analysis/phase1
uv run python analyze.py --testbench $TB --select config --outdir ../results/v2/analysis/phase2
```

Toutes les corrélations sont **orientées** : +1 = le VLM donne les meilleures notes aux meilleurs
sCT, 0 = au hasard. Colonnes principales de `leaderboard.csv`, une ligne par (modèle, consigne,
affichage) :

| Colonne | Question |
|---|---|
| `spearman_intra` (+ intervalle de confiance) | **la mesure principale** : pour chaque patient, le classement de ses 5 sCT par le VLM suit-il celui de leur MAE (coupes montrées) ? Moyenne sur les patients |
| `pair_accuracy`, `n_pairs` | pour les paires de sCT d'un même patient dont la MAE diffère d'au moins 10 HU : part des paires bien ordonnées (0,5 = hasard) |
| `spearman_global` | corrélation sur tous les sCT, patients mélangés |
| `auroc` | séparation des sCT sous / au-dessus de 100 HU de MAE |
| `gain_vs_oracle` | garder la moitié la mieux notée : 1 = aussi bien que l'oracle, 0 = pas mieux que le hasard |
| `score_std`, `coverage`, `n_errors`, `n_retried` | dispersion des notes, part des sCT notés, échecs, nouveaux essais |

Les intervalles de confiance à 95 % viennent d'un bootstrap sur les patients. Le leaderboard
contient aussi une **référence** qui ne regarde pas l'image : elle note chaque sCT d'après le rang
moyen de son générateur (sur le test, appris sur val). Un VLM utile doit faire mieux qu'elle.

Autres fichiers : `comparisons.csv` (chaque configuration contre la meilleure, sur les mêmes
patients), `by_center.csv` (par hôpital et sans le centre C), `correlations.csv` (chaque métrique :
coupes, volume, dose), `generators.csv`, `scores_and_metrics.csv` (chaque note et son explication
avec les métriques) et `selection.json` (le choix fait : meilleur affichage en moyenne sur les
modèles en phase 1, meilleure configuration en phase 2, parmi celles notées à 90 % au moins).

Pour le test, `--selected ../results/v2/analysis/phase2/selection.json` marque la configuration
choisie sur val : c'est son résultat sur test qui compte.
