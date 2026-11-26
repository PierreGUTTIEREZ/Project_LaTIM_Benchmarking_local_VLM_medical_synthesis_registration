# Génération des sCT et du banc d'essai (campagne 2)

Ce dossier produit les CT synthétiques (sCT) jugés par les VLM, puis le banc d'essai : les images
envoyées aux VLM et les métriques de chaque sCT contre le vrai CT.

Cinq sCT par patient, tous corrects (`GENERATORS` dans `config.py`) :

- **notre U-Net 2D** (MONAI, perte L1) à **50 et 100 époques**, entraîné en **validation croisée à
  5 groupes** : le U-Net du groupe k est entraîné sur les 4 autres groupes et ne prédit que le
  groupe k. Chaque patient est donc prédit par un modèle qui ne l'a jamais vu ;
- **trois modèles publiés** (FedSynthCT-Brain : Li, Fu, Spadea), installés par Vincent sur la station
  depuis [SlicerModalityConverter](https://github.com/ciroraggio/SlicerModalityConverter), lancés
  sur les 180 patients.

| Fichier | Rôle |
|---|---|
| `config.py` | chemins, validation croisée, hyperparamètres, générateurs, coupes, fenêtres et affichages, dose |
| `make_split.py` | découpage : groupe de validation croisée, val / test, phase 1 |
| `preprocess.py` | normalise les volumes une fois pour toutes et les enregistre en `.npy` |
| `data.py` | normalisation, lecture du découpage et des volumes, tirage des coupes d'entraînement |
| `model.py` | construction du U-Net et prédiction d'un volume entier |
| `train.py` | entraîne les 5 U-Net (reprise automatique après une coupure) |
| `predict.py` | sCT du U-Net : chaque patient par le U-Net de son groupe, à 50 et 100 époques |
| `pretrained.py` | sCT de Li, Fu et Spadea (appelle le script de Vincent) |
| `sct_paths.py` | où est rangé chaque sCT, et lesquels existent déjà |
| `metrics.py` | MAE, PSNR et SSIM dans le masque du corps (définitions de SynthRAD2023) |
| `render.py` | fenêtrage, recadrage et rendu d'une coupe en PNG |
| `make_testbench.py` | métriques + images de tous les sCT, écrit un `testbench.csv` par affichage |
| `dose.py` | métriques de dose (gamma, DVH) : plan optimisé sur le vrai CT, recalculé sur chaque sCT |

Normalement, tout se lance d'un coup avec `bash run_all.sh` (dossier `Synthesis/`). Les commandes
ci-dessous servent à refaire une étape à la main, sur la station, depuis ce dossier.

## 1. Découpage

```bash
uv run python make_split.py     # -> splits/task1_brain_cv.csv (versionné)
```

Chaque patient reçoit un **groupe** (0 à 4) pour la validation croisée du U-Net, une **partie**
pour les VLM (`val` : 120 patients, pour tous les choix ; `test` : 60 patients, une seule fois à la
fin) et un drapeau **phase 1** (39 patients de val, pour comparer les affichages). Tout est
équilibré par hôpital (A, B, C). Le test ne contient aucun des 54 patients déjà jugés par des VLM
en campagne 1 (val et test de l'ancien découpage) : nos choix s'appuient sur ces résultats, le
test doit rester des patients jamais regardés. Le fichier n'est jamais réécrit ; l'ancien découpage de la
campagne 1 (`task1_brain.csv`) reste pour les anciens résultats.

## 2. Pré-traitement et entraînement

```bash
uv run python preprocess.py
uv run python train.py --all          # les 5 U-Net l'un après l'autre (ou --fold 2)
```

Chaque U-Net est écrit dans `work/runs/unet_cv/fold_<k>/` : `checkpoints/epoch_050.pt`,
`epoch_100.pt`, `last.pt` (pour reprendre) et `training_log.csv`. Si l'entraînement est coupé,
relancer la même commande repart de la dernière époque terminée. La MAE de suivi (sur 6 patients
laissés de côté) ne sert qu'à surveiller la courbe.

## 3. sCT

```bash
uv run python predict.py        # -> work/runs/unet_cv/predictions/epoch_050/<patient>/sct.nii.gz (et epoch_100)
uv run python pretrained.py     # -> work/pretrained/all/<patient>/<patient>_{li,fu,spadea}.synct.nii.gz
```

Les sCT de Li, Fu et Spadea déjà faits en campagne 1 (`work/pretrained/val/` et `test/`) sont
retrouvés et réutilisés sans recalcul.

> **Centre C :** FedSynthCT-Brain a été entraîné en partie sur SynthRAD2023 (centre C : 29 patients,
> on ne sait pas lesquels). On garde ces patients : l'erreur contre le vrai CT reste exacte, et en
> campagne 1 l'avantage de ces modèles sur le centre C était du même ordre que celui de notre
> U-Net, qui ne l'a jamais vu. La colonne `maybe_seen_in_training` le signale, et l'analyse donne
> aussi les résultats sans le centre C.

## 4. Banc d'essai

```bash
uv run python make_testbench.py --split val     # les 4 affichages
uv run python make_testbench.py --split test
```

Pour chaque patient, les mêmes 3 coupes axiales (35 %, 50 % et 65 % de la hauteur du corps) sont
prises dans l'IRM et dans ses 5 sCT, recadrées sur le corps (fond mis à l'air) et enregistrées
en PNG séparés de 512 px, sans texte. Un `testbench.csv` par affichage, une ligne par sCT :

| Affichage | Images du sCT après les 3 IRM |
|---|---|
| `large` | 3 coupes, fenêtre −1000 à +1000 HU |
| `cerveau` | 3 coupes, fenêtre 0 à 80 HU |
| `3canaux` | 3 coupes, trois fenêtres dans les trois canaux (−1024/+1024, −135/+215, 0/80 HU) |
| `cerveau_os` | 3 coupes fenêtre cerveau, puis 3 coupes fenêtre os (−500 à +1300 HU) |

Colonnes principales : `item_id`, `image_paths` et `image_labels` (les images et leur description,
dans l'ordre où le VLM les reçoit), `patient_id`, `center`, `fold`, `phase1`, `generator`,
`mae_hu`/`psnr_db`/`ssim` (volume entier) et `mae_hu_slice`/`psnr_db_slice`/`ssim_slice` (moyenne
des 3 coupes montrées : ce que le VLM voit). Résultat dans `work/testbench_v2/<split>/<affichage>/`,
les images dans `work/testbench_v2/renders/<patient>/` (partagées entre affichages). Si le banc
d'essai est déjà à jour, rien n'est refait (`--force` pour le reconstruire).

## 5. Dose

```bash
uv run python dose.py --split val     # puis --split test
```

Même principe que SynthRAD2023 : pour chaque patient, un plan est optimisé sur le **vrai CT**, puis
recalculé tel quel sur chaque sCT, et les deux doses sont comparées ([pyRadPlan](https://github.com/e0404/pyRadPlan),
photons IMRT 5 faisceaux et protons 2 faisceaux, sur le processeur). Quelques minutes par patient.
Résultat : `work/testbench_v2/<split>/dose_metrics.csv`, que `pipeline/analyze.py` lit tout seul.

| Métrique (par modalité) | Contenu | Meilleur si |
|---|---|---|
| `gamma_…` | taux de réussite gamma 2 %/2 mm (seuil 10 %), en % | plus haut |
| `dose_diff_…` | écart de dose moyen là où la dose dépasse 10 % du maximum, en % de la prescription | plus bas |
| `ptv_d98_…`, `ptv_d2_…` | écart de D98 et de D2 de la cible, en % de la prescription | plus bas |
| `body_dmean_…` | écart de dose moyenne dans le corps, en % de la prescription | plus bas |

> **Limite à dire dans le rapport :** SynthRAD2023 ne fournit ni contours ni plans cliniques. La
> cible est une sphère de 15 mm de rayon centrée sur les tissus mous, prescription 60 Gy.

## Essai rapide

`bash run_all.sh essai` (dans `Synthesis/`) refait toute la chaîne avec 2 époques et 2 patients par
partie, rangée à part (`work/runs/unet_essai/`, `work/testbench_essai/`), grâce aux variables
d'environnement `EPOCHS`, `UNET_RUN` et `TESTBENCH_NAME` lues par `config.py`. Le pré-traitement et
les sCT de Li, Fu et Spadea sont partagés avec la vraie campagne.

## Données patient

Tout ce qui est dérivé des images (volumes pré-traités, checkpoints, sCT, PNG) est écrit dans
`work/`, qui est exclu de git.
