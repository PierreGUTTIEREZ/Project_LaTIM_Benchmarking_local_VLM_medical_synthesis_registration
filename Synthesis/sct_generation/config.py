"""Paramètres de la génération des sCT (IRM -> CT) et du banc d'essai, campagne 2.

Campagne 2 (novembre 2026) : on ne compare plus des sCT bons et ratés, mais plusieurs sCT
corrects d'un même patient. Cinq générateurs par patient (GENERATORS) : notre U-Net à 50 et
100 époques, entraîné en validation croisée pour qu'aucun patient ne soit prédit par un modèle
qui l'a vu, et les trois modèles publiés Li, Fu et Spadea. Les 180 patients du cerveau.

Quelques réglages peuvent être changés sans toucher au code, par des variables d'environnement :
les chemins (SYNTHRAD_DIR, WORK_DIR, PRETRAINED_PYTHON, PRETRAINED_SCRIPT), et EPOCHS, UNET_RUN
et TESTBENCH_NAME, que `bash run_all.sh essai` utilise pour un essai rapide rangé à part.
"""

import os
from pathlib import Path

SCT_DIR = Path(__file__).resolve().parent

# --- Données ----------------------------------------------------------------

# Dossier d'une région de SynthRAD2023 (Task1, IRM -> CT) sur latim5090.
# Il contient directement les dossiers patients : 1BA001/, 1BA005/, ...
SYNTHRAD_DIR = Path(os.environ.get("SYNTHRAD_DIR", "/home/student/DATA/SYNTHESIS/brain"))

# Découpage de la campagne 2 (make_split.py) : pour chaque patient, son groupe de validation
# croisée (fold), sa partie (val ou test) et s'il fait partie du sous-ensemble de la phase 1.
# L'ancien découpage (task1_brain.csv, train / val / test) reste versionné pour les anciens résultats.
SPLIT_CSV = SCT_DIR / "splits" / "task1_brain_cv.csv"

# Noms des fichiers dans chaque dossier patient.
SOURCE_FILE = "mr.nii.gz"
CT_FILE = "ct.nii.gz"
MASK_FILE = "mask.nii.gz"

# Tout ce qui est dérivé des images patient va dans work/, qui n'est pas versionné.
WORK_DIR = Path(os.environ.get("WORK_DIR", SCT_DIR / "work"))
CACHE_DIR = WORK_DIR / "cache"
RUNS_DIR = WORK_DIR / "runs"

# Plage de HU conservée pour le CT (même plage que le challenge SynthRAD2023).
CT_MIN_HU = -1024
CT_MAX_HU = 3000

# --- Découpage (make_split.py) -------------------------------------------------

# Validation croisée du U-Net : les patients sont répartis en N_FOLDS groupes, équilibrés par
# hôpital. Le U-Net du groupe k est entraîné sur les autres groupes et ne prédit que le groupe k.
N_FOLDS = 5

# Part des patients gardés pour le test final des VLM (un tiers : 60 sur 180), le reste sert à
# choisir l'affichage, la consigne et le modèle (validation, 120 patients). Équilibré par
# hôpital et par groupe. Les deux découpages sont indépendants : le U-Net n'a jamais vu le
# patient qu'il prédit, qu'il soit en val ou en test.
TEST_FRACTION = 1 / 3

# Phase 1 (choix de l'affichage) : sous-ensemble de la validation, équilibré par hôpital.
PHASE1_PATIENTS = 40

# Les patients déjà jugés par des VLM en campagne 1 (parties val et test de l'ancien découpage :
# 54 patients) ne vont pas dans le test de la campagne 2. Nos choix de consignes et d'affichages
# s'appuient sur les résultats de la campagne 1 : le test doit rester des patients jamais regardés.
PREVIOUS_SPLIT_CSV = SCT_DIR / "splits" / "task1_brain.csv"
PREVIOUSLY_JUDGED_PARTS = ["val", "test"]

# --- Entraînement du U-Net (train.py) -------------------------------------------

PATCH_SIZE = 256           # taille des coupes recadrées vues pendant l'entraînement
BATCH_SIZE = 16
SLICES_PER_EPOCH = 2000    # une époque = 2000 coupes tirées au hasard
EPOCHS = int(os.environ.get("EPOCHS", "100"))
LEARNING_RATE = 2e-4
NUM_WORKERS = 4            # processus qui préparent les batchs en parallèle (0 pour déboguer)

# Nombre de filtres à chaque niveau du U-Net (voir monai.networks.nets.BasicUNet).
UNET_FEATURES = (32, 32, 64, 128, 256, 32)

# Époques gardées : deux U-Net corrects, de qualité un peu différente (en campagne 1, environ
# 110 et 100 HU de MAE). Les époques 1 à 20 donnaient des sCT ratés : on ne les garde plus.
# Avec EPOCHS = 100 : époques 50 et 100.
CHECKPOINT_EPOCHS = sorted({max(1, EPOCHS // 2), EPOCHS})

# Nom du dossier des U-Net de la validation croisée : work/runs/unet_cv/fold_<k>/.
UNET_RUN = os.environ.get("UNET_RUN", "unet_cv")

# Pendant l'entraînement, MAE de suivi calculée sur quelques patients du groupe laissé de côté
# (seulement pour surveiller la courbe : aucun choix n'est fait dessus).
MONITOR_PATIENTS = 6

SEED = 42

# --- Modèles pré-entraînés : FedSynthCT-Brain (Li, Fu, Spadea) -----------------

# Vincent a installé sur la station trois modèles IRM T1 -> CT déjà entraînés, issus de
# SlicerModalityConverter (https://github.com/ciroraggio/SlicerModalityConverter), avec un
# script pour les lancer (guide : /home/student/SYNTHETIC_CT/GUIDE.md). Ils tournent dans
# son environnement Python à lui : pretrained.py se contente d'appeler son script.
PRETRAINED_PYTHON = Path(os.environ.get("PRETRAINED_PYTHON", "/home/vincent/venvs/TS/bin/python"))
PRETRAINED_SCRIPT = Path(os.environ.get("PRETRAINED_SCRIPT", "/home/student/SYNTHETIC_CT/code/synthesize.py"))
PRETRAINED_DEVICE = "cuda:0"

# Suffixes des fichiers écrits par son script : <patient>_li.synct.nii.gz, etc.
PRETRAINED_MODELS = ["li", "fu", "spadea"]

# Les sCT sont écrits dans work/pretrained/all/<patient>/. Ceux de la campagne 1, rangés dans
# work/pretrained/<val|test|train>/<patient>/, sont retrouvés et réutilisés tels quels.
PRETRAINED_DIR = WORK_DIR / "pretrained"

# Ces modèles ont été entraînés en partie sur SynthRAD2023 (Raggio et al., 2025) : le centre C
# a servi à l'entraînement (29 patients, on ne sait pas lesquels). On garde ces patients : la
# vérité terrain (l'erreur contre le vrai CT) reste exacte, et en campagne 1 l'avantage de ces
# modèles sur le centre C était du même ordre que celui de notre U-Net, qui ne l'a jamais vu
# (le centre C est simplement plus facile). L'analyse donne les résultats avec et sans lui.
PRETRAINED_SEEN_CENTERS = ["C"]

# --- Les sCT comparés ----------------------------------------------------------

# Nom de chaque générateur dans les CSV. Le banc d'essai ne prend que ceux-là, même si d'autres
# sCT traînent dans work/ (ceux de la campagne 1, par exemple).
UNET_GENERATORS = [f"{UNET_RUN}/epoch_{epoch:03d}" for epoch in CHECKPOINT_EPOCHS]
PRETRAINED_GENERATORS = [f"fedsynth/{model}" for model in PRETRAINED_MODELS]
GENERATORS = UNET_GENERATORS + PRETRAINED_GENERATORS

# --- Banc d'essai : coupes, images, métriques -----------------------------------

TESTBENCH_DIR = WORK_DIR / os.environ.get("TESTBENCH_NAME", "testbench_v2")

# Coupes axiales montrées pour chaque sCT, en position relative dans l'étendue du corps
# (0 = première coupe qui contient le patient, en bas ; 1 = dernière, en haut). Ce sont les
# mêmes coupes pour tous les sCT d'un patient : on compare les générateurs à anatomie égale.
SLICE_POSITIONS = [0.35, 0.5, 0.65]
SLICE_NAMES = ["lower", "middle", "upper"]   # utilisés dans la description des images au VLM

# Marge autour du corps quand on recadre la coupe, en pixels.
CROP_MARGIN = 10

# Taille de chaque image envoyée au VLM (carrée, en pixels). Les images sont envoyées
# séparément, chacune à cette taille, et non plus regroupées sur un seul PNG.
IMAGE_SIZE = 512

# Fenêtres d'affichage du sCT. Une vue = une ou trois fenêtres (HU min, HU max). Trois fenêtres
# vont dans les trois canaux d'une même image : ce n'est pas de la « couleur » décorative, c'est
# trois réglages de contraste empilés, comme le fait Google pour MedGemma.
WINDOW_WIDE = (-1000, 1000)
WINDOW_BRAIN = (0, 80)
WINDOW_BONE = (-500, 1300)
WINDOWS_3_CHANNELS = [(-1024, 1024), (-135, 215), (0, 80)]

# Les 4 affichages comparés en phase 1. Le VLM reçoit toujours les 3 coupes de l'IRM, puis les
# 3 mêmes coupes du sCT pour chaque vue de l'affichage (3 ou 6 images de sCT). `label` est
# la description donnée au VLM, en anglais comme les consignes.
DISPLAYS = {
    "large": [
        {"name": "large", "windows": [WINDOW_WIDE],
         "label": "wide window (-1000 to +1000 HU)"},
    ],
    "cerveau": [
        {"name": "cerveau", "windows": [WINDOW_BRAIN],
         "label": "brain window (0 to 80 HU)"},
    ],
    "3canaux": [
        {"name": "3canaux", "windows": WINDOWS_3_CHANNELS,
         "label": "three windows stacked in the three image channels "
                  "(red: -1024 to +1024 HU, green: -135 to +215 HU, blue: 0 to 80 HU)"},
    ],
    "cerveau_os": [
        {"name": "cerveau", "windows": [WINDOW_BRAIN],
         "label": "brain window (0 to 80 HU)"},
        {"name": "os", "windows": [WINDOW_BONE],
         "label": "bone window (-500 to +1300 HU)"},
    ],
}

# Avant le rendu, tout ce qui est hors du masque du corps est mis à l'air (-1024 HU), pour tous
# les sCT. Sans ça, le VLM pourrait reconnaître un modèle à son fond (bruité pour le U-Net,
# parfaitement noir pour les modèles pré-entraînés) au lieu de juger l'anatomie.
# Les métriques, elles, sont toujours calculées dans le masque.
MASK_OUTSIDE_BODY = True

# --- Métriques de dose (dose.py) -----------------------------------------------

# Principe (celui de SynthRAD2023) : on optimise un plan de traitement sur le vrai CT, puis on
# recalcule exactement le même plan (mêmes faisceaux, mêmes poids) sur chaque sCT, et on compare
# les deux doses. Le calcul de dose est fait par pyRadPlan (portage Python de matRad, DKFZ).
DOSE_MODALITIES = ["photons", "protons"]

# SynthRAD2023 ne fournit ni contours ni plans cliniques. On définit donc pour chaque patient une
# cible sphérique (PTV) de DOSE_TARGET_RADIUS_MM, centrée sur les tissus mous de la tête (le
# cerveau pour l'essentiel). Toutes les métriques de dose dépendent de ce choix : le dire dans le rapport.
DOSE_TARGET_RADIUS_MM = 15.0
DOSE_PRESCRIPTION_GY = 60.0       # 60 Gy : dose classique d'un gliome
DOSE_GRID_MM = 3.0                # grille de calcul de la dose
DOSE_GANTRY_ANGLES = {
    "photons": [0, 72, 144, 216, 288],   # IMRT 5 faisceaux coplanaires
    "protons": [90, 270],                # 2 faisceaux latéraux opposés
}

# Gamma : critère global 2 % / 2 mm, sur les voxels qui reçoivent plus de 10 % de la dose
# maximale (critères de SynthRAD2023). Les doses sont ramenées sur une grille de GAMMA_GRID_MM
# avant le calcul, pour qu'il reste rapide.
GAMMA_DOSE_PERCENT = 2.0
GAMMA_DISTANCE_MM = 2.0
GAMMA_CUTOFF_PERCENT = 10.0
GAMMA_GRID_MM = 2.0

# Le calcul de dose tourne sur le processeur : le GPU reste libre pour Ollama, et dose.py peut
# tourner en même temps que le benchmark des VLM.
DOSE_USE_GPU = False

# Doses de référence (plan sur le vrai CT), enregistrées pour pouvoir les vérifier à l'œil.
DOSE_DIR = WORK_DIR / "dose"

# Résultats de la campagne 1, relus pour ne pas recalculer ce qui l'a déjà été (métriques du
# volume entier et doses des sCT Li, Fu et Spadea, qui n'ont pas changé).
LEGACY_TESTBENCH_DIR = WORK_DIR / "testbench"
