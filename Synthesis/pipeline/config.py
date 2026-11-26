"""Paramètres du banc d'essai des VLM, campagne 2.

Tout ce qu'on est amené à modifier d'une expérience à l'autre est regroupé ici,
pour ne pas avoir à fouiller dans le code.

Campagne 2 : le VLM reçoit plusieurs images séparées (3 coupes d'IRM, puis les mêmes coupes
du sCT dans un ou deux affichages), écrit une explication courte puis donne une note sur 100.
On compare les 5 sCT corrects de chaque patient. Les résultats de la campagne 1 restent dans
results/ (judgements.csv, analysis/) ; ceux de la campagne 2 vont dans results/v2/.
"""

import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
SYNTHESIS_DIR = PIPELINE_DIR.parent

# --- Serveur Ollama ---------------------------------------------------------

# Sur latim5090, Ollama est un service partagé qui n'écoute qu'en local :
# le pipeline doit donc être lancé sur la station (via SSH), pas depuis un portable.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# Le premier chargement d'un gros modèle peut prendre plusieurs minutes, et une réponse avec
# réflexion sur 9 images aussi.
REQUEST_TIMEOUT_S = 900

# --- Modèles à évaluer ------------------------------------------------------

# Seulement des modèles de 27 à 36 milliards de paramètres, capables de lire plusieurs images.
# Les modèles de 4 à 13 milliards de la campagne 1 ne distinguaient pas les sCT entre eux : on ne
# les garde plus. Les copies modifiées par d'autres groupes (noms en -5090 ou odytrice/...) sont
# laissées de côté. Ceux marqués « à télécharger » n'étaient pas dans le cache partagé le
# 26/11/2026 : les télécharger avant (vlm_manager.py pull, ou PULL=1 devant run_all.sh) et
# vérifier avec « vlm_manager.py info » qu'Ollama leur voit la capacité « vision » (sinon le
# benchmark les saute).
MODELS = [
    "qwen3.8:27b",       # Qwen 3.8, 27,3 milliards : le meilleur juge de la campagne 1 (référence)
    "qwen3.6:35b-a3b",   # Qwen 3.6 MoE, 36 milliards (environ 3 actifs)
    "gemma4:31b",        # Gemma 4, 31,3 milliards (Google)
    "medgemma:27b",      # MedGemma 27B (Google, médical, version 1)
    "qwen3-vl:32b",      # Qwen3-VL dense, 33,4 milliards (à télécharger)
    "qwen3-vl:30b",      # Qwen3-VL MoE, 31,1 milliards, environ 3 actifs (à télécharger)
    "openbmb/minicpm-v4.7:35b-a3b-q4_K_M",           # MiniCPM-V 4.7 MoE, 35 milliards, 3 actifs (OpenBMB, à télécharger)
    "nemotron3:33b",                                  # Nemotron 3 Nano Omni MoE, 30 milliards, 3 actifs (NVIDIA, à télécharger)
    "hf.co/meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M", # Muse Glimmer 30B dense (Meta, GGUF officiel, à télécharger)
]

# --- Reproductibilité -------------------------------------------------------

TEMPERATURE = 0
SEED = 42

# Fenêtre de contexte demandée à Ollama, en tokens : les images, la consigne, la réflexion
# éventuelle et la réponse doivent y tenir. Sans réglage, Ollama peut prendre une fenêtre plus
# petite et couper le début du message. Mesuré à l'essai du 26/11 : une image de 512 px coûte
# environ 300 tokens à Qwen 3.6, mais environ 1 050 à Qwen3-VL (9 650 tokens lus pour les
# 9 images de cerveau_os), à quoi s'ajoutent jusqu'à 8 192 tokens de réflexion et de réponse.
NUM_CTX = 20480
NUM_CTX_BY_MODEL = {}

# Nombre maximal de tokens générés par réponse (explication + note : quelques centaines).
NUM_PREDICT = 2048

# Les modèles qui « réfléchissent » avant de répondre (capacité « thinking » dans Ollama) écrivent
# d'abord un raisonnement caché, compté dans le plafond : ils ont donc un plafond plus haut.
NUM_PREDICT_THINKING = 8192

# Plafond propre à un modèle, si besoin (prioritaire sur les deux valeurs ci-dessus).
NUM_PREDICT_BY_MODEL = {}

# --- Nouveaux essais après une erreur ---------------------------------------

# Deux pannes reviennent avec certains modèles :
#   - « réponse coupée après N tokens » : le modèle boucle, ou réfléchit trop longtemps ;
#   - « token repeat limit reached (status code: 500) » : Ollama arrête lui-même un modèle qui
#     répète le même token en boucle.
# Une réponse en erreur est retentée, jusqu'à MAX_ATTEMPTS essais au total. Le premier essai
# suit toujours le protocole (température 0, consigne seule). Les suivants ajoutent ce que décrit
# RETRY_STRATEGIES, dans l'ordre. Le numéro de l'essai réussi est écrit dans le CSV.
MAX_ATTEMPTS = 3
JSON_HINT = (
    'Answer only with a JSON object of the form {"assessment": "<3 to 5 sentences>", '
    '"score": <integer from 0 to 100>}.'
)
RETRY_STRATEGIES = [
    # 2e essai : même réglage, plus un rappel du format attendu, en message système.
    {"name": "json_hint", "system": JSON_HINT, "options": {}},
    # 3e essai : en plus, un peu d'aléa et une pénalité de répétition pour sortir de la boucle,
    # et pas de réflexion si le modèle le permet.
    {"name": "json_hint_sampling", "system": JSON_HINT, "think": False,
     "options": {"temperature": 0.7, "repeat_penalty": 1.3, "seed": SEED + 1}},
]

# Pause avant un nouvel essai après une erreur du serveur (Ollama relance parfois le modèle).
RETRY_PAUSE_S = 2

# --- Consignes --------------------------------------------------------------

# Chaque message commence par la description des images, écrite automatiquement à partir du banc
# d'essai (« Image 1: MRI, lower slice. ... Image 4: generated CT, brain window (0 to 80 HU),
# lower slice. ... »), puis vient la consigne ci-dessous. La même consigne sert donc à tous les
# affichages : seules les images et leur description changent.
#
# Toutes demandent d'abord une explication (ce qui est correct, puis chaque défaut avec le numéro
# d'image, la région et la gravité), puis une note sur 100 avec les mêmes repères. Le format de
# réponse impose l'explication AVANT la note : le modèle décrit ce qu'il voit avant de trancher.
#
# Règles : ne jamais mettre de métrique ni d'indice sur la vérité terrain dans une consigne, et ne
# jamais modifier une consigne déjà utilisée (en ajouter une nouvelle, _v2), sinon les anciennes
# notes ne correspondent plus au texte.
SCORE_SCALE = (
    "Then give a score from 0 to 100 for the generated CT: 100 = indistinguishable from a real CT; "
    "80 = minor defects only; 60 = noticeable defects; 40 = major defects; 20 or less = unusable."
)
ASSESSMENT_RULES = (
    "First write a short assessment (3 to 5 sentences): say what looks correct, then describe each "
    "defect you see, naming the image number, the region (skull, brain, ventricles, sinuses, soft "
    "tissue) and how severe it is. Even if the CT is good, say what keeps it from being perfect. "
)

PROMPTS = {
    # Jugement global, défauts subtils compris.
    "quality_v1": (
        "The generated CT was produced by an AI model from this MRI. Examine it carefully, as a "
        "radiologist would, comparing it with what a real head CT looks like and with the anatomy "
        "visible on the MRI. Look for subtle defects as well as obvious ones: blur or loss of fine "
        "detail, unrealistic noise or texture, checkerboard or stripe patterns, wrong densities (bone "
        "too dark, brain too bright or too dark, air not dark enough), missing, duplicated or "
        "distorted structures, and anatomy that does not match the MRI. "
        + ASSESSMENT_RULES + SCORE_SCALE
    ),
    # Cohérence avec l'IRM : chaque structure du CT est-elle là où l'IRM la montre ?
    "mri_consistency_v1": (
        "The generated CT was produced by an AI model from this MRI, and must describe exactly the "
        "same anatomy. Check, slice by slice, whether the generated CT is consistent with the MRI: "
        "skull and bone where the MRI shows them, with a realistic density and thickness; dark air in "
        "the sinuses, mastoid cells and airways wherever the MRI shows air; ventricles and other "
        "fluid spaces with the same size, shape and position as on the MRI; brain and soft tissue "
        "boundaries that follow the MRI. Also note any artifact. "
        + ASSESSMENT_RULES + SCORE_SCALE
    ),
    # Liste de contrôle région par région.
    "checklist_v1": (
        "The generated CT was produced by an AI model from this MRI. Check each region in turn: "
        "(1) skull: continuous cortical bone, realistic thickness and brightness; (2) brain: "
        "homogeneous soft-tissue density, plausible grey and white matter, sulci; (3) ventricles and "
        "cerebrospinal fluid: dark, with the right size and shape, matching the MRI; (4) sinuses and "
        "airways: dark air where the MRI shows it; (5) scalp and soft tissue; (6) artifacts: noise, "
        "stripes, checkerboard patterns, blur. "
        + ASSESSMENT_RULES + SCORE_SCALE
    ),
}

# Consigne de la phase 1 (comparaison des affichages). La phase 2 compare toutes les consignes
# sur l'affichage retenu.
PHASE1_PROMPT = "quality_v1"

# --- Fichiers ---------------------------------------------------------------

# Bancs d'essai produits par sct_generation/make_testbench.py :
# ../sct_generation/work/testbench_v2/<val|test>/<affichage>/testbench.csv
# WORK_DIR, TESTBENCH_NAME et RESULTS_NAME (variables d'environnement) ne servent qu'à
# `bash run_all.sh essai`, pour ranger un essai rapide à part.
WORK_DIR = Path(os.environ.get("WORK_DIR", SYNTHESIS_DIR / "sct_generation" / "work"))
TESTBENCH_DIR = WORK_DIR / os.environ.get("TESTBENCH_NAME", "testbench_v2")

RESULTS_DIR = SYNTHESIS_DIR / "results" / os.environ.get("RESULTS_NAME", "v2")
DEFAULT_RESULTS_CSV = RESULTS_DIR / "judgements.csv"

# Version exacte de chaque modèle utilisé (empreinte, taille, quantification, capacités), mise
# à jour à chaque benchmark : les tags changent parfois de contenu avec le temps.
MODELS_CSV = RESULTS_DIR / "ollama_models.csv"

# --- Analyse (analyze.py) -----------------------------------------------------

ANALYSIS_DIR = RESULTS_DIR / "analysis"

# Métrique de référence : la MAE moyenne des 3 coupes montrées, puisque c'est ce que le VLM voit
# (la MAE du volume entier et les doses sont aussi analysées, dans correlations.csv).
TARGET_METRIC = "mae_hu_slice"

# Métriques où « plus bas = meilleur ». On change le signe de leurs corrélations pour que,
# dans tous les tableaux, une valeur proche de +1 veuille dire « le VLM donne les meilleures
# notes aux meilleurs sCT », et une valeur proche de 0 « le VLM note au hasard ».
LOWER_IS_BETTER = {"mae_hu", "mae_hu_slice"} | {
    f"{metric}_{modality}"
    for metric in ("dose_diff", "ptv_d98", "ptv_d2", "body_dmean")
    for modality in ("photons", "protons")
}

# Mesure principale : la corrélation à anatomie égale (spearman_intra) : pour chaque patient, le
# VLM classe-t-il ses 5 sCT dans le bon ordre ? C'est elle qui sert à choisir l'affichage, la
# consigne et le modèle.
SELECTION_METRIC = "spearman_intra"

# Analyse par paires : deux sCT d'un même patient ne comptent que si leurs MAE (coupes montrées)
# diffèrent d'au moins PAIR_MIN_DIFF_HU. En dessous, la vérité terrain est surtout du bruit.
PAIR_MIN_DIFF_HU = 10

# AUROC : un sCT est « acceptable » si sa MAE sur les coupes montrées est sous ce seuil (en HU).
ACCEPTABLE_METRIC = "mae_hu_slice"
ACCEPTABLE_THRESHOLD = 100

# Intervalles de confiance à 95 % par bootstrap sur les patients : on tire des patients au hasard
# (avec remise) et on recalcule, BOOTSTRAP_SAMPLES fois.
BOOTSTRAP_SAMPLES = 1000

# Filtrage : part des sCT gardés quand on ne garde que les mieux notés.
KEEP_FRACTION = 0.5

# Hôpital dont les patients ont peut-être servi à entraîner Li, Fu et Spadea : l'analyse donne
# aussi les résultats sans lui.
SEEN_CENTER = "C"
