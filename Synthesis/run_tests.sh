#!/usr/bin/env bash
# Lance toute la campagne de mise au point du juge sur val : chaque rendu avec chacun des
# prompts qui vont avec, pour tous les VLM de MODELS (pipeline/config.py), puis le classement.
#
# Par défaut : une image par sCT, l'IRM en haut et le sCT en bas aux 3 hauteurs, avec les
# 3 couleurs du sCT (mri3_gray, mri3_brain, mri3_rgb3) et les 5 consignes mri3_* de config.py.
#
#   bash run_tests.sh plan     # affiche seulement ce qui va tourner et la durée estimée
#   bash run_tests.sh          # affiche le plan, attend 30 s (Ctrl+C pour annuler), puis lance
#
# Réglages facultatifs, à écrire devant la commande :
#   STYLES="mri3_gray"         choisir les rendus (défaut : mri3_gray mri3_brain mri3_rgb3 ;
#                              autres : gray brain rgb3 sct3 mri_sct, voir sct_generation/config.py)
#   MODELS="medgemma:latest"   limiter les VLM (défaut : MODELS de pipeline/config.py)
#   MAX_PATIENTS=1             essai rapide sur un patient
#
# Ordre : gris d'abord (la référence), puis fenêtre cerveau, puis couleur (déjà connue pour
# pénaliser MedGemma 1) : les premiers résultats servent même si on arrête en route.
# Les jugements déjà faits sont sautés : après une coupure ou un Ctrl+C, relancer la même
# commande reprend où on en était. Les modèles de MODELS pas encore installés sont téléchargés.
#
# Le test n'est jamais lancé ici : on choisit la configuration sur val (compare.py), puis on lance
# le test une seule fois, par exemple : PROMPTS="neutral_v1" bash run_all.sh test gray
#
# À lancer sur la station, depuis le dossier Synthesis/, dans tmux. Long (plus d'une journée
# selon les modèles) et le GPU est partagé : prévenir les autres groupes.

set -euo pipefail

SYNTHESIS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
read -r -a STYLE_LIST <<< "${STYLES:-mri3_gray mri3_brain mri3_rgb3}"
MODEL_ARGS=()
if [[ -n "${MODELS:-}" ]]; then
    read -r -a MODEL_LIST <<< "$MODELS"
    MODEL_ARGS=(--models "${MODEL_LIST[@]}")
fi

cd "$SYNTHESIS_DIR/pipeline"
uv run python plan.py --split val --styles "${STYLE_LIST[@]}" "${MODEL_ARGS[@]}"

if [[ "${1:-}" == "plan" ]]; then
    exit 0
fi
echo
echo "Lancement dans 30 s (Ctrl+C pour annuler)..."
sleep 30

ALL_PROMPTS=$(uv run python -c "import config; print(' '.join(config.PROMPTS))")
cd "$SYNTHESIS_DIR"
# run_all.sh saute, pour chaque rendu, les prompts qui ne vont pas avec lui.
PULL=1 PROMPTS="$ALL_PROMPTS" bash run_all.sh val "${STYLE_LIST[@]}"

cd "$SYNTHESIS_DIR/pipeline"
uv run python compare.py --split val
echo
echo "Classement de toutes les configurations : results/analysis/configurations_val.csv"
