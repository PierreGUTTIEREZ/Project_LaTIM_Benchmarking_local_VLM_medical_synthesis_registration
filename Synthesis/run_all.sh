#!/usr/bin/env bash
# Campagne 2, de bout en bout : sCT en validation croisée, banc d'essai, notes des VLM, analyse, test.
#
#   bash run_all.sh plan      ce qui va tourner, ce qui est déjà fait, durée estimée (ne lance rien)
#   bash run_all.sh essai     essai rapide de toute la chaîne (2 époques, 2 patients par partie, 1 VLM),
#                             rangé à part : à faire avant le vrai lancement (environ 40 min)
#   bash run_all.sh           toute la campagne (environ 3 jours) ; relancer la même commande reprend
#                             là où on s'était arrêté, rien n'est refait
#
# Une seule étape (celles d'avant doivent être faites) :
#   bash run_all.sh sct       découpage, pré-traitement, 5 U-Net, sCT (U-Net 50 et 100 époques, Li, Fu,
#                             Spadea), banc d'essai val et test dans les 4 affichages
#   bash run_all.sh dose      métriques de dose (gamma, DVH), val puis test, au premier plan
#   bash run_all.sh phase1    4 affichages × 1 consigne × 9 VLM, patients de la phase 1 (environ 40)
#                             -> choisit l'affichage (results/v2/analysis/phase1/selection.json)
#   bash run_all.sh phase2    3 consignes × 9 VLM sur l'affichage choisi, 120 patients de val
#                             -> choisit le modèle et la consigne (analysis/phase2/selection.json)
#   bash run_all.sh test      la consigne et l'affichage choisis, 60 patients de test, une seule fois
#   bash run_all.sh analyse   refait toutes les analyses (par ex. quand les doses sont finies)
#
# Réglages facultatifs, à écrire devant la commande :
#   MODELS="qwen3.6:35b-a3b gemma4:31b"   limiter les VLM (défaut : MODELS de pipeline/config.py)
#   AFFICHAGE=cerveau                  imposer l'affichage de la phase 2 et du test
#   CONSIGNE=quality_v1                imposer la consigne du test
#   TEST_MODELS=best                   tester seulement le modèle choisi (défaut : all, tous les modèles
#                                      avec la consigne choisie ; c'est la configuration choisie qui compte)
#   MAX_PATIENTS=2                     limiter le nombre de patients par partie
#   DOSE=0                             ne pas calculer les doses (défaut : 1). Avec « bash run_all.sh »,
#                                      elles tournent en arrière-plan sur le processeur pendant les VLM
#                                      (journal : sct_generation/work/logs/dose.log ; un Ctrl+C ne les
#                                      arrête pas, « pkill -f dose.py » si besoin)
#   PULL=1                             télécharger les VLM pas encore installés
#
# À lancer sur la station, depuis le dossier Synthesis/, dans tmux :
#   tmux new -s campagne2
#   bash run_all.sh 2>&1 | tee -a campagne2.log
# GPU partagé : on ne décharge jamais le modèle de quelqu'un d'autre ; vérifier avant avec nvidia-smi.

set -euo pipefail

MODE=${1:-all}
case "$MODE" in
    all|plan|essai|sct|dose|phase1|phase2|test|analyse) ;;
    *) echo "Usage : bash run_all.sh [plan|essai|sct|dose|phase1|phase2|test|analyse]   (sans argument : tout)"; exit 1 ;;
esac

if [[ "$MODE" == "essai" ]]; then
    # Tout est rangé à part (U-Net unet_essai, banc d'essai testbench_essai, résultats results/v2_essai) ;
    # le pré-traitement et les sCT de Li, Fu et Spadea, eux, sont partagés avec la vraie campagne.
    export EPOCHS=${EPOCHS:-2} UNET_RUN=unet_essai TESTBENCH_NAME=testbench_essai RESULTS_NAME=v2_essai
    MAX_PATIENTS=${MAX_PATIENTS:-2}
    MODELS=${MODELS:-qwen3.6:35b-a3b}
fi

SYNTHESIS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCT="$SYNTHESIS_DIR/sct_generation"
PIPE="$SYNTHESIS_DIR/pipeline"
WORK=${WORK_DIR:-$SCT/work}
TB="$WORK/${TESTBENCH_NAME:-testbench_v2}"
RESULTS="$SYNTHESIS_DIR/results/${RESULTS_NAME:-v2}"
ANALYSIS="$RESULTS/analysis"
LOGS="$WORK/logs"
DOSE=${DOSE:-1}
TEST_MODELS=${TEST_MODELS:-all}

LIMIT=()
[[ -n "${MAX_PATIENTS:-}" ]] && LIMIT=(--max-patients "$MAX_PATIENTS")
VLMS=()
if [[ -n "${MODELS:-}" ]]; then
    read -r -a VLMS <<< "$MODELS"
    VLMS=(--models "${VLMS[@]}")
fi
PULL_ARG=()
[[ "${PULL:-0}" == "1" ]] && PULL_ARG=(--pull)

step() { echo; echo "=== $(date '+%a %H:%M:%S')  $*"; }
json_get() {  # json_get fichier clé
    python3 -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8'))[sys.argv[2]])" "$1" "$2"
}

# --- Plan -------------------------------------------------------------------------------

if [[ "$MODE" == "plan" ]]; then
    cd "$PIPE"
    args=(--test-models "$TEST_MODELS")
    [[ -n "${AFFICHAGE:-}" ]] && args+=(--display "$AFFICHAGE")
    [[ -n "${CONSIGNE:-}" ]] && args+=(--prompt "$CONSIGNE")
    [[ "$DOSE" == "0" ]] && args+=(--no-dose)
    exec uv run python plan.py "${args[@]}" "${VLMS[@]}" "${LIMIT[@]}"
fi

cd "$SCT"
DISPLAYS=$(uv run python -c "import config; print(' '.join(config.DISPLAYS))")
PHASE1_PROMPT=$(cd "$PIPE" && uv run python -c "import config; print(config.PHASE1_PROMPT)")

echo "Étape : $MODE · VLM : ${MODELS:-tous ceux de pipeline/config.py} · patients : ${MAX_PATIENTS:-tous} · dose : $DOSE"
echo "Banc d'essai : $TB"
echo "Résultats    : $RESULTS"
if command -v nvidia-smi > /dev/null; then
    echo "GPU : $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader) utilisés (partagé : vérifier que personne n'en a besoin)."
fi

# --- Étapes -----------------------------------------------------------------------------

run_sct() {
    cd "$SCT"
    step "sCT 1/6  Découpage : groupes de validation croisée, val / test, phase 1 (make_split.py)"
    uv run python make_split.py
    step "sCT 2/6  Pré-traitement des 180 patients (preprocess.py)"
    uv run python preprocess.py
    step "sCT 3/6  Entraînement des 5 U-Net, ${EPOCHS:-100} époques chacun (train.py)"
    uv run python train.py --all
    step "sCT 4/6  sCT du U-Net, chaque patient par le U-Net qui ne l'a pas vu (predict.py)"
    uv run python predict.py "${LIMIT[@]}"
    step "sCT 5/6  sCT de Li, Fu et Spadea (pretrained.py)"
    # Un échec ici n'arrête pas la chaîne : le banc d'essai prévient s'il manque des sCT.
    uv run python pretrained.py "${LIMIT[@]}" \
        || echo "Attention : pretrained.py a signalé des échecs (voir plus haut). On continue."
    step "sCT 6/6  Banc d'essai : métriques et images, val et test, 4 affichages (make_testbench.py)"
    uv run python make_testbench.py --split val "${LIMIT[@]}"
    uv run python make_testbench.py --split test "${LIMIT[@]}"
}

run_dose() {
    cd "$SCT"
    for split in val test; do
        step "Dose  $split : gamma et DVH en photons et en protons (dose.py)"
        uv run python dose.py --split "$split" "${LIMIT[@]}"
    done
}

DOSE_PID=""
start_dose() {
    [[ "$DOSE" == "1" ]] || return 0
    mkdir -p "$LOGS"
    step "Dose : gamma et DVH, val puis test, en arrière-plan sur le processeur (dose.py)"
    echo "Journal : $LOGS/dose.log  (suivre avec : tail -f $LOGS/dose.log)"
    # Le verrou empêche de lancer deux dose.py en même temps (par ex. après une relance) :
    # celui qui tourne déjà continue, et on l'attendra avant l'analyse finale.
    (
        flock -n 9 || { echo "dose.py tourne déjà (lancé avant) : on ne le relance pas."; exit 0; }
        cd "$SCT"
        for split in val test; do
            uv run python dose.py --split "$split" "${LIMIT[@]}" || echo "dose.py ($split) : des patients en échec."
        done
    ) 9> "$LOGS/dose.lock" >> "$LOGS/dose.log" 2>&1 &
    DOSE_PID=$!
}

wait_dose() {
    [[ "$DOSE" == "1" && -e "$LOGS/dose.lock" ]] || return 0
    step "Attente de la fin des calculs de dose (voir $LOGS/dose.log)"
    [[ -n "$DOSE_PID" ]] && { wait "$DOSE_PID" || true; }
    flock "$LOGS/dose.lock" true   # attend aussi un dose.py lancé par une exécution précédente
    tail -n 3 "$LOGS/dose.log" || true
}

analyse_phase1() {
    cd "$PIPE"
    local testbenches=()
    for display in $DISPLAYS; do testbenches+=("$TB/val/$display/testbench.csv"); done
    uv run python analyze.py --testbench "${testbenches[@]}" --phase1 --prompts "$PHASE1_PROMPT" \
        --select display --outdir "$ANALYSIS/phase1"
}

run_phase1() {
    cd "$PIPE"
    step "VLM  Versions des modèles Ollama (results/.../ollama_models.csv)"
    uv run python vlm_manager.py info || echo "Attention : impossible de lire les versions des modèles. On continue."
    local testbenches=()
    for display in $DISPLAYS; do testbenches+=("$TB/val/$display/testbench.csv"); done
    step "Phase 1  $DISPLAYS · consigne $PHASE1_PROMPT · patients de la phase 1 (benchmark.py)"
    uv run python benchmark.py --testbench "${testbenches[@]}" --phase1 --prompts "$PHASE1_PROMPT" \
        "${VLMS[@]}" "${LIMIT[@]}" "${PULL_ARG[@]}"
    step "Phase 1  Analyse et choix de l'affichage (analyze.py)"
    analyse_phase1
}

chosen_display() {
    if [[ -n "${AFFICHAGE:-}" ]]; then
        echo "$AFFICHAGE"
    elif [[ -f "$ANALYSIS/phase1/selection.json" ]]; then
        json_get "$ANALYSIS/phase1/selection.json" display
    else
        echo "Pas d'affichage choisi : lancer d'abord la phase 1, ou préciser AFFICHAGE=..." >&2
        exit 1
    fi
}

chosen_prompt() {
    if [[ -n "${CONSIGNE:-}" ]]; then
        echo "$CONSIGNE"
    elif [[ -f "$ANALYSIS/phase2/selection.json" ]]; then
        json_get "$ANALYSIS/phase2/selection.json" prompt
    else
        echo "Pas de consigne choisie : lancer d'abord la phase 2, ou préciser CONSIGNE=..." >&2
        exit 1
    fi
}

analyse_phase2() {
    cd "$PIPE"
    local display
    display=$(chosen_display)
    uv run python analyze.py --testbench "$TB/val/$display/testbench.csv" --select config --outdir "$ANALYSIS/phase2"
}

run_phase2() {
    cd "$PIPE"
    local display prompts
    display=$(chosen_display)
    prompts=$(uv run python -c "import config; print(' '.join(config.PROMPTS))")
    step "Phase 2  affichage $display · consignes $prompts · tous les patients de val (benchmark.py)"
    # Les jugements de la phase 1 (même affichage, même consigne) sont repris tels quels.
    uv run python benchmark.py --testbench "$TB/val/$display/testbench.csv" --prompts $prompts \
        "${VLMS[@]}" "${LIMIT[@]}" "${PULL_ARG[@]}"
    step "Phase 2  Analyse et choix du modèle et de la consigne (analyze.py)"
    analyse_phase2
}

analyse_test() {
    cd "$PIPE"
    local display prompt selected=()
    display=$(chosen_display)
    prompt=$(chosen_prompt)
    [[ -f "$ANALYSIS/phase2/selection.json" ]] && selected=(--selected "$ANALYSIS/phase2/selection.json")
    uv run python analyze.py --testbench "$TB/test/$display/testbench.csv" --prompts "$prompt" \
        --baseline-from "$TB/val/$display/testbench.csv" "${selected[@]}" --outdir "$ANALYSIS/test"
}

run_test() {
    cd "$PIPE"
    local display prompt models=("${VLMS[@]}")
    display=$(chosen_display)
    prompt=$(chosen_prompt)
    if [[ "$TEST_MODELS" == "best" ]]; then
        models=(--models "$(json_get "$ANALYSIS/phase2/selection.json" model)")
    fi
    step "Test  affichage $display · consigne $prompt · patients de test (benchmark.py)"
    uv run python benchmark.py --testbench "$TB/test/$display/testbench.csv" --prompts "$prompt" \
        "${models[@]}" "${LIMIT[@]}" "${PULL_ARG[@]}"
    step "Test  Analyse (analyze.py)"
    analyse_test
}

analyse_all() {
    step "Analyses finales, avec les doses (analyze.py)"
    analyse_phase1
    analyse_phase2
    if [[ -f "$TB/test/$(chosen_display)/testbench.csv" ]]; then analyse_test; fi
    step "Terminé. Tableaux dans $ANALYSIS/ (phase1, phase2, test : leaderboard.csv d'abord)"
}

case "$MODE" in
    sct)     run_sct ;;
    dose)    run_dose ;;
    phase1)  run_phase1 ;;
    phase2)  run_phase2 ;;
    test)    run_test ;;
    analyse) wait_dose; analyse_all ;;
    all|essai)
        run_sct
        start_dose
        run_phase1
        run_phase2
        run_test
        wait_dose
        analyse_all
        ;;
esac
