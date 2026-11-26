"""Ce que va faire `bash run_all.sh`, étape par étape : ce qui est déjà fait, ce qui reste, et la durée.

    uv run python plan.py                      # (c'est ce que lance « bash run_all.sh plan »)
    uv run python plan.py --models qwen3-vl:30b --max-patients 2

Rien n'est lancé. Les durées des VLM viennent des temps déjà mesurés dans results/v2/judgements.csv
quand il y en a, sinon d'une estimation (PRIOR_S, tirée de la campagne 1). Celles de la génération
des sCT sont des ordres de grandeur, sauf l'entraînement, estimé d'après training_log.csv.
"""

import argparse
import csv
import importlib.util
import json
import statistics
from collections import defaultdict

import config
from benchmark import already_done

# Les réglages de sct_generation/config.py, chargés sous un autre nom (les deux fichiers
# s'appellent config.py).
_spec = importlib.util.spec_from_file_location("sct_config", config.SYNTHESIS_DIR / "sct_generation" / "config.py")
sct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sct)

# Secondes par jugement (6 images, explication de 3 à 5 phrases), quand le modèle n'a encore
# rien jugé en campagne 2. Estimées d'après la campagne 1 : nombre de tokens générés (réflexion
# comprise) et vitesse de chaque modèle sur la RTX 5090. Les modèles MoE (environ 3 milliards de
# paramètres actifs) sont bien plus rapides que les modèles denses.
# Mesuré à l'essai du 26/11 : qwen3.6:35b-a3b environ 10 s, qwen3-vl:30b environ 7 s ; les
# autres en sont déduits (modèles denses environ 2 fois plus lents que les MoE à 3 milliards actifs).
PRIOR_S = {
    "qwen3.8:27b": 14,
    "qwen3-vl:32b": 20,
    "qwen3-vl:30b": 7,
    "qwen3.6:35b-a3b": 10,
    "gemma4:31b": 20,
    "medgemma:27b": 7,
    "openbmb/minicpm-v4.7:35b-a3b-q4_K_M": 9,
    "nemotron3:33b": 10,
    "hf.co/meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M": 16,
}
UNKNOWN_MODEL_S = 12
EXTRA_IMAGES_FACTOR = 0.07   # +7 % par image au-delà de 6 (cerveau_os : 9 images, +21 %)

# Ordres de grandeur pour la génération des sCT et le banc d'essai (secondes).
PREPROCESS_S = 5          # par patient
EPOCH_S = 20              # par époque, si aucun entraînement n'a encore été mesuré
PREDICT_S = 3             # par sCT du U-Net
PRETRAINED_S = 60         # par patient, pour Li, Fu et Spadea ensemble
TESTBENCH_S = 30          # par patient (5 sCT, métriques du volume et images)
DOSE_S = 180              # par patient (photons et protons), sur le processeur, en parallèle


def duration(seconds):
    minutes = round(seconds / 60)
    if minutes >= 60:
        return f"{minutes // 60} h {minutes % 60:02d}"
    return f"{minutes} min" if minutes else "moins d'1 min"


def read_rows(path):
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- Patients ------------------------------------------------------------------------

def assignments(max_patients):
    """{split: [patients]} et {patient: phase1} ; un découpage estimé si make_split.py n'a pas tourné."""
    rows = read_rows(sct.SPLIT_CSV)
    if rows is None:
        n = 180
        n_test = round(n * sct.TEST_FRACTION)
        return None, {"val": n - n_test, "test": n_test, "phase1": sct.PHASE1_PATIENTS}
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    if max_patients:
        for split, members in by_split.items():
            members.sort(key=lambda row: (-int(row["phase1"]), row["patient_id"]))
            by_split[split] = members[:max_patients]
    counts = {split: len(members) for split, members in by_split.items()}
    counts["phase1"] = sum(int(row["phase1"]) for row in by_split["val"])
    return {split: [row["patient_id"] for row in members] for split, members in by_split.items()}, counts


# --- Génération des sCT ----------------------------------------------------------------

def training_status():
    """(époques restantes, secondes par époque, détail par groupe)."""
    remaining, detail, durations = 0, [], []
    run_dir = sct.RUNS_DIR / sct.UNET_RUN
    for fold in range(sct.N_FOLDS):
        fold_dir = run_dir / f"fold_{fold}"
        log = read_rows(fold_dir / "training_log.csv") or []
        durations += [float(row["duration_s"]) for row in log if row.get("duration_s")]
        done_ckpt = all((fold_dir / "checkpoints" / f"epoch_{e:03d}.pt").exists() for e in sct.CHECKPOINT_EPOCHS)
        done = sct.EPOCHS if done_ckpt else (int(log[-1]["epoch"]) if log else 0)
        remaining += sct.EPOCHS - done
        detail.append(f"groupe {fold} : {done}/{sct.EPOCHS}")
    if not durations:
        # Entraînement de la campagne 1 (mêmes réglages, mêmes coupes par époque).
        old = read_rows(sct.RUNS_DIR / "unet_baseline" / "training_log.csv") or []
        durations = [float(row["duration_s"]) for row in old if row.get("duration_s")]
    per_epoch = statistics.median(durations) if durations else EPOCH_S
    return remaining, per_epoch, ", ".join(detail)


def pretrained_done(patient):
    directories = [sct.PRETRAINED_DIR / "all" / patient]
    if sct.PRETRAINED_DIR.is_dir():
        directories += [d / patient for d in sct.PRETRAINED_DIR.iterdir() if d.is_dir()]
    return any(all((d / f"{patient}_{m}.synct.nii.gz").exists() for m in sct.PRETRAINED_MODELS)
               for d in directories)


def sct_stages(patients, counts, dose):
    """Lignes (étape, état, durée en s) de la génération des sCT et du banc d'essai."""
    lines = []
    if patients is None:
        lines.append(("Découpage (make_split.py)", "à faire", 0))
        everyone = []
        n_all = counts["val"] + counts["test"]
    else:
        lines.append(("Découpage (make_split.py)", f"fait : {counts['val']} val (dont {counts['phase1']} en phase 1), "
                      f"{counts['test']} test", 0))
        everyone = patients["val"] + patients["test"]
        n_all = len(everyone)

    every_patient = [row["patient_id"] for row in (read_rows(sct.SPLIT_CSV) or [])]
    n_cache = len(every_patient) or 180
    todo = sum(not (sct.CACHE_DIR / p / "mask.npy").exists() for p in every_patient) if every_patient else n_cache
    lines.append(("Pré-traitement (preprocess.py)", f"{n_cache - todo}/{n_cache} patients", todo * PREPROCESS_S))

    remaining, per_epoch, detail = training_status()
    lines.append((f"Entraînement des {sct.N_FOLDS} U-Net (train.py)", f"{detail} ; {per_epoch:.0f} s par époque",
                  remaining * per_epoch * 1.05))

    n_unet = len(sct.CHECKPOINT_EPOCHS)
    unet_paths = [sct.RUNS_DIR / sct.UNET_RUN / "predictions" / f"epoch_{e:03d}" / p / "sct.nii.gz"
                  for e in sct.CHECKPOINT_EPOCHS for p in everyone]
    todo = sum(not path.exists() for path in unet_paths) if everyone else n_all * n_unet
    lines.append(("sCT du U-Net (predict.py)", f"{n_unet * n_all - todo}/{n_unet * n_all} sCT", todo * PREDICT_S))

    todo = sum(not pretrained_done(p) for p in everyone) if everyone else n_all
    lines.append(("sCT de Li, Fu, Spadea (pretrained.py)", f"{n_all - todo}/{n_all} patients", todo * PRETRAINED_S))

    for split in ("val", "test"):
        built = [d for d in sct.DISPLAYS if (sct.TESTBENCH_DIR / split / d / "testbench.csv").exists()]
        rows = read_rows(sct.TESTBENCH_DIR / split / built[0] / "testbench.csv") if built else []
        n_patients = counts[split]
        done = len({row["patient_id"] for row in rows}) if len(built) == len(sct.DISPLAYS) else 0
        lines.append((f"Banc d'essai {split} (make_testbench.py)",
                      f"{len(built)}/{len(sct.DISPLAYS)} affichages, {done}/{n_patients} patients",
                      max(0, n_patients - done) * TESTBENCH_S))

    if dose:
        for split in ("val", "test"):
            rows = read_rows(sct.TESTBENCH_DIR / split / "dose_metrics.csv") or []
            done = len({row["patient_id"] for row in rows})
            n_patients = counts[split]
            lines.append((f"Dose {split} (dose.py, en parallèle)", f"{min(done, n_patients)}/{n_patients} patients",
                          -max(0, n_patients - done) * DOSE_S))   # négatif : ne s'ajoute pas au total
    return lines


# --- VLM ------------------------------------------------------------------------------

def n_images(display):
    return 3 + 3 * len(sct.DISPLAYS[display])


def measured_latencies(results_csv):
    """Temps moyen (s) par (modèle, affichage), sur les jugements réussis."""
    sums = defaultdict(list)
    for row in read_rows(results_csv) or []:
        if not row["error"] and row.get("latency_s"):
            sums[(row["model"], row["display"])].append(float(row["latency_s"]))
    return {key: statistics.mean(values) for key, values in sums.items()}


def seconds_per_judgement(model, display, latencies):
    if (model, display) in latencies:
        return latencies[(model, display)]
    factor = 1 + EXTRA_IMAGES_FACTOR * (n_images(display) - 6)
    other = [(d, s) for (m, d), s in latencies.items() if m == model]
    if other:
        d, s = other[0]
        return s / (1 + EXTRA_IMAGES_FACTOR * (n_images(d) - 6)) * factor
    return PRIOR_S.get(model, UNKNOWN_MODEL_S) * factor


def testbench_items(split, display, patients, counts, phase1_only):
    """item_id du banc d'essai s'il existe, sinon ceux qu'il aura."""
    rows = read_rows(sct.TESTBENCH_DIR / split / display / "testbench.csv")
    if rows is not None:
        keep = set(patients[split]) if patients else None
        return [row["item_id"] for row in rows
                if (not phase1_only or row["phase1"] == "1") and (keep is None or row["patient_id"] in keep)]
    if patients is not None:
        members = patients[split]
        if phase1_only:
            members = [p for p in members if p in phase1_set()]
    else:
        members = [f"?{i}" for i in range(counts["phase1"] if phase1_only else counts[split])]
    tags = [g.replace("/", "-") for g in sct.GENERATORS]
    return [f"{p}_{tag}_{display}" for p in members for tag in tags]


def phase1_set():
    return {row["patient_id"] for row in (read_rows(sct.SPLIT_CSV) or []) if row["phase1"] == "1"}


def vlm_phase(title, jobs, models, done, latencies):
    """jobs : [(affichage, consigne, item_ids)]. Affiche la phase ; renvoie sa durée (s)."""
    total_s, total_todo, by_model = 0.0, 0, defaultdict(float)
    for display, prompt, items in jobs:
        for model in models:
            todo = sum((model, prompt, item) not in done for item in items)
            seconds = todo * seconds_per_judgement(model, display, latencies)
            by_model[model] += seconds
            total_s += seconds
            total_todo += todo
    n_items = sum(len(items) for _, _, items in jobs)
    status = (f"{total_todo} jugements à faire sur {n_items * len(models)}, environ {duration(total_s)}"
              if total_todo else "fait")
    print(f"\n{title}\n  {status}")
    for display, prompt, items in jobs:
        print(f"    affichage {display:<11} consigne {prompt:<19} {len(items):>4} sCT × {len(models)} modèles")
    if total_todo:
        print("    par modèle : " + " · ".join(f"{m} {duration(s)}" for m, s in by_model.items() if s))
    return total_s


def read_selection(name):
    path = config.ANALYSIS_DIR / name / "selection.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Afficher ce que va faire run_all.sh, avec une estimation de durée.")
    parser.add_argument("--models", nargs="+", default=config.MODELS)
    parser.add_argument("--display", help="affichage de la phase 2 et du test (par défaut : choisi en phase 1)")
    parser.add_argument("--prompt", help="consigne du test (par défaut : choisie en phase 2)")
    parser.add_argument("--test-models", default="all", choices=["all", "best"])
    parser.add_argument("--max-patients", type=int)
    parser.add_argument("--no-dose", action="store_true")
    args = parser.parse_args()

    patients, counts = assignments(args.max_patients)
    print(f"Données : {sct.SYNTHRAD_DIR}   ·   travail : {sct.WORK_DIR}   ·   résultats : {config.RESULTS_DIR}")
    if args.max_patients:
        print(f"Essai sur {args.max_patients} patients par partie.")

    print("\nGénération des sCT et banc d'essai")
    total_sct = 0.0
    for name, status, seconds in sct_stages(patients, counts, not args.no_dose):
        shown = duration(abs(seconds)) if seconds else "—"
        print(f"  {name:<42} {shown:>10}   {status}")
        total_sct += max(seconds, 0)

    done = already_done(config.DEFAULT_RESULTS_CSV)
    latencies = measured_latencies(config.DEFAULT_RESULTS_CSV)
    models = args.models

    phase1_jobs = [(d, config.PHASE1_PROMPT, testbench_items("val", d, patients, counts, True)) for d in sct.DISPLAYS]
    total_vlm = vlm_phase(f"Phase 1 : {len(sct.DISPLAYS)} affichages, consigne {config.PHASE1_PROMPT}, patients de la phase 1",
                          phase1_jobs, models, done, latencies)

    selection1, selection2 = read_selection("phase1"), read_selection("phase2")
    display = args.display or (selection1 or {}).get("display")
    note = "" if display else " (pas encore choisi : estimation avec « cerveau »)"
    display = display or "cerveau"
    phase2_jobs = [(display, p, testbench_items("val", display, patients, counts, False)) for p in config.PROMPTS]
    # Les jugements de la phase 1 sur cet affichage seront repris tels quels en phase 2.
    after_phase1 = done | {(m, config.PHASE1_PROMPT, item) for d, _, items in phase1_jobs if d == display
                           for item in items for m in models}
    total_vlm += vlm_phase(f"Phase 2 : affichage {display}{note}, {len(config.PROMPTS)} consignes, tous les patients de val "
                           "(les jugements de la phase 1 sont repris)", phase2_jobs, models, after_phase1, latencies)

    prompt = args.prompt or (selection2 or {}).get("prompt")
    note = "" if prompt else " (pas encore choisie)"
    prompt = prompt or config.PHASE1_PROMPT
    test_models = models
    if args.test_models == "best":
        test_models = [(selection2 or {}).get("model", models[0])]
    total_vlm += vlm_phase(f"Test final : affichage {display}, consigne {prompt}{note}, "
                           f"{'tous les modèles' if args.test_models == 'all' else 'le meilleur modèle'}, patients de test",
                           [(display, prompt, testbench_items("test", display, patients, counts, False))],
                           test_models, done, latencies)

    print(f"\nTotal : environ {duration(total_sct + total_vlm)} "
          f"({duration(total_sct)} de génération des sCT, {duration(total_vlm)} de VLM).")
    measured = sorted({m for m, _ in latencies})
    print("Temps des VLM : " + (f"mesurés pour {', '.join(measured)}, estimés d'après la campagne 1 pour les autres."
                                 if measured else "estimés d'après la campagne 1 (rien de mesuré en campagne 2).")
          + " Les nouveaux essais après une erreur ne sont pas comptés.")


if __name__ == "__main__":
    main()
