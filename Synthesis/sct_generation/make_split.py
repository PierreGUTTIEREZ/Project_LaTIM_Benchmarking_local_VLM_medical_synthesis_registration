"""Découpage des patients SynthRAD2023 pour la campagne 2, enregistré dans un CSV.

Dans SynthRAD2023, chaque patient a son propre dossier, par exemple :

    brain/1BA001/mr.nii.gz
                 ct.nii.gz
                 mask.nii.gz

Le nom du dossier code la tâche (1 = IRM -> CT), la région (B = brain), le centre
hospitalier (A, B ou C) et le numéro du patient.

Chaque patient reçoit :

  - un groupe de validation croisée (fold, de 0 à N_FOLDS - 1) : le U-Net du groupe k est
    entraîné sur les autres groupes et ne génère que les sCT du groupe k ;
  - une partie pour l'évaluation des VLM (split) : « val » sert à tous les choix (affichage,
    consigne, modèle), « test » ne sert qu'une fois, à la fin (TEST_FRACTION des patients). Le
    test ne prend que des patients jamais jugés par un VLM en campagne 1 (PREVIOUS_SPLIT_CSV) ;
  - phase1 = 1 pour les PHASE1_PATIENTS patients de val qui servent à comparer les affichages.

Tout est équilibré par hôpital : chaque centre est réparti dans les mêmes proportions entre
les groupes, entre val et test, et dans la phase 1. Les trois découpages sont croisés : chaque
groupe contient des patients de val et de test.

    uv run python make_split.py

Le CSV produit (SPLIT_CSV dans config.py) ressemble à :

    patient_id,center,fold,split,phase1
    1BA001,A,3,val,1
    1BA005,A,0,test,0
    ...

Ce fichier est versionné avec git pour que toute l'équipe utilise le même découpage.
Il n'est jamais réécrit : le supprimer à la main pour en refaire un.
"""

import argparse
import csv
import random
from collections import defaultdict

import config


def find_patients(data_dir):
    """Renvoie les identifiants des patients, c'est-à-dire les sous-dossiers qui contiennent un CT."""
    return [folder.name for folder in sorted(data_dir.iterdir())
            if folder.is_dir() and (folder / config.CT_FILE).exists()]


def center_of(patient_id):
    """'1BA001' -> 'A'. Le centre est la troisième lettre de l'identifiant."""
    return patient_id[2] if len(patient_id) > 2 else "?"


def judged_before():
    """Patients déjà jugés par des VLM en campagne 1 (parties val et test de l'ancien découpage)."""
    if not config.PREVIOUS_SPLIT_CSV.exists():
        return set()
    with open(config.PREVIOUS_SPLIT_CSV, newline="", encoding="utf-8") as f:
        return {row["patient_id"] for row in csv.DictReader(f) if row["split"] in config.PREVIOUSLY_JUDGED_PARTS}


def assign(patients, n_folds, test_fraction, n_phase1, seed, not_in_test=frozenset()):
    """Renvoie {patient_id: {"fold", "split", "phase1"}}, équilibré par centre.

    Dans chaque centre, les patients sont mélangés puis distribués en tournant sur les groupes ;
    à l'intérieur de chaque groupe, la même part va en test, prise parmi les patients qui ne sont
    pas dans `not_in_test` (s'il n'y en a pas assez, on complète avec les autres). La phase 1
    prend, dans chaque centre, la même part des patients de val.
    """
    by_center = defaultdict(list)
    for patient in patients:
        by_center[center_of(patient)].append(patient)

    rng = random.Random(seed)
    assignment = {}
    for center in sorted(by_center):
        group = sorted(by_center[center])
        rng.shuffle(group)
        by_fold = defaultdict(list)
        for i, patient in enumerate(group):
            by_fold[i % n_folds].append(patient)
        for fold, members in by_fold.items():
            n_test = round(len(members) * test_fraction)
            # Ordre de préférence pour le test : d'abord les patients jamais jugés (ordre du tirage).
            preferred = [p for p in members if p not in not_in_test] + [p for p in members if p in not_in_test]
            test = set(preferred[:n_test])
            for patient in members:
                assignment[patient] = {"fold": fold, "split": "test" if patient in test else "val", "phase1": 0}

    # Phase 1 : dans chaque centre, la même part des patients de val, tirés au hasard.
    val = [p for p in patients if assignment[p]["split"] == "val"]
    share = min(1.0, n_phase1 / len(val)) if val else 0.0
    for center in sorted(by_center):
        members = sorted(p for p in val if center_of(p) == center)
        rng.shuffle(members)
        for patient in members[:round(len(members) * share)]:
            assignment[patient]["phase1"] = 1
    return assignment


def main():
    parser = argparse.ArgumentParser(description="Découpage de SynthRAD2023 : validation croisée, val / test, phase 1.")
    parser.add_argument("--folds", type=int, default=config.N_FOLDS)
    parser.add_argument("--test", type=float, default=config.TEST_FRACTION, help="part des patients en test")
    parser.add_argument("--phase1", type=int, default=config.PHASE1_PATIENTS, help="patients de val pour la phase 1")
    args = parser.parse_args()

    data_dir = config.SYNTHRAD_DIR
    output = config.SPLIT_CSV
    if output.exists():
        # On ne réécrit pas un découpage existant : les résultats déjà obtenus deviendraient
        # incomparables avec les nouveaux.
        print(f"{output.name} existe déjà : on le garde (le supprimer à la main pour refaire le découpage).")
        return
    if not data_dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {data_dir} (voir SYNTHRAD_DIR dans config.py)")

    patients = find_patients(data_dir)
    if not patients:
        raise SystemExit(f"Aucun dossier patient contenant {config.CT_FILE} dans {data_dir}")

    previous = judged_before() & set(patients)
    assignment = assign(patients, args.folds, args.test, args.phase1, config.SEED, previous)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "center", "fold", "split", "phase1"])
        for patient in patients:
            a = assignment[patient]
            writer.writerow([patient, center_of(patient), a["fold"], a["split"], a["phase1"]])

    print(f"{len(patients)} patients découpés, enregistré dans {output}")
    centers = sorted({center_of(p) for p in patients})
    for split in ("val", "test"):
        members = [p for p in patients if assignment[p]["split"] == split]
        detail = ", ".join(f"{c} {sum(center_of(p) == c for p in members)}" for c in centers)
        print(f"  {split:<5} : {len(members):3d} patients ({detail})")
    reused = sum(assignment[p]["split"] == "test" for p in previous)
    if previous:
        print(f"  {len(previous)} patients déjà jugés en campagne 1 : {reused} en test (0 attendu), "
              f"{len(previous) - reused} en val")
    phase1 = [p for p in patients if assignment[p]["phase1"]]
    print(f"  phase 1 : {len(phase1)} patients de val "
          f"({', '.join(f'{c} {sum(center_of(p) == c for p in phase1)}' for c in centers)})")
    for fold in range(args.folds):
        members = [p for p in patients if assignment[p]["fold"] == fold]
        n_test = sum(assignment[p]["split"] == "test" for p in members)
        print(f"  groupe {fold} : {len(members):3d} patients, dont {n_test} de test")


if __name__ == "__main__":
    main()
