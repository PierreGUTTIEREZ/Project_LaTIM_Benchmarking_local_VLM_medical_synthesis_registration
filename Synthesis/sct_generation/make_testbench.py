"""Construit le banc d'essai de la campagne 2 : métriques de chaque sCT et images envoyées aux VLM.

    uv run python make_testbench.py --split val                      # les 4 affichages, patients de val
    uv run python make_testbench.py --split test --display cerveau   # un seul affichage
    uv run python make_testbench.py --split val --max-patients 2     # essai rapide

S'il est déjà à jour (mêmes patients, mêmes sCT, aucun sCT plus récent que les testbench.csv),
rien n'est refait ; --force le reconstruit quand même (les images déjà faites sont gardées).

Une ligne par sCT (et non plus par coupe). Pour chaque patient, le script prend les mêmes
coupes axiales (SLICE_POSITIONS) dans l'IRM et dans ses 5 sCT (GENERATORS), les recadre sur le
corps et les enregistre en PNG séparés, sans aucun texte :

    work/testbench_v2/renders/<patient>/mri_z075.png                        IRM
    work/testbench_v2/renders/<patient>/unet_cv-epoch_100__cerveau_z075.png  sCT, une vue

Pour chaque affichage (DISPLAYS dans config.py), il écrit work/testbench_v2/<split>/<affichage>/testbench.csv :

    item_id                 identifiant du sCT dans cet affichage
    image_paths             les images envoyées au VLM, dans l'ordre, séparées par « | »
                            (d'abord les 3 IRM, puis les 3 coupes du sCT pour chaque vue)
    image_labels            la description de chaque image, dans le même ordre, donnée au VLM
    split, phase1           partie (val ou test) et appartenance au sous-ensemble de la phase 1
    patient_id, center, fold
    generator               unet_cv/epoch_050, unet_cv/epoch_100, fedsynth/li, fedsynth/fu, fedsynth/spadea
    display                 l'affichage
    slice_indices           les coupes montrées (indices dans le volume, « 52+75+98 »)
    mae_hu, psnr_db, ssim   métriques sur le volume entier
    mae_hu_slice, psnr_db_slice, ssim_slice
                            moyenne des métriques des coupes montrées : ce que le VLM voit
    maybe_seen_in_training  1 si le générateur a peut-être été entraîné sur ce patient

Les métriques du volume entier (le calcul le plus long, surtout la SSIM 3D) sont gardées dans
work/testbench_v2/volume_metrics.csv, et celles de la campagne 1 sont réutilisées.

Le VLM ne verra que les PNG et leur description. Les métriques ne servent qu'à l'analyse.
"""

import argparse
import csv
import os

import numpy as np
import SimpleITK as sitk

import config
import metrics
import render
from data import read_assignments, trial_patients
from sct_paths import find_scts

VOLUME_COLUMNS = ["patient_id", "generator", "sct_mtime", "mae_hu", "psnr_db", "ssim"]
TESTBENCH_COLUMNS = [
    "item_id", "image_paths", "image_labels", "split", "phase1", "patient_id", "center", "fold",
    "generator", "display", "slice_indices",
    "mae_hu", "psnr_db", "ssim", "mae_hu_slice", "psnr_db_slice", "ssim_slice",
    "maybe_seen_in_training",
]


def center_of(patient_id):
    """'1BA001' -> 'A' (même règle que make_split.py)."""
    return patient_id[2] if len(patient_id) > 2 else "?"


def maybe_seen(generator, patient_id):
    """1 si le générateur a peut-être vu ce patient pendant son entraînement."""
    if generator.startswith("fedsynth/"):
        return int(center_of(patient_id) in config.PRETRAINED_SEEN_CENTERS)
    return 0  # U-Net : validation croisée, le patient n'était jamais dans son entraînement


# --- Lire les volumes -------------------------------------------------------------

def read_image(path):
    """Lit un volume et le met dans l'orientation standard LPS.

    Ainsi, une coupe axiale s'affiche comme en radiologie : avant du crâne en haut,
    côté droit du patient à gauche de l'image.
    """
    return sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")


def same_grid(image, reference):
    return (
        image.GetSize() == reference.GetSize()
        and np.allclose(image.GetSpacing(), reference.GetSpacing(), atol=1e-3)
        and np.allclose(image.GetOrigin(), reference.GetOrigin(), atol=1e-2)
        and np.allclose(image.GetDirection(), reference.GetDirection(), atol=1e-4)
    )


def read_on_grid(path, reference):
    """Lit un volume et renvoie son tableau (z, y, x) sur la grille du vrai CT.

    Normalement tous les sCT sont déjà sur cette grille (celle de l'IRM, qui est aussi celle
    du CT dans SynthRAD). Sinon, on rééchantillonne plutôt que de comparer des voxels qui ne
    se correspondent pas.
    """
    image = read_image(path)
    if not same_grid(image, reference):
        print(f"    {path.name} n'est pas sur la grille du CT : rééchantillonnage.")
        image = sitk.Resample(image, reference, sitk.Transform(), sitk.sitkLinear,
                              float(config.CT_MIN_HU), sitk.sitkFloat32)
    return sitk.GetArrayFromImage(image).astype(np.float32)


def choose_slices(mask):
    """Indices des coupes axiales à montrer, d'après SLICE_POSITIONS et l'étendue du corps."""
    body_slices = np.flatnonzero(mask.any(axis=(1, 2)))
    if body_slices.size == 0:
        return []
    first, last = body_slices[0], body_slices[-1]
    return [int(round(first + position * (last - first))) for position in config.SLICE_POSITIONS]


# --- Cache des métriques du volume entier -----------------------------------------

def read_volume_cache(path):
    """Cache de la campagne 2, complété par les caches de la campagne 1 (mêmes sCT Li, Fu, Spadea)."""
    cache = {}
    paths = sorted(config.LEGACY_TESTBENCH_DIR.glob("*/volume_metrics.csv")) if config.LEGACY_TESTBENCH_DIR.is_dir() else []
    for source in [*paths, path]:
        if source.exists():
            with open(source, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    cache[(row["patient_id"], row["generator"])] = {**row, "_from": str(source)}
    return cache


def append_volume_cache(path, row):
    is_new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VOLUME_COLUMNS, extrasaction="ignore")
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)


def volume_metrics(cache, cache_path, patient_id, generator, sct_path, sct, ct, mask):
    """Métriques du volume entier, lues dans le cache si le sCT n'a pas changé depuis."""
    mtime = str(round(os.path.getmtime(sct_path)))
    cached = cache.get((patient_id, generator))
    if cached and cached["sct_mtime"] == mtime:
        if cached["_from"] != str(cache_path):   # trouvé dans un cache de la campagne 1 : on le recopie
            append_volume_cache(cache_path, cached)
            cache[(patient_id, generator)] = {**cached, "_from": str(cache_path)}
        return {name: float(cached[name]) for name in ("mae_hu", "psnr_db", "ssim")}

    values = metrics.all_metrics(sct, ct, mask)
    row = {"patient_id": patient_id, "generator": generator, "sct_mtime": mtime, **values}
    append_volume_cache(cache_path, row)
    cache[(patient_id, generator)] = {**row, "_from": str(cache_path)}
    return values


# --- Rendu ----------------------------------------------------------------------------

def save_png(image, path):
    """Écrit le PNG seulement s'il n'existe pas déjà (les rendus sont partagés entre affichages)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
    return path


def process_patient(patient_id, scts, displays, cache, cache_path):
    """Métriques et images de tous les sCT d'un patient. Renvoie {affichage: [(générateur, chemins, libellés, métriques)]}."""
    patient_dir = config.SYNTHRAD_DIR / patient_id
    renders_dir = config.TESTBENCH_DIR / "renders" / patient_id
    ct_image = read_image(patient_dir / config.CT_FILE)
    ct = sitk.GetArrayFromImage(ct_image).astype(np.float32)
    mask = read_on_grid(patient_dir / config.MASK_FILE, ct_image) > 0.5

    spacing_x, spacing_y = ct_image.GetSpacing()[:2]
    if not np.isclose(spacing_x, spacing_y, rtol=0.01):
        print(f"    Attention : pixels non carrés ({spacing_x:.2f} × {spacing_y:.2f} mm), l'image sera déformée.")

    slices = choose_slices(mask)
    boxes = [render.body_box(mask[z], config.CROP_MARGIN) for z in slices]
    names = config.SLICE_NAMES

    # IRM d'entrée, sur la grille du CT, sans rien hors du corps (comme le sCT).
    source = read_on_grid(patient_dir / config.SOURCE_FILE, ct_image)
    source = np.where(mask, source, 0)
    source_scale = float(np.percentile(source[mask], 99.5)) or 1.0
    mri_paths, mri_labels = [], []
    for z, box, name in zip(slices, boxes, names):
        path = renders_dir / f"mri_z{z:03d}.png"
        if not path.exists():
            save_png(render.render_source(render.crop(source[z], box, fill=0), source_scale, config.IMAGE_SIZE), path)
        mri_paths.append(path)
        mri_labels.append(f"MRI, {name} slice")

    results = {display: [] for display in displays}
    for generator, sct_path in scts:
        sct = read_on_grid(sct_path, ct_image)
        volume = volume_metrics(cache, cache_path, patient_id, generator, sct_path, sct, ct, mask)
        per_slice = [metrics.all_metrics(sct[z], ct[z], mask[z], suffix="_slice") for z in slices]
        slice_metrics = {key: round(float(np.mean([m[key] for m in per_slice])), 4) for key in per_slice[0]}
        shown = {z: (np.where(mask[z], sct[z], config.CT_MIN_HU) if config.MASK_OUTSIDE_BODY else sct[z]) for z in slices}

        tag = generator.replace("/", "-")
        for display in displays:
            paths, labels = list(mri_paths), list(mri_labels)
            for view in config.DISPLAYS[display]:
                style = {"windows": view["windows"], "size": config.IMAGE_SIZE}
                for z, box, name in zip(slices, boxes, names):
                    path = renders_dir / f"{tag}__{view['name']}_z{z:03d}.png"
                    if not path.exists():
                        save_png(render.render_slice(render.crop(shown[z], box, fill=config.CT_MIN_HU), style), path)
                    paths.append(path)
                    labels.append(f"generated CT, {view['label']}, {name} slice")
            results[display].append((generator, paths, labels, {**volume, **slice_metrics}))
    return slices, results


def up_to_date(split, displays, patient_ids, found):
    """Vrai si les testbench.csv existent déjà pour exactement ces sCT, et sont plus récents qu'eux."""
    expected = {(p, generator) for p in patient_ids for generator, _ in found[p]}
    newest_sct = max(path.stat().st_mtime for p in patient_ids for _, path in found[p])
    for display in displays:
        path = config.TESTBENCH_DIR / split / display / "testbench.csv"
        if not path.exists() or path.stat().st_mtime < newest_sct:
            return False
        with open(path, newline="", encoding="utf-8") as f:
            if {(row["patient_id"], row["generator"]) for row in csv.DictReader(f)} != expected:
                return False
    return True


def write_testbench(path, rows):
    # D'abord dans un fichier temporaire : si le script est interrompu pendant l'écriture,
    # l'ancien testbench.csv reste intact.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TESTBENCH_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Métriques et images des sCT : construit les testbench.csv de la campagne 2.")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--display", nargs="+", choices=config.DISPLAYS, help="par défaut : tous les affichages")
    parser.add_argument("--max-patients", type=int, help="essai : seulement les N premiers patients (phase 1 d'abord)")
    parser.add_argument("--force", action="store_true", help="reconstruire même s'il est déjà à jour")
    args = parser.parse_args()

    if not config.SYNTHRAD_DIR.is_dir():
        raise SystemExit(f"Dossier introuvable : {config.SYNTHRAD_DIR} (voir SYNTHRAD_DIR dans config.py)")

    displays = args.display or list(config.DISPLAYS)
    assignments = {row["patient_id"]: row for row in read_assignments() if row["split"] == args.split}
    patient_ids = sorted(assignments)
    if args.max_patients:
        patient_ids = trial_patients(args.split, args.max_patients)
    found = find_scts(patient_ids)

    incomplete = [p for p in patient_ids if 0 < len(found[p]) < len(config.GENERATORS)]
    patient_ids = [p for p in patient_ids if len(found[p]) >= 2]
    if not patient_ids:
        raise SystemExit(f"Aucun sCT trouvé pour la partie '{args.split}' : lancer d'abord predict.py et pretrained.py.")
    if incomplete:
        print(f"Attention : {len(incomplete)} patient(s) n'ont pas leurs {len(config.GENERATORS)} sCT "
              f"(par exemple {incomplete[0]}) : relancer predict.py ou pretrained.py.")

    if not args.force and up_to_date(args.split, displays, patient_ids, found):
        print(f"Banc d'essai {args.split} déjà à jour ({len(patient_ids)} patients, {', '.join(displays)}) : "
              "rien à refaire (--force pour le reconstruire).")
        return

    cache_path = config.TESTBENCH_DIR / "volume_metrics.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = read_volume_cache(cache_path)

    print(f"{len(patient_ids)} patients ({args.split}), affichages : {', '.join(displays)}, "
          f"{len(config.SLICE_POSITIONS)} coupes par sCT.\n")

    rows = {display: [] for display in displays}
    for i, patient_id in enumerate(patient_ids, start=1):
        slices, results = process_patient(patient_id, found[patient_id], displays, cache, cache_path)
        assignment = assignments[patient_id]
        for display, entries in results.items():
            csv_dir = config.TESTBENCH_DIR / args.split / display
            for generator, paths, labels, values in entries:
                rows[display].append({
                    "item_id": f"{patient_id}_{generator.replace('/', '-')}_{display}",
                    "image_paths": "|".join(os.path.relpath(p, csv_dir).replace(os.sep, "/") for p in paths),
                    "image_labels": "|".join(labels),
                    "split": args.split,
                    "phase1": assignment["phase1"],
                    "patient_id": patient_id,
                    "center": center_of(patient_id),
                    "fold": assignment["fold"],
                    "generator": generator,
                    "display": display,
                    "slice_indices": "+".join(str(z) for z in slices),
                    **values,
                    "maybe_seen_in_training": maybe_seen(generator, patient_id),
                })
        print(f"[{i}/{len(patient_ids)}] {patient_id} : {len(found[patient_id])} sCT", flush=True)

    for display in displays:
        path = config.TESTBENCH_DIR / args.split / display / "testbench.csv"
        write_testbench(path, rows[display])
        print(f"{display:<11} : {len(rows[display])} sCT -> {path}")

    print("\nMAE moyenne du volume par générateur (HU) :")
    first = rows[displays[0]]
    for generator in config.GENERATORS:
        values = [r["mae_hu"] for r in first if r["generator"] == generator]
        if values:
            print(f"  {generator:<20} {np.mean(values):7.1f}   ({len(values)} patients)")


if __name__ == "__main__":
    main()
