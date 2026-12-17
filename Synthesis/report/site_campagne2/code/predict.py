"""Génère les sCT du U-Net : chaque patient est prédit par le U-Net de son groupe, qui ne l'a jamais vu.

    uv run python predict.py                       # tous les patients, époques de CHECKPOINT_EPOCHS
    uv run python predict.py --max-patients 2      # essai rapide

Les sCT sont écrits en HU, au format NIfTI, avec la même géométrie (origine, espacement,
orientation) que l'IRM d'origine :

    work/runs/unet_cv/predictions/epoch_050/1BA001/sct.nii.gz

Les sCT déjà générés sont sautés : on peut relancer le script sans risque.
"""

import argparse

import numpy as np
import SimpleITK as sitk
import torch

import config
from data import load_patient, read_folds, to_hu, trial_patients
from model import load_checkpoint, predict_volume
from sct_paths import unet_prediction_path
from train import checkpoint_path


def save_sct(sct_hu, patient_id, output_path):
    """Enregistre le sCT en reprenant la géométrie de l'image source du patient."""
    reference = sitk.ReadImage(str(config.SYNTHRAD_DIR / patient_id / config.SOURCE_FILE))
    image = sitk.GetImageFromArray(np.round(sct_hu).astype(np.int16))
    image.CopyInformation(reference)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name("sct.tmp.nii.gz")
    sitk.WriteImage(image, str(temporary))
    temporary.replace(output_path)


def main():
    parser = argparse.ArgumentParser(description="Générer les sCT du U-Net (validation croisée).")
    parser.add_argument("--max-patients", type=int,
                        help="essai : seulement les N premiers patients de val et de test (voir data.trial_patients)")
    args = parser.parse_args()

    if not config.SYNTHRAD_DIR.is_dir():
        raise SystemExit(f"Dossier introuvable : {config.SYNTHRAD_DIR} (voir SYNTHRAD_DIR dans config.py)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = read_folds()
    if args.max_patients:
        keep = set(trial_patients("all", args.max_patients))
        folds = {p: k for p, k in folds.items() if p in keep}
    missing = []
    for fold in sorted(set(folds.values())):
        patients = sorted(p for p, k in folds.items() if k == fold)
        for epoch in config.CHECKPOINT_EPOCHS:
            todo = [p for p in patients if not unet_prediction_path(epoch, p).exists()]
            if not todo:
                print(f"Groupe {fold}, époque {epoch} : déjà fait ({len(patients)} patients).")
                continue
            checkpoint = checkpoint_path(fold, epoch)
            if not checkpoint.exists():
                missing.append(checkpoint)
                continue
            model = load_checkpoint(checkpoint, device)
            print(f"Groupe {fold}, époque {epoch} : {len(todo)} patients", flush=True)
            for patient_id in todo:
                sct = predict_volume(model, load_patient(patient_id)["source"], device)
                save_sct(to_hu(sct), patient_id, unet_prediction_path(epoch, patient_id))

    if missing:
        raise SystemExit("Checkpoints absents (lancer d'abord train.py --all) :\n  " + "\n  ".join(map(str, missing)))
    print(f"sCT du U-Net dans {config.RUNS_DIR / config.UNET_RUN / 'predictions'}")


if __name__ == "__main__":
    main()
