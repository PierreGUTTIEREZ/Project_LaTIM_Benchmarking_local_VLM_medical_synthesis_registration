"""Où sont rangés les sCT de chaque générateur, et lesquels existent déjà.

    work/runs/unet_cv/predictions/epoch_050/<patient>/sct.nii.gz     U-Net (validation croisée)
    work/pretrained/all/<patient>/<patient>_li.synct.nii.gz           Li, Fu, Spadea

Les sCT Li, Fu et Spadea de la campagne 1 étaient rangés par partie de l'ancien découpage
(work/pretrained/val/<patient>/...) : ils sont retrouvés là aussi et réutilisés, sans recalcul.
"""

import config


def unet_prediction_path(epoch, patient_id):
    return config.RUNS_DIR / config.UNET_RUN / "predictions" / f"epoch_{epoch:03d}" / patient_id / "sct.nii.gz"


def pretrained_file(directory, patient_id, model):
    return directory / f"{patient_id}_{model}.synct.nii.gz"


def pretrained_dir(patient_id):
    """Dossier des sCT Li, Fu et Spadea du patient : celui où ils existent déjà tous, sinon work/pretrained/all/."""
    candidates = [config.PRETRAINED_DIR / "all" / patient_id]
    if config.PRETRAINED_DIR.is_dir():
        candidates += sorted(path / patient_id for path in config.PRETRAINED_DIR.iterdir()
                             if path.is_dir() and path.name != "all")
    for directory in candidates:
        if all(pretrained_file(directory, patient_id, model).exists() for model in config.PRETRAINED_MODELS):
            return directory
    return candidates[0]


def find_scts(patient_ids):
    """{patient_id: [(générateur, chemin du sCT), ...]} pour les sCT des GENERATORS déjà produits."""
    found = {}
    for patient_id in patient_ids:
        scts = []
        for epoch in config.CHECKPOINT_EPOCHS:
            path = unet_prediction_path(epoch, patient_id)
            if path.exists():
                scts.append((f"{config.UNET_RUN}/epoch_{epoch:03d}", path))
        directory = pretrained_dir(patient_id)
        for model in config.PRETRAINED_MODELS:
            path = pretrained_file(directory, patient_id, model)
            if path.exists():
                scts.append((f"fedsynth/{model}", path))
        found[patient_id] = scts
    return found
