"""Entraîne les U-Net IRM -> CT de la validation croisée (un par groupe de patients).

    uv run python train.py --all          # les N_FOLDS U-Net, l'un après l'autre (déjà faits : sautés)
    uv run python train.py --fold 2       # seulement le U-Net du groupe 2

Le U-Net du groupe k est entraîné sur tous les patients des autres groupes, val et test
confondus : il ne prédira que les patients du groupe k, qu'il n'a jamais vus. Chaque patient a
ainsi un sCT fait par un modèle qui ne le connaît pas.

Crée work/runs/unet_cv/fold_<k>/ avec :
    checkpoints/epoch_050.pt, epoch_100.pt   (époques de config.CHECKPOINT_EPOCHS)
    last.pt                                  (état complet, pour reprendre après une coupure)
    training_log.csv                         (perte d'entraînement, MAE de suivi)

Reprise : si l'entraînement est interrompu (coupure, Ctrl+C), relancer la même commande repart
de la dernière époque terminée. Un groupe dont le dernier checkpoint existe est sauté.

La MAE de suivi est calculée aux époques sauvegardées sur quelques patients du groupe laissé de
côté (MONITOR_PATIENTS) : elle sert seulement à surveiller l'entraînement, aucun choix n'en dépend.
"""

import argparse
import csv
import time

import numpy as np
import torch

import config
from data import SliceDataset, load_patient, read_folds, to_hu
from model import build_model, predict_volume


def fold_dir(fold):
    return config.RUNS_DIR / config.UNET_RUN / f"fold_{fold}"


def checkpoint_path(fold, epoch):
    return fold_dir(fold) / "checkpoints" / f"epoch_{epoch:03d}.pt"


def is_trained(fold):
    return all(checkpoint_path(fold, epoch).exists() for epoch in config.CHECKPOINT_EPOCHS)


def monitoring_mae(model, patient_ids, device):
    """MAE moyenne en HU, calculée dans le masque du corps (même métrique que SynthRAD2023)."""
    errors = []
    for patient_id in patient_ids:
        patient = load_patient(patient_id)
        sct = predict_volume(model, patient["source"], device)
        ct = np.asarray(patient["ct"], dtype=np.float32)
        body = patient["mask"] > 0
        errors.append(np.abs(to_hu(sct) - to_hu(ct))[body].mean())
    return float(np.mean(errors))


def train_fold(fold, n_epochs):
    folds = read_folds()
    train_ids = sorted(p for p, k in folds.items() if k != fold)
    held_out = sorted(p for p, k in folds.items() if k == fold)
    monitor_ids = held_out[:config.MONITOR_PATIENTS]
    if not held_out:
        raise SystemExit(f"Le groupe {fold} est vide (voir N_FOLDS et le découpage).")

    directory = fold_dir(fold)
    (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(config.SEED + fold)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_function = torch.nn.L1Loss()

    # Reprise après une coupure : on repart de la dernière époque terminée.
    start_epoch = 1
    last = directory / "last.pt"
    log_path = directory / "training_log.csv"
    if last.exists():
        state = torch.load(last, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start_epoch = state["epoch"] + 1
        print(f"Groupe {fold} : reprise à l'époque {start_epoch}.")
    else:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_l1", "monitor_mae_hu", "duration_s"])

    print(f"Groupe {fold} sur {device} : {len(train_ids)} patients d'entraînement, "
          f"{len(held_out)} laissés de côté (suivi sur {len(monitor_ids)}).")

    loader = torch.utils.data.DataLoader(
        SliceDataset(train_ids, config.SLICES_PER_EPOCH, config.PATCH_SIZE),
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )

    for epoch in range(start_epoch, n_epochs + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for source, ct in loader:
            source, ct = source.to(device), ct.to(device)
            loss = loss_function(model(source), ct)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        train_l1 = float(np.mean(losses))

        monitor = ""
        if epoch in config.CHECKPOINT_EPOCHS:
            torch.save(model.state_dict(), checkpoint_path(fold, epoch))
            monitor = round(monitoring_mae(model, monitor_ids, device), 1)

        # État complet, écrit à chaque époque (d'abord dans un fichier temporaire : une coupure
        # pendant l'écriture ne doit pas abîmer le précédent).
        temporary = directory / "last.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": torch.get_rng_state(), "epoch": epoch}, temporary)
        temporary.replace(last)

        duration = round(time.perf_counter() - start, 1)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, round(train_l1, 5), monitor, duration])
        message = f"Groupe {fold}  époque {epoch:3d}/{n_epochs}  L1 {train_l1:.4f}  ({duration} s)"
        if monitor != "":
            message += f"  checkpoint sauvegardé, MAE de suivi {monitor} HU"
        print(message, flush=True)

    print(f"Groupe {fold} terminé : {directory}\n")


def main():
    parser = argparse.ArgumentParser(description="Entraîner les U-Net de la validation croisée.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--fold", type=int, help="un seul groupe (0 à N_FOLDS - 1)")
    which.add_argument("--all", action="store_true", help="tous les groupes")
    args = parser.parse_args()

    n_folds = len(set(read_folds().values()))
    folds = range(n_folds) if args.all else [args.fold]
    for fold in folds:
        if is_trained(fold):
            print(f"Groupe {fold} : déjà entraîné ({fold_dir(fold)}).")
            continue
        train_fold(fold, config.EPOCHS)


if __name__ == "__main__":
    main()
