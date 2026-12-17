"""Sceller les entrées prêtes, puis les vérifier avant les futurs jobs GPU."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import code_hash, config, read_json, sha256, write_json
from registration import VARIANTS

PROJECT = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32"))
RUNS = Path(os.getenv("LATIM_RUN_DIR", PROJECT / "runs")).resolve()
PREPARED = Path(os.getenv("LATIM_PREPARED_DIR", PROJECT / "data/prepared")).resolve()


def seal():
    data, bank, renders = PREPARED, RUNS / "bank-v1", RUNS / "renders-v1"
    patients = read_json(data / "manifest.json")
    if sorted(r["patient"] for r in patients) != list(range(1, 11)):
        raise ValueError("Dix patients préparés requis")
    if read_json(bank / "run.json")["code_sha256"] != code_hash("registration"):
        raise ValueError("La banque a été produite par une autre version du code")
    paths = [data / "manifest.json", bank / "run.json", RUNS / "models.json"]
    for patient in patients:
        case = f"case{patient['patient']:02}"
        paths += [
            data / case / name
            for name in [
                "fixed.nii.gz",
                "moving.nii.gz",
                "fixed_points.npy",
                "moving_points.npy",
                "metadata.json",
            ]
        ]
        paths += [bank / case / name for name in ["fixed.nii.gz", "moving.nii.gz"]]
        for variant in VARIANTS:
            folder = bank / case / variant
            record = read_json(folder / "result.json")
            if record["metrics"]["n_landmarks"] != 300:
                raise ValueError("300 correspondances requises")
            paths.append(folder / "result.json")
            for name, expected in record["artifacts"].items():
                if sha256(folder / name) != expected:
                    raise ValueError(f"Champ ou volume altéré : {folder / name}")
                paths.append(folder / name)
    manifest = read_json(renders / "manifest.json")
    if len(manifest) != 10 * len(VARIANTS) * 4 or len({r["id"] for r in manifest}) != len(manifest):
        raise ValueError("360 rendus distincts requis")
    paths += [renders / "manifest.json", renders / "run.json"]
    for item in manifest:
        path = renders / item["image"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Rendu altéré : {path}")
        paths.append(path)
    models = read_json(RUNS / "models.json")["models"]
    if set(models) != set(config()["models"]):
        raise ValueError("Inventaire des cinq modèles requis")
    for name, record in models.items():
        if record["engine"] == "ollama" and "vision" not in (record.get("capabilities") or []):
            raise ValueError(f"Modèle vision manquant : {name}")
        if record["engine"] == "transformers":
            if not record.get("snapshot"):
                raise ValueError("Poids Tencent manquants")
            for filename, checksum in record["files_sha256"].items():
                path = Path(record["snapshot"]) / filename
                if sha256(path) != checksum:
                    raise ValueError("Snapshot Tencent altéré")
    write_json(
        RUNS / "ready-v1.json",
        {
            "status": "cpu_preparation_complete; GPU pilot not run",
            "patients": 10,
            "registrations": 10 * len(VARIANTS),
            "renders": len(manifest),
            "files_sha256": {str(path): sha256(path) for path in paths},
        },
    )
    print(
        "Prêt : 10 patients, 90 variantes, 360 rendus, modèles présents. Aucun benchmark VLM exécuté."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if args.seal:
        seal()
    else:
        seal_path = RUNS / "ready-v1.json"
        if not seal_path.is_file():
            parser.error(f"Scellement manquant : {seal_path}. Exécuter scripts/run.sh seal.")
        record = read_json(seal_path)
        for name, checksum in record["files_sha256"].items():
            if sha256(name) != checksum:
                raise ValueError(f"Entrée modifiée : {name}")
        print(f"{len(record['files_sha256'])} fichiers vérifiés avant lancement")
