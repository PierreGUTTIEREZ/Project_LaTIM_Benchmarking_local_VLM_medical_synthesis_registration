"""Enchaîne le complément CPU, les VLM et neuf entraînements, sans agent connecté."""

import argparse
import os
import subprocess
import sys
import tarfile
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def wait_for_gpu(base, state, timeout_seconds=1800):
    """Attendre au plus 30 min sans verrouiller ni charger le GPU d'autrui."""
    from gpu import compute_processes, gpu_memory
    from judges import api

    started, idle = time.monotonic(), 0
    while time.monotonic() - started < timeout_seconds:
        processes = compute_processes()
        memory, activity = gpu_memory()
        free = not processes and memory <= 2048 and activity <= 10 and not api("ps")["models"]
        idle = idle + 1 if free else 0
        state.update(
            stage="waiting-for-gpu",
            idle_samples=idle,
            updated=datetime.now(timezone.utc).isoformat(),
            gpu_blockers=processes,
        )
        write_json(base / "pipeline-status.json", state)
        if idle >= 3:  # Trois relevés espacés de cinq secondes avant l'essai.
            return
        time.sleep(5 if free else 20)
    raise RuntimeError(
        "GPU toujours occupé après 30 minutes : résultats CPU conservés, aucun lancement forcé"
    )


def reservations(base):
    """Une seule fenêtre GPU de 60 minutes pour tout le complément, sans prolongation."""
    path = base / "gpu-window.json"
    if path.exists():
        window = read_json(path)
    else:
        now = datetime.now(timezone.utc)
        window = {"start": now.isoformat(), "end": (now + timedelta(minutes=60)).isoformat()}
        write_json(path, window)
    if datetime.now(timezone.utc) + timedelta(minutes=5) >= datetime.fromisoformat(window["end"]):
        raise RuntimeError(
            "Fenêtre GPU expirée : contrôle humain et nouvelle autorisation nécessaires"
        )
    for scope in ["final", "learning"]:
        write_json(
            base / f"reservation-{scope}.json",
            {
                **window,
                "enabled": True,
                "group": "groupe32",
                "responsible": "Elias",
                "agreement": "Explicit user authorization: positive controls, improved CPU reference and VLM/random/oracle learning; no third-party agreement claimed",
                "operator_authorized": True,
                "shared_lock_adopted": False,
                "scope": scope,
                "lock": "/home/student/coordination/gpu0.lock",
            },
        )


def backup(base):
    folder = base.parent.parent / "backups"
    folder.mkdir(exist_ok=True)
    name = folder / ("supplement-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".tar.gz")
    with tarfile.open(name, "x:gz") as archive:
        for item in [
            "benchmark",
            "selections",
            "learning",
            "analysis",
            "frozen.json",
            "prepared.json",
            "development/choice.json",
            "gpu-window.json",
            "pipeline-status.json",
        ]:
            path = base / item
            if path.exists():
                archive.add(path, arcname=item)
        for path in sorted((base / "bank").glob("case*/*/result.json")):
            archive.add(path, arcname="bank-metadata/" + path.relative_to(base / "bank").as_posix())
    write_json(
        base / "backup.json",
        {"archive": str(name), "sha256": sha256(name), "contains_medical_images": False},
    )
    print("Sauvegarde privée :", name, flush=True)


def main(base, preparation_release=ROOT):
    base.mkdir(parents=True, exist_ok=True)
    runs, project = base.parent, base.parent.parent
    state = {
        "status": "running",
        "stage": "start",
        "release": str(ROOT),
        "preparation_release": str(preparation_release),
        "started": datetime.now(timezone.utc).isoformat(),
        "completed_stages": [],
    }
    (base / "process-exit.txt").write_text("running\n")
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "CUDA_VISIBLE_DEVICES": "0",
    }

    def run(stage, *arguments, gpu=False, cwd=ROOT):
        state.update(stage=stage, updated=datetime.now(timezone.utc).isoformat())
        write_json(base / "pipeline-status.json", state)
        print("\nÉTAPE :", stage, flush=True)
        env = environment.copy()
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(
            [sys.executable, *map(str, arguments)],
            cwd=cwd,
            env=env,
            check=True,
            timeout=None if gpu else 3 * 3600,
        )
        state["completed_stages"].append(stage)

    exit_code = 0
    try:
        for name in ("pyproject.toml", "uv.lock"):
            if sha256(preparation_release / name) != sha256(ROOT / name):
                raise ValueError(f"Dépendances différentes pour la reprise CPU : {name}")
        run("integrity", "scripts/check_ready.py")
        if not (base / "development/choice.json").exists():
            raise RuntimeError("Attendre la fin du réglage CPU pilote avant ce lancement")
        run(
            "cpu-reference-and-controls",
            "supplement.py",
            "--data",
            project / "data/prepared",
            "--source",
            runs / "bank-v1",
            "--choice",
            base / "development/choice.json",
            "--bank",
            base / "bank",
            "--renders",
            base / "renders",
            "--original",
            runs / "frozen-final-20261106.json",
            cwd=preparation_release,
        )
        wait_for_gpu(base, state)
        if not (base / "cuda-smoke.json").exists():
            now = datetime.now(timezone.utc)
            write_json(
                base / "reservation-smoke.json",
                {
                    "start": now.isoformat(),
                    "end": (now + timedelta(minutes=10)).isoformat(),
                    "enabled": True,
                    "group": "groupe32",
                    "responsible": "Elias",
                    "agreement": "Explicit user authorization of supplementary experiments; short synthetic CUDA compatibility check",
                    "operator_authorized": True,
                    "shared_lock_adopted": False,
                    "scope": "learning",
                    "lock": "/home/student/coordination/gpu0.lock",
                },
            )
            run(
                "cuda-smoke",
                "scripts/cuda_smoke.py",
                "--reservation",
                base / "reservation-smoke.json",
                "--out",
                base / "cuda-smoke.json",
                gpu=True,
            )
        reservations(base)
        run(
            "vlm",
            "benchmark.py",
            "final",
            "--renders",
            base / "renders",
            "--frozen",
            base / "frozen.json",
            "--out",
            base / "benchmark",
            "--reservation",
            base / "reservation-final.json",
            gpu=True,
        )
        run(
            "selection",
            "learning.py",
            "select",
            "--bank",
            base / "bank",
            "--benchmark",
            runs / "benchmark-final-20261106",
            base / "benchmark",
            "--out",
            base / "selections",
        )
        for method in ["vlm", "random", "oracle"]:
            for seed in [32, 33, 34]:
                run(
                    f"learning-{method}-{seed}",
                    "learning.py",
                    "train",
                    "--bank",
                    base / "bank",
                    "--data",
                    project / "data/prepared",
                    "--selection",
                    base / f"selections/{method}_{seed}.json",
                    "--out",
                    base / f"learning/{method}_{seed}",
                    "--device",
                    "cuda",
                    "--reservation",
                    base / "reservation-learning.json",
                    gpu=True,
                )
        run(
            "learning-comparison",
            "learning.py",
            "compare",
            "--runs",
            base / "learning",
            "--out",
            base / "analysis",
        )
        state.update(status="complete", stage="analysis")
    except Exception as error:
        exit_code = 1
        state.update(status="failed_or_interrupted", error=str(error))
        traceback.print_exc()
    finally:
        state["ended"] = datetime.now(timezone.utc).isoformat()
        write_json(base / "pipeline-status.json", state)
        result = subprocess.run(
            [sys.executable, "scripts/supplement_report.py", "--base", str(base)],
            cwd=ROOT,
            env={**environment, "CUDA_VISIBLE_DEVICES": ""},
        )
        if result.returncode:
            exit_code = result.returncode
            state.update(status="report_failed", report_exit_code=result.returncode)
            write_json(base / "pipeline-status.json", state)
        backup(base)
        (base / "process-exit.txt").write_text(f"exit_code={exit_code}\n")
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--preparation-release",
        type=Path,
        default=ROOT,
        help="Répertoire de code ayant préparé la banque CPU à reprendre.",
    )
    args = parser.parse_args()
    sys.exit(main(args.base, args.preparation_release.resolve()))
