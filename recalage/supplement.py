"""Banque complémentaire : contrôles positifs et référence CPU figée sur le pilote.

La banque initiale est liée en lecture, jamais modifiée. Les nouveaux contrôles
T00/T00 sont identifiés séparément des recalages interphases T00/T50.
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

import reference
from common import bind_run, config, digest, read_json, sha256, write_json
from geometry import field_image, warp
from registration import statistics
from render import render_bank

SHIFTS = [0, 1, 3, 8, 16]  # mm, choisis avant toute sortie VLM supplémentaire.
VARIANTS = ["reference"] + [f"self_{shift}mm" for shift in SHIFTS]


def link(source, target):
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f"Lien incompatible : {target}")
    else:
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def saved(folder, bank_id):
    if not (folder / "result.json").exists():
        return False
    record = read_json(folder / "result.json")
    if record["bank_id"] != bank_id:
        raise ValueError("Banque complémentaire incompatible")
    if any(sha256(folder / name) != checksum for name, checksum in record["artifacts"].items()):
        raise ValueError("Résultat complémentaire altéré")
    return True


def save(folder, u, v, f, m, pf, pm, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {
        "forward.nii.gz": field_image(u, f),
        "reverse.nii.gz": field_image(v, m),
        "registered.nii.gz": warp(m, u, f),
    }
    for name, image in outputs.items():
        temporary = folder / ("temporary_" + name)
        sitk.WriteImage(image, str(temporary))
        temporary.replace(folder / name)
    record = {
        **metadata,
        "field_direction": "fixed physical mm -> moving physical mm",
        "metrics": statistics(u, v, f, m, pf, pm),
        "artifacts": {name: sha256(folder / name) for name in outputs},
    }
    write_json(folder / "result.json", record)
    print(
        folder.parent.name,
        folder.name,
        "TRE=",
        round(record["metrics"]["tre_mean_mm"], 3),
        flush=True,
    )
    return record


def prepare(data, source, choice_path, bank, renders, original):
    choice = read_json(choice_path)
    if choice["reference_source_sha256"] != sha256(reference.__file__):
        raise ValueError("Le code de référence diffère du pilote")
    bank_id = bind_run(
        bank,
        {
            "stage": "supplement",
            "original_bank_sha256": sha256(source / "run.json"),
            "choice": choice,
            "shifts_mm": SHIFTS,
            "config": config(),
            "status": "post-hoc exploratory supplement; previous test already observed",
        },
    )
    splits = {p: s for s, pp in config()["splits"].items() for p in pp}
    for patient in sorted(p for p, split in splits.items() if split != "pilot"):
        target, previous = bank / f"case{patient:02}", source / f"case{patient:02}"
        target.mkdir(parents=True, exist_ok=True)
        for name in ["fixed.nii.gz", "moving.nii.gz"]:
            link(previous / name, target / name)
        for result in sorted(previous.glob("*/result.json")):
            link(result.parent, target / result.parent.name)
        f, m = [sitk.ReadImage(str(target / f"{role}.nii.gz")) for role in ["fixed", "moving"]]
        pf, pm = [
            np.load(data / target.name / f"{role}_points.npy") for role in ["fixed", "moving"]
        ]
        metadata = {"patient": patient, "split": splits[patient], "bank_id": bank_id}
        folder = target / "reference"
        if not saved(folder, bank_id):
            high_f, high_m = reference.images(data, patient)
            u = reference.optimize(high_f, high_m, choice["setting"], folder / "forward")
            u = sitk.GetArrayFromImage(sitk.Resample(field_image(u, high_f), f))
            v = reference.optimize(high_m, high_f, choice["setting"], folder / "reverse")
            v = sitk.GetArrayFromImage(sitk.Resample(field_image(v, high_m), m))
            save(
                folder,
                u,
                v,
                f,
                m,
                pf,
                pm,
                {
                    **metadata,
                    "variant": "reference",
                    "synthetic": False,
                    "eligible_training": True,
                    "family": "interphase",
                    "parameters": choice,
                    "reverse_method": "independent optimization, same frozen reference protocol",
                },
            )
        for shift in SHIFTS:
            variant = f"self_{shift}mm"
            folder = target / variant
            if saved(folder, bank_id):
                continue
            u = np.zeros((*sitk.GetArrayViewFromImage(f).shape, 3), np.float32)
            u[..., 0] = shift
            result = save(
                folder,
                u,
                -u,
                f,
                f,
                pf,
                pf,
                {
                    **metadata,
                    "variant": variant,
                    "synthetic": True,
                    "eligible_training": False,
                    "family": "within-phase analytical control",
                    "source_phase": "T00",
                    "known_tre_mm": shift,
                    "reverse_method": "exact negative translation on common domain",
                },
            )
            if not np.isclose(result["metrics"]["tre_mean_mm"], shift, atol=1e-5):
                raise ValueError("Le contrôle analytique ne correspond pas à sa TRE attendue")
    render_bank(bank, renders)
    manifest = read_json(renders / "manifest.json")
    write_json(renders / "manifest-all.json", manifest)
    selected = [r for r in manifest if r["variant"] in VARIANTS and r["layout"] == "axial"]
    if len(selected) != 96:
        raise ValueError("96 entrées complémentaires attendues")
    write_json(renders / "manifest.json", selected)
    frozen = read_json(original)
    frozen.update(
        renders_manifest_sha256=sha256(renders / "manifest.json"),
        selection_rule="post-hoc supplement; original prompts, thresholds, axial layout and models unchanged",
        supplement={
            "bank_run_id": bank_id,
            "variants": VARIANTS,
            "within_phase_shifts_mm": SHIFTS,
            "reference_choice_sha256": sha256(choice_path),
            "previous_test_already_observed": True,
        },
    )
    frozen_path = bank.parent / "frozen.json"
    if frozen_path.exists() and read_json(frozen_path) != frozen:
        raise ValueError("Complément déjà figé : utiliser un autre dossier")
    write_json(frozen_path, frozen)
    write_json(
        bank.parent / "prepared.json",
        {
            "inputs": len(selected),
            "expected_responses": len(selected)
            * config()["repeats"]
            * len(frozen["active_models"]),
            "protocol_sha256": sha256(frozen_path),
            "bank_run_id": bank_id,
            "reference_choice": choice["selected"],
            "code_digest": digest(choice),
        },
    )
    print("Complément CPU prêt : 96 entrées, 1 440 réponses prévues", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data", "source", "choice", "bank", "renders", "original"]:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.source, args.choice, args.bank, args.renders, args.original)
