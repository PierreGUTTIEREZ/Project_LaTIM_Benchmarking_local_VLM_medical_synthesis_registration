"""Banque CPU : optimisations indépendantes et contrôles explicitement identifiés."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from common import bind_run, config, read_json, sha256, write_json
from geometry import field_image, inverse_error, jacobian, tre, warp, work_grid

OPTIMIZATIONS = {
    "rigid": ("rigid", 128, 20),
    "bspline_early": ("bspline", 16, 40),
    "bspline_coarse": ("bspline", 64, 30),
    "bspline": ("bspline", 192, 10),
}
VARIANTS = ["identity", "rigid_control", *OPTIMIZATIONS, "half", "over", "fold"]


def optimize(fixed, moving, kind, iterations, grid_mm, threads, folder):
    import itk  # Chargement coûteux réservé à cette étape CPU.

    itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(threads)
    f = itk.image_from_array(sitk.GetArrayFromImage(fixed))
    m = itk.image_from_array(sitk.GetArrayFromImage(moving))
    for target, source in [(f, fixed), (m, moving)]:
        target.SetSpacing(source.GetSpacing())
        target.SetOrigin(source.GetOrigin())
        target.SetDirection(itk.matrix_from_array(np.array(source.GetDirection()).reshape(3, 3)))
    parameters = itk.ParameterObject.New()
    mapping = parameters.GetDefaultParameterMap(kind, 3, float(grid_mm))
    mapping["MaximumNumberOfIterations"] = [str(iterations)]
    mapping["NumberOfSpatialSamples"] = ["2048"]
    mapping["RandomSeed"] = [str(config()["seed"])]
    mapping["NewSamplesEveryIteration"] = ["true"]
    parameters.AddParameterMap(mapping)
    folder.mkdir(parents=True, exist_ok=True)
    _, transform = itk.elastix_registration_method(
        f,
        m,
        parameter_object=parameters,
        output_directory=str(folder),
        log_to_console=False,
        log_to_file=True,
    )
    result = itk.transformix_deformation_field(
        f, transform_parameter_object=transform, output_directory=str(folder), log_to_console=False
    )
    return itk.array_from_image(result).astype(np.float32)


def statistics(u, v, fixed, moving, pf, pm):
    errors = tre(u, fixed, pf, pm)
    j = jacobian(u, fixed)
    # Proxy d'air pulmonaire, pas un masque anatomique validé ni une vérité clinique.
    values = sitk.GetArrayViewFromImage(fixed)
    roi = (values > -950) & (values < -250)
    ice, coverage = inverse_error(u, v, fixed, moving)
    if not len(ice):
        raise ValueError("Aucun domaine commun pour la cohérence inverse")
    return {
        "tre_mean_mm": float(errors.mean()),
        "tre_std_mm": float(errors.std()),
        "tre_p95_mm": float(np.quantile(errors, 0.95)),
        "tre_max_mm": float(errors.max()),
        "n_landmarks": len(errors),
        "jacobian_min": float(j.min()),
        "fold_fraction": float((j <= 0).mean()),
        "fold_fraction_lung_proxy": float((j[roi] <= 0).mean()) if roi.any() else None,
        "inverse_mean_mm": float(ice.mean()),
        "inverse_p95_mm": float(np.quantile(ice, 0.95)),
        "inverse_domain_fraction": coverage,
        "tre_per_landmark_mm": errors.tolist(),
    }


def make_bank(data, out, patients=None):
    cfg = config()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(cfg["threads"])
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(cfg["threads"])
    manifest = read_json(Path(data) / "manifest.json")
    bank_id = bind_run(
        out,
        {
            "stage": "registration",
            "config": cfg,
            "data_manifest": manifest,
            "optimizations": OPTIMIZATIONS,
            "variants": VARIANTS,
            "work_spacing_nominal_mm": [2, 2, 2.5],
        },
    )
    for item in manifest:
        number = item["patient"]
        if patients and number not in patients:
            continue
        source = Path(data) / f"case{number:02}"
        target = Path(out) / f"case{number:02}"
        target.mkdir(parents=True, exist_ok=True)
        f, m = [
            work_grid(sitk.ReadImage(str(source / f"{role}.nii.gz")))
            for role in ["fixed", "moving"]
        ]
        pf, pm = [np.load(source / f"{role}_points.npy") for role in ["fixed", "moving"]]
        sitk.WriteImage(f, str(target / "fixed.nii.gz"))
        sitk.WriteImage(m, str(target / "moving.nii.gz"))
        zero = np.zeros((*sitk.GetArrayViewFromImage(f).shape, 3), np.float32)
        for variant in VARIANTS:
            folder = target / variant
            folder.mkdir(exist_ok=True)
            done = folder / "result.json"
            if done.exists():
                old = read_json(done)
                if old["bank_id"] != bank_id:
                    raise ValueError("Banque incompatible")
                if all(sha256(folder / name) == h for name, h in old["artifacts"].items()):
                    continue
                raise ValueError(f"Sortie altérée : {folder}")
            started = time.monotonic()
            if variant == "identity":
                u, v = zero.copy(), zero.copy()
            elif variant == "rigid_control":
                u = zero.copy()
                u[..., 0] = 8  # Translation pure : anatomie intacte, alignement perturbé.
                v = -u
            elif variant in OPTIMIZATIONS:
                settings = OPTIMIZATIONS[variant]
                u = optimize(f, m, *settings, cfg["threads"], folder / "forward")
                v = optimize(m, f, *settings, cfg["threads"], folder / "reverse")
            else:
                base = target / "bspline"
                u = sitk.GetArrayFromImage(sitk.ReadImage(str(base / "forward.nii.gz")))
                v = sitk.GetArrayFromImage(sitk.ReadImage(str(base / "reverse.nii.gz")))
                if variant in ["half", "over"]:
                    scale = 0.5 if variant == "half" else 1.5
                    u, v = u * scale, v * scale
                else:
                    # Dégradation artificielle oscillante ; reverse perturbé séparément.
                    x = np.arange(u.shape[2]) * f.GetSpacing()[0]
                    perturbation = 12 * np.sin(2 * np.pi * x / 30)
                    u[..., 0] += perturbation
                    v[..., 0] -= perturbation
            outputs = {
                "forward.nii.gz": field_image(u, f),
                "reverse.nii.gz": field_image(v, m),
                "registered.nii.gz": warp(m, u, f),
            }
            for name, image in outputs.items():
                temporary = folder / ("temporary_" + name)
                sitk.WriteImage(image, str(temporary))
                temporary.replace(folder / name)
            result = {
                "patient": number,
                "split": item["split"],
                "variant": variant,
                "bank_id": bank_id,
                "synthetic": variant in ["rigid_control", "half", "over", "fold"],
                "eligible_training": variant in OPTIMIZATIONS,
                "field_direction": "fixed physical mm -> moving physical mm",
                "reverse_method": "independent optimization or paired control; not assumed exact",
                "parameters": OPTIMIZATIONS.get(variant),
                "metrics": statistics(u, v, f, m, pf, pm),
                "elapsed_seconds": time.monotonic() - started,
                "artifacts": {name: sha256(folder / name) for name in outputs},
            }
            write_json(done, result)
            print(
                f"case{number:02}/{variant}: TRE={result['metrics']['tre_mean_mm']:.3f} mm",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patients", type=int, nargs="+")
    args = parser.parse_args()
    make_bank(args.data, args.out, args.patients)
