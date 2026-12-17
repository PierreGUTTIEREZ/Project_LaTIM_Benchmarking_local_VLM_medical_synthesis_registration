"""Référence CPU complémentaire : rigide, affine, puis B-spline composés.

Le choix entre les deux réglages utilise uniquement les patients pilotes 1–2.
Les repères servent à évaluer le résultat, jamais à optimiser les transformations.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from common import config, read_json, sha256, write_json
from geometry import jacobian, tre, work_grid

SETTINGS = {
    "ncc": {"mask": False},
    "ncc_masked": {"mask": True},
}
SPACING = [1.5, 1.5, 2.5]
STAGES = [("rigid", 256), ("affine", 256), ("bspline", 768)]


def lung_proxy(image):
    """ROI d'intensité pour l'optimiseur, sans prétention de segmentation clinique."""
    values = sitk.GetArrayFromImage(image)
    mask = sitk.GetImageFromArray(((values > -950) & (values < -250)).astype(np.uint8))
    mask.CopyInformation(image)
    return mask


def itk_image(image):
    import itk

    result = itk.image_from_array(sitk.GetArrayFromImage(image))
    result.SetSpacing(image.GetSpacing())
    result.SetOrigin(image.GetOrigin())
    result.SetDirection(itk.matrix_from_array(np.array(image.GetDirection()).reshape(3, 3)))
    return result


def optimize(fixed, moving, setting, folder):
    import itk

    itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(config()["threads"])
    f, m = [itk_image(image) for image in [fixed, moving]]
    parameters = itk.ParameterObject.New()
    for kind, iterations in STAGES:
        mapping = parameters.GetDefaultParameterMap(kind, 4, 8.0)
        mapping.update(
            MaximumNumberOfIterations=[str(iterations)],
            NumberOfSpatialSamples=["8192"],
            RandomSeed=[str(config()["seed"])],
            NewSamplesEveryIteration=["true"],
            FixedImagePyramidSchedule=["8", "8", "4", "4", "4", "2", "2", "2", "1", "1", "1", "1"],
            MovingImagePyramidSchedule=["8", "8", "4", "4", "4", "2", "2", "2", "1", "1", "1", "1"],
            HowToCombineTransforms=["Compose"],
            UseDirectionCosines=["true"],
            FixedInternalImagePixelType=["float"],
            MovingInternalImagePixelType=["float"],
            WriteResultImage=["false"],
            MaximumNumberOfSamplingAttempts=["20"],
            RequiredRatioOfValidSamples=["0.1"],
            ErodeMask=["false"],
        )
        if kind == "bspline":
            mapping["Metric"] = ["AdvancedNormalizedCorrelation", "TransformBendingEnergyPenalty"]
            mapping["Metric0Weight"], mapping["Metric1Weight"] = ["1.0"], ["1.0"]
            mapping["GridSpacingSchedule"] = ["8", "4", "2", "1"]
        else:
            mapping["Metric"] = ["AdvancedNormalizedCorrelation"]
            mapping["AutomaticTransformInitialization"] = ["true" if kind == "rigid" else "false"]
        parameters.AddParameterMap(mapping)
    masks = {}
    if setting["mask"]:
        masks = {
            "fixed_mask": itk_image(lung_proxy(fixed)),
            "moving_mask": itk_image(lung_proxy(moving)),
        }
    folder.mkdir(parents=True, exist_ok=True)
    _, transforms = itk.elastix_registration_method(
        f,
        m,
        parameter_object=parameters,
        output_directory=str(folder),
        log_to_console=False,
        log_to_file=True,
        **masks,
    )
    field = itk.transformix_deformation_field(
        f,
        transform_parameter_object=transforms,
        output_directory=str(folder),
        log_to_console=False,
    )
    return itk.array_from_image(field).astype(np.float32)


def images(data, patient):
    folder = data / f"case{patient:02}"
    return [
        work_grid(sitk.ReadImage(str(folder / f"{role}.nii.gz")), SPACING)
        for role in ["fixed", "moving"]
    ]


def tune(data, out):
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "reference_source_sha256": sha256(__file__),
        "settings": SETTINGS,
        "stages": STAGES,
        "spacing_mm": SPACING,
        "patients": config()["splits"]["pilot"],
        "selection": "lowest pilot mean TRE among complete candidates with fold_fraction <= 0.01",
    }
    # JSON normalise les tuples ; ne jamais reprendre un autre réglage dans le même dossier.
    import json

    protocol = json.loads(json.dumps(protocol))
    if (out / "protocol.json").exists() and read_json(out / "protocol.json") != protocol:
        raise ValueError("Réglage pilote modifié : créer un nouveau dossier")
    write_json(out / "protocol.json", protocol)
    scores = {}
    for name, setting in SETTINGS.items():
        rows = []
        for patient in protocol["patients"]:
            folder = out / name / f"case{patient:02}"
            path = folder / "metrics.json"
            if path.exists():
                rows.append(read_json(path))
                continue
            start = time.monotonic()
            f, m = images(data, patient)
            points = data / f"case{patient:02}"
            pf, pm = [np.load(points / f"{role}_points.npy") for role in ["fixed", "moving"]]
            u = optimize(f, m, setting, folder)
            errors, j = tre(u, f, pf, pm), jacobian(u, f)
            result = {
                "patient": patient,
                "tre_mean_mm": float(errors.mean()),
                "fold_fraction": float((j <= 0).mean()),
                "seconds": time.monotonic() - start,
            }
            from geometry import field_image, warp

            sitk.WriteImage(field_image(u, f), str(folder / "forward.nii.gz"))
            sitk.WriteImage(warp(m, u, f), str(folder / "registered.nii.gz"))
            write_json(path, result)
            print(name, result, flush=True)
            rows.append(result)
        scores[name] = rows
    eligible = [
        name for name, rows in scores.items() if all(r["fold_fraction"] <= 0.01 for r in rows)
    ]
    if not eligible:
        raise ValueError("Aucune référence pilote admissible ; aucune sélection sur le test")
    selected = min(eligible, key=lambda name: np.mean([r["tre_mean_mm"] for r in scores[name]]))
    write_json(
        out / "choice.json",
        {**protocol, "scores": scores, "selected": selected, "setting": SETTINGS[selected]},
    )
    print("Référence figée sur les pilotes :", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tune(args.data, args.out)
