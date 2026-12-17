"""Extend the existing local-compression ladder at the same DIR-Lab sites."""

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from common import read_json, sha256, write_json
from explorateur_plis.station import local_field
from final_inputs import BORDER, SETTINGS, det, fold_stats, negative, read_grid, resample, save_ct
from final_manifest import CaseManifest
from final_placement import EXCLUDED_POSTERIOR_Y

STRONG_TARGETS = (2000, 4000, 6000)
RELATIVE_TOLERANCE = 0.05


def site_displacement(flow, geometry, fixed_affine, moving_affine):
    spacing = nib.affines.voxel_sizes(fixed_affine)
    basis = fixed_affine[:3, :3] / spacing
    template = np.broadcast_to(np.float32(0), flow.shape).transpose(2, 1, 0, 3)
    cuts, delta, support, peak = local_field(
        template,
        geometry["center"][::-1],
        geometry["radii_mm"][::-1],
        1.0,
        2 - geometry["axis"],
        spacing[::-1],
        basis,
    )
    inv = np.linalg.inv(moving_affine[:3, :3])
    return cuts[::-1], (delta.transpose(2, 1, 0, 3) @ inv.T).astype(np.float32), support.T, peak


def choose_strength(samples, measure, target, lower):
    """Refine an increasing crossing and retain the closest actually measured volume."""
    ordered = sorted((s, v) for s, v in samples.items() if s >= lower)
    for (a, va), (b, vb) in zip(ordered, ordered[1:]):
        if va <= target <= vb:
            break
    else:
        return None
    best = min((abs(va - target), a, va), (abs(vb - target), b, vb))
    for _ in range(12):
        middle = (a + b) / 2
        volume = measure(middle)
        best = min(best, (abs(volume - target), middle, volume))
        if volume < target:
            a = middle
        else:
            b = middle
    error, strength, volume = best
    return (strength, volume) if error <= target * RELATIVE_TOLERANCE and strength > lower else None


def extend_case(data, mask_path, output):
    if sha256(mask_path) != data["mask_sha256"]:
        raise ValueError(f"Source mask changed for case {data['case']}")
    fixed_path = Path(data["fixed"])
    fixed = nib.load(fixed_path)
    moving = nib.load(fixed_path.with_name("T50.nii.gz"))
    mobile = moving.get_fdata(dtype=np.float32, caching="unchanged")
    raw_mask = read_grid(mask_path, fixed, fixed.shape) > 0
    cutoff = EXCLUDED_POSTERIOR_Y.get(data["case"])
    if cutoff is not None:
        raw_mask[:, cutoff:, :] = False
    roi = np.zeros_like(raw_mask)
    roi[BORDER] = raw_mask[BORDER]
    mask_hash = hashlib.sha256(raw_mask.tobytes()).hexdigest()
    denominator = int(roi.sum())
    variants = data["variants"]
    info = variants[SETTINGS[1]]
    flow_path = Path(info["path"]).with_name("flow.nii.gz")
    if sha256(flow_path) != info["flow_sha256"]:
        raise ValueError(f"Source field changed for case {data['case']}")
    flow = read_grid(flow_path, fixed, fixed.shape + (3,))
    control = read_grid(variants["control"]["path"], fixed, fixed.shape)
    fold, zeros = negative(flow, roi)
    if fold.any():
        raise ValueError("The compression control already folds in the lung mask")
    voxel_volume = abs(np.linalg.det(fixed.affine[:3, :3]))
    created, sites = {}, []
    output.mkdir(parents=True, exist_ok=True)
    for i, site in enumerate(data["calibration"]):
        geom = site["geometry"]
        box, delta, support, peak = site_displacement(flow, geom, fixed.affine, moving.affine)
        if not np.all(roi[box][support]) or not np.isclose(peak, geom["max_at_unit_mm"]):
            raise ValueError("Compression geometry differs from the prepared site")
        raw = flow[box]
        old_zeros = int(np.count_nonzero((det(raw) == 0) & roi[box]))

        def patch(s):
            return raw + s * delta

        def measure(s):
            labels, n = ndi.label((det(patch(s)) < 0) & roi[box])
            return float(np.bincount(labels[labels > 0]).max() * voxel_volume) if n else 0.0

        vmax = min(data["settings"]["strengths"][1], data["settings"]["max_delta_mm"] / peak)
        previous = variants[f"s{i}_v900"]["strength"]
        anchor = measure(previous)
        if not np.isclose(anchor, variants[f"s{i}_v900"]["largest_mm3"]):
            raise ValueError("Existing 900 mm³ compression did not reproduce")
        samples = {float(s): measure(s) for s in np.linspace(previous, vmax, 32)}
        missed, reached = [], []
        for target in STRONG_TARGETS:
            level = choose_strength(samples, measure, target, previous)
            if level is None:
                missed.append(target)
                continue
            strength, volume = level
            new_patch = patch(strength)
            jac = det(new_patch)
            fold[box] = (jac < 0) & roi[box]
            new_zeros = int(np.count_nonzero((jac == 0) & roi[box]))
            measured = fold_stats(fold, zeros + new_zeros - old_zeros, denominator, fixed.affine)
            if not np.isclose(measured["largest_mm3"], volume):
                raise ValueError("Inconsistent largest connected component")
            fold[box] = False
            ct = control.copy()
            ct[box] = resample(mobile, new_patch, box)
            name = f"s{i}_v{target}"
            path = output / f"{name}.nii.gz"
            save_ct(path, ct, fixed.affine)
            created[name] = dict(
                path=str(path),
                source="compression",
                severity_extension=True,
                site=i,
                target_mm3=target,
                center=geom["center"],
                strength=strength,
                delta_mm=strength * peak,
                error_mm3=volume - target,
                lung_reference_mask_sha256=mask_hash,
                **measured,
            )
            reached.append(target)
            previous = strength
        sites.append(
            dict(
                site=i, reached=reached, missing=missed, maximum_measured_mm3=max(samples.values())
            )
        )
    result = dict(
        case=data["case"],
        variants=created,
        sites=sites,
        targets=STRONG_TARGETS,
        tolerance=RELATIVE_TOLERANCE,
        base_mask_sha256=data["mask_sha256"],
    )
    write_json(output / "strong.json", result)
    return result


def prepare_strong(inputs, masks, output, patients):
    for patient in patients:
        name = f"Case{patient}"
        result = extend_case(
            read_json(inputs / name / "case.json"), masks / f"{name}_T00_mask.nii.gz", output / name
        )
        print(f"{name}: {len(result['variants'])} extended volumes", flush=True)


def add_strong(manifest, inputs, strong):
    doc = read_json(manifest)
    if not doc.get("placement") or doc.get("severity_extension"):
        raise ValueError("Start from the published placement manifest")
    rows = {r["id"]: r for r in doc["rows"]}
    controls = {
        (r["case"], r["orientation"]): r
        for r in rows.values()
        if r["variant"] == "control" and "curve" in r["blocks"]
    }
    levels = []
    for patient in doc["patients"]:
        name = f"Case{patient}"
        data = read_json(inputs / name / "case.json")
        extended = read_json(strong / name / "strong.json")
        if extended["base_mask_sha256"] != data["mask_sha256"]:
            raise ValueError(f"Wrong source mask for {name}")
        data["variants"].update(extended["variants"])
        builder = CaseManifest(data, manifest.parent, doc["common"])
        for orientation in data["geometry"]["axes"]:
            witness = controls[patient, orientation]
            for variant in extended["variants"]:
                builder.add(
                    "curve",
                    variant,
                    orientation,
                    window=witness["window"],
                    mosaic=witness["mosaic"],
                    explicit=witness["indices"],
                )
        for key, row in builder.rows.items():
            if key in rows:
                raise ValueError(f"Duplicate severity entry: {key}")
            rows[key] = row
        levels.append(dict(case=patient, sites=extended["sites"]))
    out = manifest.with_name(f"{manifest.stem}-strong.json")
    doc["rows"] = list(rows.values())
    doc["severity_extension"] = dict(
        parent_sha256=sha256(manifest),
        targets_mm3=STRONG_TARGETS,
        relative_tolerance=RELATIVE_TOLERANCE,
        cases=levels,
    )
    write_json(out, doc)
    return out
