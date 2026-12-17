"""Append a paired 16-slice placement comparison to a frozen input manifest."""

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np

from common import read_json, sha256, write_json
from final_inputs import BORDER, SETTINGS, compression_candidates, det, fold_stats, negative
from final_manifest import GRAY, RENDER_VERSION, CaseManifest, select_positions

MIN_RELATIVE_AREA = 0.05
EXCLUDED_POSTERIOR_Y = {10: 418}  # Disconnected mask band outside the thorax on T00.


def lung_positions(mask, axis):
    area = mask.sum(axis=tuple(i for i in range(3) if i != axis))
    eligible = np.flatnonzero(area >= max(1, area.max() * MIN_RELATIVE_AREA))
    positions = eligible[select_positions(len(eligible), 16)].tolist()
    return positions, area, len(eligible)


def corrected_references(data, mask, cleaned):
    """Re-evaluate the existing Case 10 fields in the cleaned lung ROI."""
    fixed_path = Path(data["fixed"])
    fixed = nib.load(fixed_path)
    moving = nib.load(fixed_path.with_name("T50.nii.gz"))
    original_roi, roi = np.zeros_like(mask), np.zeros_like(mask)
    original_roi[BORDER], roi[BORDER] = mask[BORDER], cleaned[BORDER]
    denominator = int(roi.sum())
    results = {}
    for key in SETTINGS:
        info = data["variants"][key]
        field_path = Path(info["path"]).with_name("flow.nii.gz")
        if sha256(field_path) != info["flow_sha256"]:
            raise ValueError(f"Case 10 field changed: {key}")
        field = nib.load(field_path).get_fdata(dtype=np.float32, caching="unchanged")
        neg, zeros = negative(field, roi)
        results[key] = fold_stats(neg, zeros, denominator, fixed.affine)
        if key != SETTINGS[1]:
            continue
        if neg.any():
            raise ValueError("Unexpected fold in Case 10 compression control")
        results["control"] = results[key]
        for site, _, variants in compression_candidates(
            original_roi, field, fixed.affine, moving.affine, data["case"], data["settings"]
        ):
            for target, strength, box, patch in variants:
                name = f"s{site}_v{target}"
                if strength != data["variants"][name]["strength"]:
                    raise ValueError(f"Case 10 compression changed: {name}")
                local_j = det(patch)
                neg[box] = (local_j < 0) & roi[box]
                local_zeros = int(np.count_nonzero((local_j == 0) & roi[box]))
                local_zeros -= int(np.count_nonzero((det(field[box]) == 0) & roi[box]))
                results[name] = fold_stats(neg, zeros + local_zeros, denominator, fixed.affine)
                neg[box] = False
    if results.keys() != data["variants"].keys():
        raise ValueError("Incomplete corrected references for Case 10")
    return results


def add_placement(manifest, inputs, masks):
    doc = read_json(manifest)
    if doc.get("render_version") != RENDER_VERSION or doc.get("placement"):
        raise ValueError("Provide the original manifest with the corrected DIR-Lab orientation")
    rows = {r["id"]: r for r in doc["rows"]}
    baseline = {
        (r["case"], r["variant"], r["orientation"], r["layout"]): r
        for r in rows.values()
        if "density" in r["blocks"] and len(r["indices"]) == 16
    }
    output = manifest.with_name(f"{manifest.stem}-placement.json")
    geometry = []
    for patient in doc["patients"]:
        name = f"Case{patient}"
        data = read_json(inputs / name / "case.json")
        path = masks / f"{name}_T00_mask.nii.gz"
        original_sha = sha256(path)
        if original_sha != data["mask_sha256"]:
            raise ValueError(f"Source mask changed: {name}")
        image = nib.load(path)
        if list(image.shape) != data["geometry"]["shape"] or not np.allclose(
            image.affine, data["geometry"]["affine"], atol=1e-4
        ):
            raise ValueError(f"Unexpected mask grid: {name}")
        mask = np.asarray(image.dataobj) > 0
        cutoff = EXCLUDED_POSTERIOR_Y.get(patient)
        references = {}
        if cutoff is not None:
            cleaned = mask.copy()
            cleaned[:, cutoff:, :] = False
            references = corrected_references(data, mask, cleaned)
            mask = cleaned
        selection_hash = hashlib.sha256(mask.tobytes()).hexdigest()
        builder = CaseManifest(data, manifest.parent, doc["common"])
        for orientation, axis in data["geometry"]["axes"].items():
            original = select_positions(mask.shape[axis], 16)
            targeted, area, eligible = lung_positions(mask, axis)
            if original == targeted:
                raise ValueError(f"Identical placements: {name}, {orientation}")
            for variant, info in data["variants"].items():
                if info["source"] != "ptvreg":
                    continue
                for layout in ("single", "fusion"):
                    old = baseline[patient, variant, orientation, layout]
                    if old["indices"] != original or old["window"] != GRAY:
                        raise ValueError(f"Unexpected baseline: {old['id']}")
                    old["blocks"].append("placement")
                    old["placement"] = "full_volume"
                    builder.add(
                        "placement",
                        variant,
                        orientation,
                        layout=layout,
                        window=GRAY,
                        explicit=targeted,
                    )
            geometry.append(
                dict(
                    case=patient,
                    orientation=orientation,
                    full_volume=original,
                    lung_mask=targeted,
                    eligible_positions=eligible,
                    full_volume_empty=int((area[original] == 0).sum()),
                    lung_mask_empty=int((area[targeted] == 0).sum()),
                    source_mask_sha256=original_sha,
                    selection_mask_sha256=selection_hash,
                    excluded_posterior_y_start=cutoff,
                )
            )
        for identifier, row in builder.rows.items():
            if identifier in rows:
                raise ValueError(f"Placement collides with another condition: {identifier}")
            row["placement"] = "lung_mask"
            rows[identifier] = row
        if references:
            for row in rows.values():
                if row["case"] != patient or row["variant"] == "extreme":
                    continue
                keys = row["variant"] if row["layout"] == "ab" else [row["variant"]]
                axis, selected = row["slice_axis"], set(row["indices"])
                for key, ref in zip(keys, row["reference"], strict=True):
                    measured = references[key]
                    ref.update(
                        {k: v for k, v in measured.items() if k not in ("hit", "largest_hit")}
                    )
                    ref["hit_indices"] = sorted(selected.intersection(measured["hit"][axis]))
                    ref["largest_hit_indices"] = sorted(
                        selected.intersection(measured["largest_hit"][axis])
                    )
                    ref["lung_reference_mask_sha256"] = selection_hash
        print(f"{name}: added paired axial and coronal placements", flush=True)
    doc["rows"] = list(rows.values())
    doc["placement"] = dict(
        rule="fixed_mask_relative_area",
        min_relative_area=MIN_RELATIVE_AREA,
        parent_sha256=sha256(manifest),
        geometry=geometry,
    )
    write_json(output, doc)
    return output
