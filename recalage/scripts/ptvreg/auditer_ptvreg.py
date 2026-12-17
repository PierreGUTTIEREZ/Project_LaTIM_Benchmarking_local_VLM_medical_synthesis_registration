"""Revérifier sur CPU les 50 champs de la banque pTVreg historique."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nibabel as nib
import numpy as np
from relance_recalage import BORDER, calcul_jacobien, calcul_tre
from scipy import ndimage as ndi


def numeric(row, name):
    return float(row[name].replace(",", "."))


def check_against_csv(output, published):
    return abs(output - published) <= .00005001


def gaussian_free_gradients(flow):
    """Même opérateur que pTVreg, par blocs z avec un voxel de garde."""
    neg = np.empty(flow.shape[:3], dtype=bool)
    zero = np.empty_like(neg)
    local_minima = []
    for lo in range(0, flow.shape[2], 16):
        hi = min(lo + 16, flow.shape[2])
        src_lo, src_hi = max(0, lo - 1), min(flow.shape[2], hi + 1)
        det = calcul_jacobien(flow[:, :, src_lo:src_hi, :])[:, :, lo-src_lo:hi-src_lo]
        if not np.isfinite(det).all():
            raise ValueError("Jacobiens non finis")
        neg[:, :, lo:hi] = det < 0
        zero[:, :, lo:hi] = det == 0
        if hi > BORDER and lo < flow.shape[2] - BORDER:
            z0, z1 = max(BORDER, lo), min(flow.shape[2] - BORDER, hi)
            local_minima.append(np.min(det[BORDER:-BORDER, BORDER:-BORDER, z0-lo:z1-lo]))
    return neg, zero, float(min(local_minima))


def joined(values):
    return "|".join(str(int(v)) for v in values)


def summary(items):
    return {"n":len(items),"global_cropped_has_nonpositive":sum(r["global_j_negative_voxels"]+r["global_j_zero_voxels"]>0 for r in items),
            "lung_has_negative":sum(r["lung_j_negative_voxels"]>0 for r in items),
            "axial16_hit_any_foyer":sum(r["axial16_n_hit"]>0 for r in items),
            "axial16_hit_largest_foyer":sum(r["largest_foyer_axial16_n_hit"]>0 for r in items),
            "largest_lung_pct":max(r["lung_pct_j_negative"] for r in items),
            "largest_foyer_mm3":max(r["largest_foyer_mm3"] for r in items)}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="dossier où écrire les rapports de l'audit")
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="racine des données pTVreg")
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    code = Path(__file__).resolve().parent
    if out == source or out.is_relative_to(source):
        parser.error("Choisir un dossier de rapport hors de la banque")
    out.mkdir(parents=True, exist_ok=True)
    start_time = perf_counter()
    settings = ("20_10_5", "25_14_6", "30_18_8", "40_25_12", "60_40_20")
    label_by_setting = {f"serie_v2_masque_i{v}": v for v in settings}
    archive = source / "archives_anciens_scripts/masques"
    csv_path = source / "results_variantes/metrics_variantes.csv"
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        original = {}
        for row in csv.DictReader(f, delimiter=";"):
            if row["variant"] in label_by_setting:
                key = (int(row["case"]), label_by_setting[row["variant"]])
                assert key not in original and row["status"] == "evalue"
                original[key] = row
    assert set(original) == {(p, v) for p in range(1, 11) for v in settings}

    checks = {}
    nifti_count = 0
    rows = []
    border = (slice(BORDER, -BORDER),) * 3


    with TemporaryDirectory(prefix="masques-verification-", dir=out) as tmp:
        recreated = Path(tmp)
        (recreated / "data").symlink_to(source / "data", target_is_directory=True)
        subprocess.run([sys.executable, str(code / "creer_masques.py"), "--base-dir", str(recreated)],
                               text=True, capture_output=True, check=True)
        print("Masques régénérés sur le serveur pour comparaison.", flush=True)
        for patient in range(1, 11):
            case = f"Case{patient}"
            fixed = nib.load(source / "data" / case / "T00.nii.gz")
            moving = nib.load(source / "data" / case / "T50.nii.gz")
            assert len(fixed.shape) == 3 and fixed.shape[2] >= 16
            assert nib.aff2axcodes(fixed.affine)[2] in {"S", "I"}
            z = np.rint(np.linspace(0, fixed.shape[2] - 1, 16)).astype(int)
            assert len(set(z)) == 16
            masked = archive / f"{case}_T00_mask.nii.gz"
            mask_image = nib.load(masked)
            mask = np.asarray(mask_image.dataobj)
            regenerated = recreated / "results_variantes/masques" / masked.name
            regen_img = nib.load(regenerated)
            assert mask_image.shape == fixed.shape and np.allclose(mask_image.affine, fixed.affine, atol=1e-4)
            assert regen_img.shape == fixed.shape and np.allclose(regen_img.affine, fixed.affine, atol=1e-4)
            assert set(np.unique(mask)).issubset({0, 1})
            equivalent = np.array_equal(mask, np.asarray(regen_img.dataobj))
            roi = np.zeros(fixed.shape, bool)
            roi[border] = mask[border] > 0
            roi_count = int(roi.sum())
            denominator = int(np.prod(np.array(fixed.shape) - 2 * BORDER))
            voxel_volume = float(abs(np.linalg.det(fixed.affine[:3, :3])))
            assert 0 < roi_count < denominator
            checks[patient] = {"mask_sha256": hashlib.sha256(masked.read_bytes()).hexdigest(),
                               "recreated_matches_archive": bool(equivalent), "shape": fixed.shape,
                               "axial_index": z.tolist(), "lung_mask_voxels": roi_count,
                               "lung_mask_raw_voxels": int(mask.sum()),
                               "voxel_volume_mm3": voxel_volume}
            points = source / "data/landmarks" / case
            p0 = np.loadtxt(points/"T00.txt") - 1
            p1 = np.loadtxt(points/"T50.txt") - 1
            assert p0.shape == p1.shape == (300, 3) and np.isfinite(p0).all() and np.isfinite(p1).all()

            for setting in settings:
                directory = source / "results_variantes" / f"serie_v2_masque_i{setting}" / case
                registered = nib.load(directory / "T50_registered.nii.gz")
                field_path = directory / "flow.nii.gz"
                field_image = nib.load(field_path)
                for image, shape in ((registered, fixed.shape), (field_image, fixed.shape + (3,))):
                    assert image.shape == shape and np.allclose(image.affine, fixed.affine, atol=1e-4), (case, setting)
                    nifti_count += 1
                command = json.loads((directory / "T50_registered.json").read_text())
                assert tuple(command["iterations"]) == tuple(map(int, setting.split("_")))
                assert Path(command["fixed_mask"]).name == masked.name
                flow = field_image.get_fdata(dtype=np.float32)
                neg, zero, jmin = gaussian_free_gradients(flow)
                _, tre = calcul_tre(fixed.affine, moving.affine, flow, p0, p1)
                del flow
                global_negative = int(neg[border].sum())
                global_zero = int(zero[border].sum())
                global_pct = 100 * (global_negative + global_zero) / denominator
                lung_neg = neg & roi
                lung_negative = int(lung_neg.sum())
                lung_zero = int(np.count_nonzero(roi & zero))
                del zero, neg
                per_slice = lung_neg.sum(axis=(0, 1))
                axial_count = per_slice[z]
                largest_voxels, components, visible_components = 0, 0, 0
                largest_per_slice = np.zeros_like(z)
                if lung_negative:
                    labels, components = ndi.label(lung_neg)
                    counts = np.bincount(labels[lung_neg], minlength=components+1)
                    largest_label = int(np.argmax(counts))
                    largest_voxels = int(counts[largest_label])
                    chosen = labels[:, :, z]
                    visible_components = len(np.unique(chosen[chosen > 0]))
                    largest_per_slice = (chosen == largest_label).sum(axis=(0, 1))
                    del labels, chosen
                tre_mean = float(tre.mean())
                src = original[patient, setting]
                csv_pct_ok = check_against_csv(global_pct, numeric(src, "jac_pct_nonpositive"))
                csv_tre_ok = check_against_csv(tre_mean, numeric(src, "tre_final_mean_mm"))
                csv_jmin_ok = check_against_csv(jmin, numeric(src, "jac_min"))
                rows.append({
                    "patient": patient, "iterations": setting.replace("_","/"),
                    "tre_mean_mm": round(tre_mean, 6), "tre_p95_mm": round(float(np.percentile(tre,95)), 6),
                    "global_voxels_inner": denominator, "global_j_negative_voxels": global_negative,
                    "global_j_zero_voxels": global_zero, "global_pct_j_nonpositive": round(global_pct, 8),
                    "global_j_min": round(jmin, 8),
                    "mask_voxels_inner": roi_count, "lung_j_negative_voxels": lung_negative,
                    "lung_j_zero_voxels": lung_zero, "lung_pct_j_negative": round(100*lung_negative/roi_count, 8),
                    "lung_pct_j_nonpositive": round(100*(lung_negative+lung_zero)/roi_count, 8),
                    "voxel_volume_mm3": round(voxel_volume, 7), "lung_foyers_6connexes": components,
                    "largest_foyer_voxels": largest_voxels, "largest_foyer_mm3": round(largest_voxels*voxel_volume, 5),
                    "axial16_z_0_based": joined(z), "axial16_jneg_by_slice": joined(axial_count),
                    "axial16_z_hit": joined(z[axial_count>0]), "axial16_n_hit": int(np.count_nonzero(axial_count)),
                    "axial16_foyers_hit": visible_components, "largest_foyer_axial16_z_hit": joined(z[largest_per_slice>0]),
                    "largest_foyer_axial16_n_hit": int(np.count_nonzero(largest_per_slice)),
                    "largest_foyer_axial16_jneg_by_slice": joined(largest_per_slice),
                    "csv_global_pct_match_4dec": csv_pct_ok, "csv_tre_match_4dec": csv_tre_ok,
                    "csv_jmin_match_4dec": csv_jmin_ok,
                })
            print(f"{case} · 5 champs vérifiés · masque identique à la recréation : {equivalent}", flush=True)

    assert len(rows) == 50 and nifti_count == 100
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == csv_hash
    table = out / "audit_ptvreg_50.csv"
    with table.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table.with_suffix(".tmp").replace(table)

    summary_data = {
        "method": {"border_voxels_each_face": BORDER, "mask": "10 masks stored in registration/archives_anciens_scripts/masques",
                   "component_connectivity":6, "axial_sampling":"rint(linspace(0, Nz-1, 16)), indices zero-based",
                   "jacobian":"pTVreg voxel coordinates; finite differences from relance_recalage.py",
                   "mask_rebuild_code": "registration/creer_masques.py"},
        "masks": checks, "checked_nifti_headers": nifti_count, "whole_cohort":summary(rows),
        "settings":{v.replace("_","/"):summary([r for r in rows if r["iterations"]==v.replace("_","/")]) for v in settings},
        "csv_matches_4dec":{"global_pct":sum(r["csv_global_pct_match_4dec"] for r in rows),
                            "tre_mean":sum(r["csv_tre_match_4dec"] for r in rows),
                            "jmin":sum(r["csv_jmin_match_4dec"] for r in rows)},
        "sources_sha256":{"csv":csv_hash, "evaluation_py":hashlib.sha256((code/"relance_recalage.py").read_bytes()).hexdigest(),
                          "mask_py":hashlib.sha256((code/"creer_masques.py").read_bytes()).hexdigest(),
                          "audit_csv":hashlib.sha256(table.read_bytes()).hexdigest()},
        "elapsed_seconds":round(perf_counter()-start_time,2)
    }
    path=out/"bilan_ptvreg_50.json"
    path.with_suffix(".tmp").write_text(json.dumps(summary_data, indent=2)+"\n", encoding="utf-8")
    path.with_suffix(".tmp").replace(path)
    print(json.dumps({k:summary_data[k] for k in ("whole_cohort","settings","csv_matches_4dec","elapsed_seconds")},indent=2))

if __name__ == "__main__":
    main()
