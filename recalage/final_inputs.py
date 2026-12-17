"""Prepare native pTVreg data and calibrated local compressions on the station."""

import csv
import json

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from common import sha256, write_json
from explorateur_plis.station import local_field

SETTINGS = ("20_10_5", "25_14_6", "30_18_8", "40_25_12", "60_40_20")
TARGETS = (60, 120, 200, 300, 500, 900)
BORDER = (slice(5, -5),) * 3
# Pilot parameters. A calibration file fixes these before cases 3–10.
CALIBRATION = dict(
    seed=32026,
    radius_mm=[18, 28],
    strengths=[0.4, 5.0, 48],
    max_delta_mm=28,
    relative_tolerance=0.25,
    refinements=4,
    axes="balanced_permutation",
)


def det(flow):
    """Same float32 finite differences as the pTVreg audit, in XYZ index units."""
    a, b, c = np.gradient(flow[..., 0])
    d, e, f = np.gradient(flow[..., 1])
    g, h, i = np.gradient(flow[..., 2])
    a += 1
    e += 1
    i += 1
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def negative(flow, roi):
    mask = np.zeros_like(roi)
    zeros = 0
    for lo in range(0, roi.shape[2], 16):
        hi = min(lo + 16, roi.shape[2])
        start = max(0, lo - 1)
        block = det(flow[:, :, start : hi + 1])[:, :, lo - start : hi - start]
        if not np.isfinite(block).all():
            raise ValueError("Non-finite Jacobian")
        domain = roi[:, :, lo:hi]
        mask[:, :, lo:hi] = (block < 0) & domain
        zeros += int(np.count_nonzero((block == 0) & domain))
    return mask, zeros


def geometry(image):
    codes = nib.aff2axcodes(image.affine)
    axes = {
        name: next(i for i, code in enumerate(codes) if code in pair)
        for name, pair in [("axial", "SI"), ("coronal", "AP")]
    }
    return dict(shape=list(image.shape), affine=image.affine.tolist(), codes=list(codes), axes=axes)


def fold_stats(mask, zeros, denominator, affine):
    labels, count = ndi.label(mask)
    voxels = int(mask.sum())
    volume = float(abs(np.linalg.det(affine[:3, :3])))
    largest = np.zeros_like(mask)
    morphology = None
    if count:
        winner = int(np.bincount(labels[mask]).argmax())
        largest = labels == winner
        points = np.argwhere(largest)
        sizes = (np.ptp(points, axis=0) + 1) * nib.affines.voxel_sizes(affine)
        morphology = dict(
            center_xyz=points.mean(axis=0).tolist(),
            center_ras_mm=nib.affines.apply_affine(affine, points.mean(axis=0)).tolist(),
            box_mm=sizes.tolist(),
            aspect=float(max(sizes) / min(sizes)),
            fill=float(len(points) * volume / np.prod(sizes)),
        )

    def slices(x):
        return [
            np.flatnonzero(np.any(x, axis=tuple(j for j in range(3) if j != i))).tolist()
            for i in range(3)
        ]

    return dict(
        j_negative=voxels,
        j_zero=zeros,
        denominator=denominator,
        fraction=voxels / denominator,
        components=count,
        largest_mm3=float(largest.sum()) * volume,
        morphology=morphology,
        hit=slices(mask),
        largest_hit=slices(largest),
        visibility="pending_visual_review",
    )


def read_grid(path, fixed, shape):
    image = nib.load(path)
    if image.shape != shape or not np.allclose(image.affine, fixed.affine, atol=1e-4):
        raise ValueError(f"Unexpected grid: {path}")
    return image.get_fdata(dtype=np.float32)


def resample(moving, flow, box):
    indices = np.ogrid[box]
    coords = np.stack([indices[i].astype(np.float32) + flow[..., i] for i in range(3)])
    return ndi.map_coordinates(moving, coords, order=1, mode="nearest")


def reprojection(moving, flow):
    result = np.empty(flow.shape[:3], np.float32)
    for lo in range(0, result.shape[2], 16):
        box = (
            slice(0, result.shape[0]),
            slice(0, result.shape[1]),
            slice(lo, min(lo + 16, result.shape[2])),
        )
        result[box] = resample(moving, flow[box], box)
    return result


def compression_candidates(roi, flow, affine, moving_affine, case, config):
    """Search on local patches. Keep the same centre, radii and axis within each series."""
    spacing = nib.affines.voxel_sizes(affine)
    basis = affine[:3, :3] / spacing
    inv = np.linalg.inv(moving_affine[:3, :3])
    rng = np.random.default_rng(config["seed"] + case)
    schedule = np.random.default_rng(config["seed"])
    rank = int(schedule.permutation(10)[case - 1])
    axes = schedule.permutation(3)
    reverse_axes = schedule.integers(2, size=10)[case - 1]
    voxel_volume = abs(np.linalg.det(affine[:3, :3]))
    eligible = np.argwhere(
        ndi.distance_transform_edt(roi, sampling=spacing) >= config["radius_mm"][0]
    )
    if not len(eligible):
        raise ValueError("No eligible intrapulmonary centre")
    centers = []
    empty = np.broadcast_to(np.float32(0), flow.shape).transpose(2, 1, 0, 3)
    for site in range(2):
        selected = None
        for _ in range(400):
            center = eligible[rng.integers(len(eligible))]
            if any(np.linalg.norm((center - c) * spacing) < 35 for c in centers):
                continue
            radii = rng.uniform(*config["radius_mm"], size=3)
            axis = axes[(rank * 2 + (1 - site if reverse_axes else site)) % 3]
            cuts, delta, support, peak = local_field(
                empty, center[::-1], radii[::-1], 1.0, 2 - axis, spacing[::-1], basis
            )
            box = cuts[::-1]
            if not np.all(roi[box][support.transpose(2, 1, 0)]):
                continue
            delta = (delta.transpose(2, 1, 0, 3) @ inv.T).astype(np.float32)
            selected = (center, radii, axis, box, delta, peak)
            break
        if selected is None:
            yield site, None, []
            continue
        center, radii, axis, box, delta, peak = selected
        centers.append(center)
        start, stop, steps = config["strengths"]

        def measure(strength):
            patch = flow[box] + strength * delta
            neg = det(patch) < 0
            labels, n = ndi.label(neg & roi[box])
            size = np.bincount(labels[labels > 0]).max() * voxel_volume if n else 0.0
            return float(size)

        samples = {
            float(s): measure(s)
            for s in np.linspace(start, min(stop, config["max_delta_mm"] / peak), steps)
        }
        for target in (0, *TARGETS):
            for _ in range(config["refinements"]):
                ordered = sorted(samples.items())
                brackets = [
                    (b - a, a, b) for (a, x), (b, y) in zip(ordered, ordered[1:]) if x <= target < y
                ]
                if not brackets:
                    break
                _, lo, hi = min(brackets)
                # Measure a denser grid directly, without assuming interpolated fold volumes.
                samples.update({float(s): measure(s) for s in np.linspace(lo, hi, 6)[1:-1]})
        ordered = sorted(samples.items())
        info = dict(
            center=center.tolist(),
            center_ras_mm=nib.affines.apply_affine(affine, center).tolist(),
            radii_mm=radii.tolist(),
            axis=int(axis),
            samples=ordered,
            max_at_unit_mm=peak,
        )
        output = []
        previous = 0.0
        for target in (0, *TARGETS):
            if target == 0:
                eligible_strengths = [s for s, size in ordered if size == 0]
                strength = max(eligible_strengths, default=None)
            else:
                valid = [
                    (abs(size - target), s) for s, size in ordered if size > 0 and s > previous
                ]
                error, strength = min(valid, default=(float("inf"), None))
                if error / target > config["relative_tolerance"]:
                    strength = None
            if strength is not None:
                output.append((target, strength, box, flow[box] + strength * delta))
                previous = strength
        yield site, info, output


def prepare_case(source, output, case, audited, config):
    case_name = f"Case{case}"
    root = output / case_name
    root.mkdir(parents=True, exist_ok=True)
    fixed_file = source / "data" / case_name / "T00.nii.gz"
    moving_file = fixed_file.with_name("T50.nii.gz")
    fixed, mobile = nib.load(fixed_file), nib.load(moving_file)
    if not np.isfinite(fixed.get_fdata(dtype=np.float32)).all():
        raise ValueError(f"Invalid T00: {case_name}")
    mask_file = source / "archives_anciens_scripts/masques" / f"{case_name}_T00_mask.nii.gz"
    mask = read_grid(mask_file, fixed, fixed.shape)
    if not np.isin(mask, [0, 1]).all():
        raise ValueError(f"Nonbinary lung mask: {case_name}")
    roi = np.zeros(fixed.shape, bool)
    roi[BORDER] = mask[BORDER] > 0
    denominator = int(roi.sum())
    if not denominator:
        raise ValueError(f"Empty lung mask: {case_name}")
    points = source / "data/landmarks" / case_name
    p, q = (np.loadtxt(points / f"{phase}.txt") - 1 for phase in ("T00", "T50"))
    if p.shape != (300, 3) or q.shape != p.shape or not np.isfinite([p, q]).all():
        raise ValueError(f"Invalid landmark pair: {case_name}")
    q_mm = nib.affines.apply_affine(mobile.affine, q)
    rows, calibration = {}, []
    geom = geometry(fixed)
    for name in SETTINGS:
        folder = source / "results_variantes" / f"serie_v2_masque_i{name}" / case_name
        image_path = folder / "T50_registered.nii.gz"
        flow_path = folder / "flow.nii.gz"
        registered = read_grid(image_path, fixed, fixed.shape)
        flow = read_grid(flow_path, fixed, fixed.shape + (3,))
        if not np.isfinite(registered).all():
            raise ValueError(f"Invalid resampled CT: {image_path}")
        u = np.column_stack(
            [ndi.map_coordinates(flow[..., c], p.T, order=1, mode="nearest") for c in range(3)]
        )
        error = np.linalg.norm(nib.affines.apply_affine(mobile.affine, p + u) - q_mm, axis=1)
        neg, zeros = negative(flow, roi)
        stats = fold_stats(neg, zeros, denominator, fixed.affine)
        prior = audited[case, name]
        axis = geom["axes"]["axial"]
        axial = np.rint(np.linspace(0, fixed.shape[axis] - 1, 16)).astype(int)
        if (
            abs(error.mean() - float(prior["tre_mean_mm"])) > 0.000006
            or stats["j_negative"] != int(prior["lung_j_negative_voxels"])
            or stats["denominator"] != int(prior["mask_voxels_inner"])
            or stats["j_zero"] != int(prior["lung_j_zero_voxels"])
            or np.intersect1d(axial, stats["hit"][axis]).size != int(prior["axial16_n_hit"])
            or np.intersect1d(axial, stats["largest_hit"][axis]).size
            != int(prior["largest_foyer_axial16_n_hit"])
        ):
            raise ValueError(f"Audit mismatch: {case_name}, {name}")
        rows[name] = dict(
            path=str(image_path),
            source="ptvreg",
            tre=float(error.mean()),
            tre_p95=float(np.percentile(error, 95)),
            flow_sha256=sha256(flow_path),
            **stats,
        )
        if name != SETTINGS[1]:
            continue
        if stats["j_negative"]:
            raise ValueError(f"Folded control: {case_name}")
        original = mobile.get_fdata(dtype=np.float32)
        witness = reprojection(original, flow)
        difference = np.abs(witness - registered)
        replay = dict(
            mean_abs_hu=float(difference.mean()),
            p99_abs_hu=float(np.percentile(difference, 99)),
            max_abs_hu=float(difference.max()),
            fixed_moving_affines_equal=bool(np.allclose(fixed.affine, mobile.affine)),
        )
        # pTVreg saves flow at 0.01 voxel precision after rendering the original output.
        if replay["p99_abs_hu"] > 12 or replay["mean_abs_hu"] > 1.5:
            raise ValueError(
                f"T50 reprojection did not reproduce the control: {case_name}, {replay}"
            )
        del difference
        save_ct(root / "control.nii.gz", witness, fixed.affine)
        rows["control"] = {
            **rows[name],
            "path": str(root / "control.nii.gz"),
            "source": "compression",
            "replay": replay,
        }
        voxel_volume = abs(np.linalg.det(fixed.affine[:3, :3]))
        for site, info, selected in compression_candidates(
            roi, flow, fixed.affine, mobile.affine, case, config
        ):
            achieved = []
            for target, strength, box, patch in selected:
                new_negative = np.zeros_like(roi)
                j = det(patch)
                new_negative[box] = (j < 0) & roi[box]
                local_zeros = int(np.count_nonzero((j == 0) & roi[box]))
                local_zeros -= int(np.count_nonzero((det(flow[box]) == 0) & roi[box]))
                measured = fold_stats(new_negative, zeros + local_zeros, denominator, fixed.affine)
                if abs(measured["largest_mm3"] - target) > max(
                    voxel_volume * 0.01, config["relative_tolerance"] * target
                ):
                    raise ValueError("Full-field measurement disagrees with patch search")
                changed = witness.copy()
                changed[box] = resample(original, patch, box)
                key = f"s{site}_v{target}"
                path = root / f"{key}.nii.gz"
                save_ct(path, changed, fixed.affine)
                rows[key] = dict(
                    path=str(path),
                    source="compression",
                    site=site,
                    target_mm3=target,
                    center=info["center"],
                    strength=strength,
                    delta_mm=strength * info["max_at_unit_mm"],
                    error_mm3=measured["largest_mm3"] - target,
                    **measured,
                )
                achieved.append(target)
            calibration.append(
                dict(
                    site=site,
                    geometry=info,
                    achieved=achieved,
                    missing=sorted(set((0, *TARGETS)) - set(achieved)),
                )
            )
    result = dict(
        case=case,
        fixed=str(fixed_file),
        geometry=geom,
        mask_sha256=sha256(mask_file),
        calibration=calibration,
        settings=config,
        variants=rows,
    )
    write_json(root / "case.json", result)
    return result


def save_ct(path, data, affine):
    temporary = path.with_name(f"tmp-{path.name}")
    nib.save(nib.Nifti1Image(data, affine), temporary)
    temporary.replace(path)


def prepare(source, output, audit, cases, config):
    with audit.open(encoding="utf-8-sig", newline="") as handle:
        audited = {
            (int(r["patient"]), r["iterations"].replace("/", "_")): r
            for r in csv.DictReader(handle)
        }
    for case in cases:
        path = output / f"Case{case}" / "case.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8"))["settings"] != config:
                raise ValueError(f"Calibration changed. Use a new output directory: {path}")
            continue
        result = prepare_case(source.resolve(), output.resolve(), case, audited, config)
        print(f"Case{case}: {len(result['variants'])} validated volumes", flush=True)
