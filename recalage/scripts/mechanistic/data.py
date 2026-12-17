"""Corpus mécaniste apparié, dérivé des préparations DIR-Lab sur la station."""

from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from common import digest, read_json, sha256, write_json
from embedding_benchmark import load_plan, source_hashes
from final_inputs import det
from final_manifest import DIRLAB_DISPLAY_CODES
from scripts.mechanistic.geometry import (
    Panel,
    factorial_deformation,
    pull_landmarks,
    visible_correspondences,
)
from scripts.mechanistic.pixels import intensity_summary, pixel_vector
from scripts.mechanistic.storage import atomic_npz, bind, save_panel

PLANES = ("axial", "coronal")
PREPARE_VERSION = 1


def plans(case, args):
    part = "pilot" if case < 3 else "exploratory"
    values = Namespace(partition=part, manifest=args.manifest, companion=args.companion,
                       bank=args.bank, strong_bank=args.strong_bank, masks=args.masks)
    return load_plan(values)


def affine_for(source, case):
    source._select_case(case)
    data = source._data(case)
    return {**data["geometry"], "display_codes": list(DIRLAB_DISPLAY_CODES)}


class Corpus:
    def __init__(self, path, case):
        self.path, self.case = path, case
        self.rows = []

    def add(self, meta, frames):
        key = digest([self.case, meta["task"], meta["family"], meta["regime"],
                      meta["format"], meta["variant"], meta["parent"], [f["index"] for f in frames]])
        arrays, descriptors = {}, []
        for i, frame in enumerate(frames):
            image = frame["candidate"]
            ref = frame["reference"]
            if frame["roi"].shape != (image.height, image.width):
                raise ValueError("Masque de poumon et panneau incompatibles")
            for name in ("roi", "focus", "fold", "pixel_candidate", "pixel_reference"):
                if frame.get(name) is not None:
                    arrays[f"{i}_{name}"] = frame[name]
            descriptor = {k: v for k, v in frame.items() if k not in (
                "candidate", "reference", "roi", "focus", "fold", "pixel_candidate", "pixel_reference")}
            descriptor["candidate"] = save_panel(self.path, image)
            descriptor["reference"] = save_panel(self.path, ref) if ref is not None else None
            descriptor["has_fold"] = bool(frame.get("fold") is not None and frame["fold"].any())
            descriptors.append(descriptor)
        path = self.path / "targets" / key[:2] / (key + ".npz")
        content = atomic_npz(path, arrays, compress=True)
        self.rows.append(dict(key=key, case=self.case, **meta, frames=descriptors,
                              target=path.relative_to(self.path).as_posix(), target_sha256=content))


def one_frame(geometry, img, ref, roi, focus, fold, raw1, raw2, raw_roi, *, landmarks=()):
    return dict(candidate=img, reference=ref, roi=roi, focus=focus, fold=fold,
                geometry=[geometry.metadata()], index=geometry.index, landmarks=list(landmarks),
                native_scores=intensity_summary(raw1, raw2, raw_roi, 1200),
                panel_scores=intensity_summary(img, ref, roi, 255),
                pixel_candidate=pixel_vector((raw1+1000)/1200, raw_roi),
                pixel_reference=pixel_vector((raw2+1000)/1200, raw_roi))


def faithful_frames(spec, source, frames, landmarks, *, align):
    """Rejoue les fichiers exacts du message. Les masques suivent les tuiles documentées."""
    row = source.rows[spec["row_id"]]
    witness = source.rows[spec["control_row_id"]] if not align else None
    order = [list(range(len(frames)))] if row["mosaic"] else [[i] for i in range(len(frames))]
    result = []
    for file_index, indices in enumerate(order):
        f = row["files"][file_index]
        candidate = source._png(f["file"], f["sha256"])
        ref = None
        if witness:
            w = witness["files"][file_index]
            ref = source._png(w["file"], w["sha256"])
        frame = dict(candidate=candidate, reference=ref, index=[frames[i]["index"] for i in indices],
                     geometry=[frames[i]["geometry"][0] for i in indices],
                     source_png_sha256=f["sha256"], landmarks=[p for i in indices for p in landmarks[i]],
                     reference_source_png_sha256=w["sha256"] if witness else None)
        for k in ("roi", "focus", "fold", "pixel_candidate", "pixel_reference"):
            frame[k] = np.concatenate([frames[i][k] for i in indices], axis=1)
        frame["native_scores"] = mean_fields([frames[i]["native_scores"] for i in indices])
        frame["panel_scores"] = mean_fields([frames[i]["panel_scores"] for i in indices])
        result.append(frame)
    return result


def mean_fields(values):
    return {key: float(np.mean([x[key] for x in values if x[key] is not None]))
            if any(x[key] is not None for x in values) else None for key in values[0]}


def plane_positions(spec, source, points, count):
    ax = source._data(spec["case"])["geometry"]["axes"][spec["orientation"]]
    all_indices = spec["indices"]
    # Rank by the T00 reference landmarks only. Spread ties across the stack.
    ranked = sorted(all_indices, key=lambda i: (-int((np.abs(points[:, ax] - i) <= .5).sum()),
                                                abs(i - np.median(all_indices)), i))
    return set(ranked[:count])


def read_landmarks(registration, case):
    root = Path(registration) / "data/landmarks" / f"Case{case}"
    p, q = (np.loadtxt(root / f"{phase}.txt", dtype=float) - 1 for phase in ("T00", "T50"))
    if p.shape != (300, 3) or q.shape != p.shape or not np.isfinite([p, q]).all():
        raise ValueError(f"Repères DIR-Lab incohérents pour Case{case}")
    return p, q


def alignment(corpus, specs, sources, config, registration):
    case = corpus.case
    p, q = read_landmarks(registration, case)
    grouped = defaultdict(list)
    for spec in specs:
        grouped[spec["variant"]].append(spec)
    for variant, group in grouped.items():
        base = sources[group[0]["source_manifest_sha256"]]
        base._select_case(case)
        data = base._data(case)
        info = data["variants"][variant]
        flow_path = Path(info["path"]).with_name("flow.nii.gz")
        if base._hash(flow_path) != info["flow_sha256"]:
            raise ValueError(f"Champ pTVreg modifié pour Case{case} {variant}")
        mobile = nib.load(Path(data["fixed"]).with_name("T50.nii.gz"))
        raw = base._grid(flow_path, base.fixed.shape + (3,)).get_fdata(dtype=np.float32)
        errors, mapped, valid, inverse_residual = pull_landmarks(raw, p, q, mobile.affine)
        del raw
        if not np.isclose(errors.mean(), info["tre"], rtol=0, atol=6e-6):
            raise ValueError(f"TRE globale différente de l'audit pTVreg pour Case{case} {variant}")
        for spec in group:
            source = sources[spec["source_manifest_sha256"]]
            geom = affine_for(source, case)
            row = source.rows[spec["row_id"]]
            faithful = spec["format"] == "mosaic3"
            selected = None if faithful else plane_positions(spec, source, p, config["alignment_slices_per_plane"])
            frames, lm = [], []
            t00, warped = source._volume("fixed"), source._volume(variant)
            for s in source.slices(spec, selected_indices=selected):
                panel = Panel.create(geom, spec["orientation"], s["index"])
                visible = visible_correspondences(panel, p, mapped, errors, valid, config["landmark_half_slice_voxels"])
                native_roi = panel.native(source.lung, False)
                frames.append(one_frame(
                    panel, s["candidate"], s["reference"], s["roi"], s["roi"], np.zeros_like(s["roi"]),
                    panel.native(warped), panel.native(t00), native_roi, landmarks=visible,
                ))
                lm.append(visible)
            if faithful:
                options = [(spec["format"], faithful_frames(spec, source, frames, lm, align=True),
                            [m for f in lm for m in f], None)]
            else:
                options = [("coupe16", [f], visible, f["index"])
                           for f, visible in zip(frames, lm, strict=True)]
            for fmt, panels, visible, index in options:
                found = {m["id"]: m["tre_mm"] for m in visible}
                if faithful:
                    family, regime = "ptvreg", "vlm_native"
                else:
                    family, regime = "ptvreg", "controlled"
                meta = dict(task="alignment", family=family, regime=regime, format=fmt,
                            variant=variant, orientation=spec["orientation"], label=None,
                            parent=[case, "T00_T50", spec["orientation"], index],
                            tre_global_mm=float(errors.mean()),
                            tre_visible_mm=float(np.mean(list(found.values())))
                            if len(found) >= config["minimum_visible_landmarks"] else None,
                            n_visible=len(found), n_inverse_valid=int(valid.sum()),
                            inverse_p95_mm=float(np.percentile(inverse_residual, 95)),
                            visible_tre_status="sufficient" if len(found) >= config["minimum_visible_landmarks"]
                            else "insufficient_visible_landmarks",
                            vlm_id=row["id"] if faithful else None, vlm_control_id=None,
                            source_vlm_id=row["id"], source_partition=spec["partition"])
                corpus.add(meta, panels)


def bank_measurement(source, spec, config):
    _, support, raw, delta = source._site(spec["site"])
    m = source._data(spec["case"])["variants"][spec["variant"]]
    strength = float(m.get("strength", 0))
    values = det(raw + strength * delta)[support]
    motion = delta[support] * strength
    mobile = nib.load(Path(source._data(spec["case"])["fixed"]).with_name("T50.nii.gz"))
    mm = np.linalg.norm(motion @ mobile.affine[:3, :3].T, axis=1)
    voxvol = abs(np.linalg.det(source.fixed.affine[:3, :3]))
    return dict(fold_mm3=float(m["j_negative"] * voxvol), fold_fraction=float(spec["fraction"]),
                fold_fraction_domain="pulmonary_mask", j_min=float(values.min()),
                j_p05=float(np.quantile(values, .05)), j_negative_integral=float(np.maximum(-values, 0).sum() * voxvol),
                rms_displacement_mm=float(np.sqrt(np.mean(mm**2))), max_displacement_mm=float(mm.max()),
                ambiguous_voxels=int((np.abs(values) <= config["jacobian_tolerance"]).sum()))


def real_folds(corpus, specs, sources, config):
    for spec in specs:
        faithful = spec["format"] == "mosaic3"
        if not faithful and (not spec["format"].startswith("focus3") or
                             spec["target_mm3"] not in config["fold_targets_controlled_mm3"]):
            continue
        source = sources[spec["source_manifest_sha256"]]
        geom = affine_for(source, spec["case"])
        row = source.rows[spec["row_id"]]
        site = source._data(spec["case"])["calibration"][spec["site"]]["geometry"]
        metrics = bank_measurement(source, spec, config)
        center = site["center"]
        ax = geom["axes"][spec["orientation"]]
        selected = None if faithful else {min(spec["indices"], key=lambda i: (abs(i - center[ax]), i))}
        frames = []
        t00, warped = source._volume("control"), source._volume(spec["variant"])
        for s in source.slices(spec, selected_indices=selected):
            panel = Panel.create(geom, spec["orientation"], s["index"], center=row["center"])
            lung = panel.render(panel.native(source.lung, False), mask=True)
            frames.append(one_frame(
                panel, s["candidate"], s["reference"], lung, s["roi"], s["jac_negative"],
                panel.native(warped), panel.native(t00), panel.native(source.lung, False),
            ))
        if faithful:
            frames = faithful_frames(spec, source, frames, [[] for _ in frames], align=False)
        hit = any(f["fold"].any() for f in frames)
        kind = ("positive" if metrics["fold_mm3"] > 0 else
                "witness" if spec["variant"] == "control" else
                "ambiguous" if metrics["ambiguous_voxels"] else "hard_negative")
        label = kind if kind != "positive" or hit else "off_plane"
        corpus.add(dict(task="folds", family="ptvreg_compression", format=spec["format"],
                        regime="vlm_native" if faithful else "controlled", orientation=spec["orientation"],
                        variant=spec["variant"], parent=[spec["case"], spec["site"], spec["orientation"]],
                        site=spec["site"], label=label, label_3d=kind, target_mm3=spec["target_mm3"],
                        nominal_diameter_mm=2 * min(site["radii_mm"]),
                        nominal_amplitude_mm=None, metrics=metrics, vlm_id=row["id"] if faithful else None,
                        vlm_control_id=spec["control_row_id"] if faithful else None,
                        source_partition=spec["partition"], source_vlm_id=row["id"]), frames)


def factorial(corpus, source, config):
    case = corpus.case
    geom = affine_for(source, case)
    volume = source._volume("fixed")
    spacing = nib.affines.voxel_sizes(np.asarray(geom["affine"]))
    data = source._data(case)
    for site_id, site in enumerate(data["calibration"]):
        center = np.asarray(site["geometry"]["center"], dtype=int)
        rng = np.random.default_rng(np.random.SeedSequence((config["seed"], case, site_id)))
        orientation = PLANES[(case + site_id) % 2]
        axis = geom["axes"][orientation]
        driver = int(rng.choice([i for i in range(3) if i != axis]))
        index = int(center[axis])
        lung = np.take(source.lung, index, axis=axis).T
        original = np.take(volume, index, axis=axis).T
        # A fixed crop based on the displayed lung extent, independent of the perturbation.
        xy = np.argwhere(lung)[:, ::-1]
        fixed_center = center.copy()
        fixed_center[[0, 3-axis]] = (np.min(xy, axis=0) + np.max(xy, axis=0)) // 2
        for diameter in config["factorial_diameters_mm"]:
            for amplitude in config["factorial_amplitudes_mm"]:
                for variant in ("sham", "compress", "expand", "shear"):
                    plane, truth, support, measured = factorial_deformation(
                        volume, source.lung, center, axis, driver, diameter, amplitude, variant, spacing,
                        config["jacobian_tolerance"],
                    )
                    arms = [("plein_champ", None, 128, False)]
                    if [diameter, amplitude] in config["factorial_crop_cells"]:
                        arms.extend([("zoom_oracle_128mm", center, 128, True),
                                     ("zoom_oracle_64mm", center, 64, True),
                                     ("crop_fixe_128mm", fixed_center, 128, False)])
                    for fmt, location, fov, oracle in arms:
                        panel = Panel.create(geom, orientation, index, center=location, fov=fov)
                        fold = panel.render(panel.crop(truth, False), mask=True)
                        roi_native, focus_native = panel.crop(lung, False), panel.crop(support, False)
                        roi, focus = panel.render(roi_native, mask=True), panel.render(focus_native, mask=True)
                        raw1, raw2 = panel.crop(plane, -1024), panel.crop(original, -1024)
                        metrics = {**measured, "fold_fraction_domain": "generated_support_in_lung",
                                   "diameter_native_pixels": [float(diameter / spacing[i]) for i in panel.axes],
                                   "diameter_panel_pixels": (diameter / panel.pitch).tolist(),
                                   "fold_area_panel_px": int(fold.sum())}
                        label = measured["label_3d"]
                        if label == "positive" and not fold.any():
                            label = "off_plane"
                        frame = one_frame(panel, panel.render(raw1), panel.render(raw2), roi, focus, fold,
                                          raw1, raw2, roi_native)
                        corpus.add(dict(task="folds", family="factorial", regime="controlled", format=fmt,
                                        variant=variant, orientation=orientation,
                                        parent=[case, site_id, diameter, amplitude, orientation],
                                        site=site_id, label=label, label_3d=measured["label_3d"],
                                        variant_seed=[config["seed"], case, site_id],
                                        nominal_diameter_mm=diameter, nominal_amplitude_mm=amplitude,
                                        target_mm3=None, metrics=metrics, oracle_crop=oracle,
                                        vlm_id=None, vlm_control_id=None, source_partition=None,
                                        source_vlm_id=None), [frame])


def prepare_dataset(args, config, fingerprint):
    root = args.output / "dataset"
    root.mkdir(parents=True, exist_ok=True)
    cases = config["pilot_cases"] + config["test_cases"]
    if args.cases:
        cases = sorted(set(args.cases))
    for phase in ("pilot", "exploratory"):
        cases_here = [c for c in cases if (c < 3) == (phase == "pilot")]
        if not cases_here:
            continue
        rows, sources, stamps = plans(cases_here[0], args)
        bind(root / f"source-{phase}.json", dict(manifests=stamps, version=PREPARE_VERSION,
                                               fingerprint=fingerprint))
        for case in cases_here:
            path = root / "cases" / f"{case:02}.json"
            if path.exists():
                if read_json(path)["fingerprint"] != fingerprint:
                    raise ValueError(f"Le protocole du cas {case} a changé")
                continue
            selected = [s for s in rows if s["case"] == case and s["format"] in (
                "mosaic3", "series16", "focus3_full", "focus3_128mm")]
            existing = [s for s in selected if s["experiment"] == "alignment" or s["format"] == "mosaic3"
                        or (s["format"].startswith("focus3") and s["target_mm3"] in config["fold_targets_controlled_mm3"])]
            sources_hash = source_hashes(sources, existing)
            corpus = Corpus(root, case)
            alignment(corpus, [s for s in existing if s["experiment"] == "alignment"],
                      sources, config, args.registration)
            real_folds(corpus, [s for s in existing if s["experiment"] == "folds"], sources, config)
            factorial(corpus, sources[stamps[0]], config)
            if len({r["key"] for r in corpus.rows}) != len(corpus.rows):
                raise ValueError(f"Exemple en double pour le cas {case}")
            lm = Path(args.registration) / "data/landmarks" / f"Case{case}"
            write_json(path, dict(case=case, fingerprint=fingerprint, source_sha256=sources_hash,
                                  landmarks_sha256={p: sha256(lm / f"{p}.txt") for p in ("T00", "T50")},
                                  rows=corpus.rows))
            for source in sources.values():
                source.clear()
            print(f"Cas {case} préparé, {len(corpus.rows)} exemples", flush=True)
    files = [root / "cases" / f"{case:02}.json" for case in cases]
    meta = dict(fingerprint=fingerprint, cases={str(c): sha256(f) for c, f in zip(cases, files, strict=True)})
    bind(root / "manifest.json", meta)
    return read_dataset(root)


def read_dataset(root):
    manifest = read_json(root / "manifest.json")
    rows = []
    for case, stamp in manifest["cases"].items():
        path = root / "cases" / f"{int(case):02}.json"
        if sha256(path) != stamp:
            raise ValueError(f"Manifeste patient modifié {case}")
        rows.extend(read_json(path)["rows"])
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Manifeste vide ou ambigu")
    return rows, manifest
