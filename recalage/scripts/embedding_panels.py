"""Pair the exact pTVreg PNG panels, native HU and independent spatial masks."""

import hashlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from common import digest, read_json, sha256
from final_inputs import BORDER, SETTINGS, det
from final_manifest import DIRLAB_DISPLAY_CODES, GRAY, RENDER_VERSION, native_panel
from final_placement import EXCLUDED_POSTERIOR_Y
from final_severity import site_displacement


def _view(row):
    return (row["case"], row["orientation"], row["window"], tuple(row["indices"]),
            tuple(row["center"] or ()), row["mosaic"])


def plan_series(manifest, cases, experiments=("alignment", "folds")):
    """Keep the frozen core, the ordered 16-image alignment arm, curves and paired zooms."""
    if manifest.get("render_version") != RENDER_VERSION:
        raise ValueError("Le manifeste doit utiliser l’orientation DIR-Lab corrigée")
    cases, experiments = set(cases), set(experiments)
    if not experiments <= {"alignment", "folds"}:
        raise ValueError(f"Unknown experiments: {experiments}")
    rows = [r for r in manifest["rows"] if r["case"] in cases and r["window"] == GRAY]
    if cases != {r["case"] for r in rows}:
        raise ValueError("Patient absent du manifeste")
    separate = {(_view(r), r["variant"]): r["id"] for r in rows
                if r["layout"] == "separate" and r["tagged"] and not r["rubric"]}
    controls = {(_view(r), r["site"]): r for r in rows
                if r["variant"] == "control" and r["layout"] == "single"
                and {"curve", "zoom"}.intersection(r["blocks"])}
    planned = {}

    def add(row, experiment, fmt, site=None, control=None):
        m = row["reference"][0]
        series_id = digest([experiment, fmt, row["id"], site])
        planned[series_id] = dict(
            series_id=series_id, row_id=row["id"], control_row_id=control and control["id"],
            experiment=experiment, case=row["case"], partition=row["partition"],
            variant=row["variant"], orientation=row["orientation"], format=fmt,
            indices=row["indices"], site=site, tre=m.get("tre") if experiment == "alignment" else None,
            fraction=m.get("fraction"), target_mm3=m.get("target_mm3"), largest_mm3=m.get("largest_mm3"),
            strength=m.get("strength"),
            vlm_layout=row["layout"], separate_row_id=separate.get((_view(row), row["variant"])),
        )

    for r in rows:
        blocks = r["blocks"]
        if r["layout"] == "ab":
            continue
        n = len(r["indices"])
        if r["layout"] == "fusion" and "alignment" in experiments:
            is_series16 = "density" in blocks and n == 16 and not r["mosaic"]
            if "core" not in blocks and not is_series16:
                continue
            if r["tagged"] or r["rubric"] or r["indices"] != sorted(set(r["indices"])):
                raise ValueError(f"Unexpected core/density condition {r['id']}")
            add(r, "alignment", "mosaic3" if r["mosaic"] else "series16")
        if ("folds" not in experiments or r["layout"] != "single" or r["variant"] == "control"
                or not {"curve", "zoom"}.intersection(blocks)):
            continue
        site = r["reference"][0]["site"]
        zoom = "zoom" in blocks
        fmt = ("focus3_128mm" if r["center"] is not None else "focus3_full") if zoom else (
            "mosaic3" if r["mosaic"] else "series16")
        control = controls.get((_view(r), site if zoom else None))
        if control is None:
            raise ValueError(f"Témoin apparié absent pour {r['id']}")
        add(control, "folds", fmt, site, control)
        add(r, "folds", fmt, site, control)

    # Reuse the same native candidate and witness across formats and orientations.
    return sorted(planned.values(), key=lambda s: (
        s["case"], s["experiment"], -1 if s["site"] is None else s["site"],
        s["variant"], s["orientation"], s["format"]))


def _project(plane_xy, geom, orientation, center=None, *, label=False):
    """Replicate native_panel geometry for one native XYZ slice (HU or labels)."""
    axis = geom["axes"][orientation]
    vertical = 1 if axis == 2 else 2
    spacing = nib.affines.voxel_sizes(np.asarray(geom["affine"]))
    plane = plane_xy.T  # X goes right, Y goes down in axial and Z goes down in coronal.
    if center is not None:
        size = [round(128 / spacing[i]) for i in (vertical, 0)]
        fill = False if label else -1024.0
        canvas = np.full(size, fill, dtype=plane.dtype)
        src, dst = [], []
        for n, length, i in zip(plane.shape, size, (vertical, 0), strict=True):
            low = int(center[i]) - length // 2
            a, b = max(low, 0), min(n, low + length)
            src.append(slice(a, b))
            dst.append(slice(a - low, b - low))
        canvas[tuple(dst)] = plane[tuple(src)]
        plane = canvas
    h, w = np.asarray(plane.shape) * spacing[[vertical, 0]]
    factor = 512 / max(w, h)
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    resized = Image.fromarray(plane).resize(
        size, Image.Resampling.NEAREST if label else Image.Resampling.BILINEAR)
    canvas = Image.new(resized.mode, (512, 512), 0 if label else -1024.0)
    canvas.paste(resized, ((512 - size[0]) // 2, (512 - size[1]) // 2))
    return np.asarray(canvas)


def _plane(volume, axis, index):
    return volume[:, :, index] if axis == 2 else volume[:, index, :]


class PanelSource:
    def __init__(self, manifest_path, bank, masks, strong_bank=None):
        self.manifest_path = Path(manifest_path)
        doc = read_json(self.manifest_path)
        if doc.get("render_version") != RENDER_VERSION:
            raise ValueError("Manifeste pTVreg antérieur à la correction d’orientation")
        self.rows = {r["id"]: r for r in doc["rows"]}
        if len(self.rows) != len(doc["rows"]):
            raise ValueError("Duplicate manifest ID")
        self.bank, self.masks = Path(bank), Path(masks)
        self.strong = Path(strong_bank) if strong_bank is not None else None
        self._file_hash = lru_cache(maxsize=None)(lambda path, stamp, size: sha256(path))
        self._data = lru_cache(maxsize=10)(self._read_case)
        self._png = lru_cache(maxsize=64)(self._read_png)
        self.clear()

    def clear(self):
        """Release native arrays and PNGs when switching sources on a small workstation."""
        self.patient = self.lung = self.fixed = None
        self._volume = lru_cache(maxsize=2)(self._load_ct)
        self._site = lru_cache(maxsize=2)(self._load_site)
        self._jac = lru_cache(maxsize=2)(self._jacobian_patch)
        self._png.cache_clear()

    def _hash(self, path):
        stat = Path(path).stat()
        return self._file_hash(path, stat.st_mtime_ns, stat.st_size)

    def _read_case(self, case):
        folder = f"Case{case}"
        data = read_json(self.bank / folder / "case.json")
        if data["case"] != case:
            raise ValueError(f"Wrong case bank: {folder}")
        if self.strong is not None:
            extra = self.strong / folder / "strong.json"
            if extra.exists():
                extension = read_json(extra)
                if (extension["case"] != case or extension["base_mask_sha256"] != data["mask_sha256"]
                        or set(extension["variants"]).intersection(data["variants"])):
                    raise ValueError(f"Incompatible strong bank: {folder}")
                data["variants"].update(extension["variants"])
        return data

    def _source_files(self, spec):
        case, variant = spec["case"], spec["variant"]
        d = self._data(case)
        yield self.bank / f"Case{case}" / "case.json", None
        yield self.masks / f"Case{case}_T00_mask.nii.gz", d["mask_sha256"]
        yield Path(d["fixed"]), None
        yield Path(d["variants"][variant]["path"]), None
        if spec["experiment"] == "folds":
            yield Path(d["fixed"]).with_name("T50.nii.gz"), None
            info = d["variants"][SETTINGS[1]]
            yield Path(info["path"]).with_name("flow.nii.gz"), info["flow_sha256"]
            yield Path(d["variants"]["control"]["path"]), None
            if d["variants"][variant].get("severity_extension"):
                yield self.strong / f"Case{case}" / "strong.json", None
        for ident in {spec["row_id"], spec["control_row_id"], spec["separate_row_id"]} - {None}:
            for f in self.rows[ident]["files"]:
                yield self.manifest_path.parent / f["file"], f["sha256"]

    def fingerprint(self, specs):
        """Verify and bind the actual bytes read, including native CT used only for NCC."""
        hashes = {str(self.manifest_path): self._hash(self.manifest_path)}
        for spec in specs:
            for path, expected in self._source_files(spec):
                actual = self._hash(path)
                if expected is not None and actual != expected:
                    raise ValueError(f"Source SHA-256 mismatch: {path}")
                hashes[str(path)] = actual
        return digest(hashes)

    def _grid(self, path, shape):
        image = nib.load(path)
        if tuple(image.shape) != tuple(shape) or not np.allclose(
                image.affine, self.fixed.affine, atol=1e-4, rtol=0):
            raise ValueError(f"Incompatible native grid: {path}")
        return image

    def _select_case(self, case):
        if self.patient == case:
            return
        self.clear()
        d = self._data(case)
        geom = d["geometry"]
        self.fixed = nib.load(d["fixed"])
        if (geom["axes"] != {"axial": 2, "coronal": 1}
                or list(self.fixed.shape) != geom["shape"]
                or not np.allclose(self.fixed.affine, geom["affine"], atol=1e-4, rtol=0)
                or list(nib.aff2axcodes(self.fixed.affine)) != geom["codes"]):
            raise ValueError(f"Unexpected DIR-Lab geometry for Case{case}")
        path = self.masks / f"Case{case}_T00_mask.nii.gz"
        if self._hash(path) != d["mask_sha256"]:
            raise ValueError(f"Source mask changed: Case{case}")
        mask = np.asarray(self._grid(path, self.fixed.shape).dataobj)
        if not np.isin(mask, [0, 1]).all():
            raise ValueError(f"Nonbinary lung mask: Case{case}")
        self.lung = np.zeros(mask.shape, bool)
        self.lung[BORDER] = mask[BORDER]
        if case in EXCLUDED_POSTERIOR_Y:
            self.lung[:, EXCLUDED_POSTERIOR_Y[case]:, :] = False
        self.denominator = int(self.lung.sum())
        self.patient = case

    def _load_ct(self, variant):
        d = self._data(self.patient)
        path = d["fixed"] if variant == "fixed" else d["variants"][variant]["path"]
        return self._grid(path, self.fixed.shape).get_fdata(dtype=np.float32, caching="unchanged")

    def _load_site(self, site):
        d = self._data(self.patient)
        g = d["calibration"][site]["geometry"]
        info = d["variants"][SETTINGS[1]]
        field_path = Path(info["path"]).with_name("flow.nii.gz")
        if self._hash(field_path) != info["flow_sha256"]:
            raise ValueError("Witness flow changed")
        flow = self._grid(field_path, self.fixed.shape + (3,))
        moving = nib.load(Path(d["fixed"]).with_name("T50.nii.gz"))
        box, delta, support, peak = site_displacement(flow, g, self.fixed.affine, moving.affine)
        if not np.all(self.lung[box][support]) or not np.isclose(peak, g["max_at_unit_mm"]):
            raise ValueError("Site geometry differs from compression bank")
        # Only the small native box is read from the compressed initial field.
        return box, support, np.asarray(flow.dataobj[box], dtype=np.float32), delta

    def _jacobian_patch(self, site, variant):
        box, support, raw, delta = self._site(site)
        if variant == "control":
            return np.zeros_like(support)
        strength = self._data(self.patient)["variants"][variant]["strength"]
        return (det(raw + strength * delta) < 0) & self.lung[box]

    def _read_png(self, relative, expected):
        path = self.manifest_path.parent / relative
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"PNG changed: {path}")
        with Image.open(BytesIO(payload)) as image:
            return image.convert("RGB")

    def _tile(self, r, pos):
        f = r["files"][0 if r["mosaic"] else pos]
        image = self._png(f["file"], f["sha256"])
        width = 512 * (len(r["indices"]) if r["mosaic"] else 1)
        if list(image.size) != f["size"] or image.size != (width, 512):
            raise ValueError(f"Unexpected panel dimensions: {r['id']}")
        if not r["mosaic"]:
            return image
        return image.crop((pos * 512, 0, (pos + 1) * 512, 512))

    def slices(self, spec, verify_render=False, selected_indices=None):
        case = spec["case"]
        self._select_case(case)
        d = self._data(case)
        row = self.rows[spec["row_id"]]
        m = row["reference"][0]
        orientation, variant = row["orientation"], row["variant"]
        axis = d["geometry"]["axes"][orientation]
        indices = row["indices"]
        if selected_indices is not None and not set(selected_indices).issubset(indices):
            raise ValueError(f"Coupes demandées absentes du manifeste {row['id']}")
        spacing = nib.affines.voxel_sizes(self.fixed.affine)
        if (row["slice_axis"] != axis or tuple(row["display_codes"]) != DIRLAB_DISPLAY_CODES
                or row["direction"] != DIRLAB_DISPLAY_CODES[axis] or row["window"] != GRAY
                or row["mask_sha256"] != d["mask_sha256"] or m["denominator"] != self.denominator
                or indices != sorted(set(indices)) or min(indices) < 0
                or max(indices) >= self.fixed.shape[axis]
                or not np.allclose(np.array(indices) * spacing[axis], row["positions_mm"])):
            raise ValueError(f"Manifest/grid mismatch: {row['id']}")
        fold = spec["experiment"] == "folds"
        reference_ct = self._volume("control" if fold else "fixed")
        candidate_ct = self._volume(variant)
        if fold:
            witness = self.rows[spec["control_row_id"]]
            if _view(witness) != _view(row):
                raise ValueError("Unpaired control views")
            box, support, _, _ = self._site(spec["site"])
            jac = self._jac(spec["site"], variant)
            if int(jac.sum()) != m["j_negative"]:
                raise ValueError(f"Published J<0 voxel count differs: {row['id']}")
        for pos, index in enumerate(indices):
            if selected_indices is not None and index not in selected_indices:
                continue
            tile = self._tile(row, pos)
            native_roi = _plane(self.lung, axis, index)
            native_j = None
            if fold:
                reference, candidate = self._tile(witness, pos), tile
                native_roi = np.zeros_like(native_roi)
                native_j = np.zeros_like(native_roi)
                if box[axis].start <= index < box[axis].stop:
                    plane_box = tuple(cut for i, cut in enumerate(box) if i != axis)
                    offset = index - box[axis].start
                    native_roi[plane_box] = _plane(support, axis, offset)
                    native_j[plane_box] = _plane(jac, axis, offset)
            else:
                reference = tile.getchannel("R").convert("RGB")
                candidate = tile.getchannel("G").convert("RGB")
                if not np.array_equal(tile.getchannel("G"), tile.getchannel("B")):
                    raise ValueError("Unrecognized red/cyan fusion")
            if verify_render:
                geometry = {**d["geometry"], "display_codes": DIRLAB_DISPLAY_CODES}
                for image, volume in ((reference, reference_ct), (candidate, candidate_ct)):
                    replay, _ = native_panel(volume, geometry, orientation, index, GRAY, row["center"])
                    if image.tobytes() != replay.tobytes():
                        raise ValueError(f"Panneau PNG différent du rejeu natif : {row['id']} / {index}")
                if spec["separate_row_id"]:
                    entry = self.rows[spec["separate_row_id"]]
                    for offset, image in enumerate((reference, candidate)):
                        info = entry["files"][2 * pos + offset]
                        if self._png(info["file"], info["sha256"]).tobytes() != image.tobytes():
                            raise ValueError(f"PNG séparés incompatibles : {entry['id']} / {index}")
            hit = bool(native_j is not None and native_j.any())
            if fold and hit != (index in m["hit_indices"]):
                raise ValueError("Published J<0 intersections differ")
            project = dict(geom=d["geometry"], orientation=orientation, center=row["center"])
            raw_ref, raw_cand = (_project(_plane(ct, axis, index), **project)
                                 for ct in (reference_ct, candidate_ct))
            if not np.isfinite(raw_ref).all() or not np.isfinite(raw_cand).all():
                raise ValueError(f"Non-finite HU in {row['id']}")
            yield dict(index=index, position_mm=row["positions_mm"][pos], reference=reference,
                       candidate=candidate, reference_hu=raw_ref, candidate_hu=raw_cand,
                       roi=_project(native_roi, label=True, **project), fold_hit=hit,
                       native_roi_voxels=int(native_roi.sum()),
                       jac_negative=_project(native_j, label=True, **project) if fold else None)
