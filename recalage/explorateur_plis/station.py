"""Calcul CPU sur latim5090. Le protocole renvoie uniquement des coupes en PNG."""

import base64
import json
import sys
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy.ndimage import binary_erosion

from geometry import field_image, jacobian, warp

PRESETS = {6: (76, 108, 74), 9: (38, 118, 170)}  # indices z, y, x
AXES = {"X": 2, "Y": 1, "Z": 0}
WINDOWS = {"Poumon": (-1000, 200), "Tissus mous": (-135, 215)}


def negative_volume(field, grid):
    """Utilise la dérivée physique du projet avec une tranche de garde par bloc."""
    negative = np.empty(field.shape[:3], dtype=bool)
    for start in range(0, len(field), 12):
        end = min(start + 12, len(field))
        lo, hi = max(0, start - 1), min(len(field), end + 1)
        negative[start:end] = jacobian(field[lo:hi], grid)[start-lo:end-lo] < 0
    return negative


def local_field(field, center, radius, strength, axis, spacing, direction):
    """Compression dans un ellipsoïde, avec atténuation cubique au bord."""
    intervals = []
    for n, c, r, step in zip(field.shape[:3], center, radius, spacing, strict=True):
        reach = int(np.ceil(r / step)) + 2
        intervals.append(slice(max(0, c - reach), min(n, c + reach + 1)))
    box = tuple(intervals)
    axes = [
        (np.arange(cut.start, cut.stop, dtype=np.float32) - c) * step
        for cut, c, step in zip(box, center, spacing, strict=True)
    ]
    z, y, x = np.ix_(*axes)
    offsets = (z, y, x)
    normalized = sum((coord / r) ** 2 for coord, r in zip(offsets, radius, strict=True))
    support = normalized < 1
    amplitude = -strength * offsets[axis] * np.clip(1 - normalized, 0, 1) ** 3
    # Le vecteur de déplacement est en coordonnées physiques, même si la grille est tournée.
    patch = field[box] + amplitude[..., None] * direction[:, 2 - axis]
    return box, patch, support, float(np.max(np.abs(amplitude)))


def plane_field(field, axis, index, box=None, patch=None):
    cut = [slice(None)] * 3
    cut[axis] = slice(index, index + 1)
    plane = field[tuple(cut)].copy()
    if box is not None and box[axis].start <= index < box[axis].stop:
        local = list(box)
        local[axis] = slice(None)
        patch_cut = [slice(None)] * 3
        offset = index - box[axis].start
        patch_cut[axis] = slice(offset, offset + 1)
        plane[tuple(local)] = patch[tuple(patch_cut)]
    return plane


def slice_grid(image, axis, start, count=1):
    size = list(image.GetSize())
    origin = [0, 0, 0]
    size[2-axis] = count
    origin[2-axis] = start
    return sitk.RegionOfInterest(image, size, origin)


class Case:
    def __init__(self, base, patient):
        source = base / "runs/bank-v1" / f"case{patient:02d}"
        reference = base / "runs/supplement-20261106/bank" / f"case{patient:02d}" / "reference"
        self.fixed = sitk.ReadImage(str(source / "fixed.nii.gz"))
        self.moving = sitk.ReadImage(str(source / "moving.nii.gz"))
        self.base = self.read_field(reference / "forward.nii.gz")
        self.source = source
        self.spacing = np.array(self.fixed.GetSpacing()[::-1])
        self.direction = np.array(self.fixed.GetDirection(), dtype=np.float32).reshape(3, 3)
        ct = sitk.GetArrayViewFromImage(self.fixed)
        self.proxy = (ct > -950) & (ct < -250)
        self.negative = negative_volume(self.base, self.fixed)
        self.proxy_size = int(np.count_nonzero(self.proxy))
        self.base_hits = int(np.count_nonzero(self.negative & self.proxy))
        self._bspline = None
        self._native = None
        self.native_source = base / "data/prepared" / f"case{patient:02d}"

    def read_field(self, path):
        field = sitk.ReadImage(str(path))
        if not self.fixed.IsSameImageGeometryAs(field):
            raise ValueError("Le champ et le CT fixe n’ont pas la même géométrie.")
        return sitk.GetArrayFromImage(field).astype(np.float32, copy=False)

    def bspline(self):
        if self._bspline is None:
            field = self.read_field(self.source / "bspline/forward.nii.gz")
            self._bspline = (field, negative_volume(field, self.fixed))
        return self._bspline

    def reslice(self, field, axis, index, box=None, patch=None):
        grid = slice_grid(self.fixed, axis, index)
        u = plane_field(field, axis, index, box, patch)
        result = warp(self.moving, u, grid)
        return np.squeeze(sitk.GetArrayFromImage(result), axis=axis)

    def native_view(self, field, axis, index, center, negative, support, box, patch):
        if self._native is None:
            self._native = tuple(sitk.ReadImage(str(self.native_source / f"{name}.nii.gz"))
                                 for name in ("fixed", "moving"))
        fixed, moving = self._native
        center_mm = self.fixed.TransformIndexToPhysicalPoint([int(v) for v in center[::-1]])
        focus = np.rint(fixed.TransformPhysicalPointToContinuousIndex(center_mm)).astype(int)[::-1]
        focus = np.clip(focus, 0, np.array(fixed.GetSize()[::-1]) - 1)
        anchor = center.copy()
        anchor[axis] = index
        anchor_mm = self.fixed.TransformIndexToPhysicalPoint([int(v) for v in anchor[::-1]])
        k = 2 - axis
        native_index = round(fixed.TransformPhysicalPointToContinuousIndex(anchor_mm)[k])
        native_index = min(max(native_index, 0), fixed.GetSize()[k] - 1)
        target = slice_grid(fixed, axis, native_index)

        # Quelques coupes adjacentes suffisent à interpoler le champ depuis la grille de travail.
        start, stop = max(0, index-2), min(self.base.shape[axis], index+3)
        grid = slice_grid(self.fixed, axis, start, stop-start)
        identity = sitk.Transform(3, sitk.sitkIdentity)

        def render(displacement):
            projected = sitk.Resample(field_image(displacement, grid), target, identity, sitk.sitkLinear)
            result = warp(moving, sitk.GetArrayFromImage(projected), target)
            return np.squeeze(sitk.GetArrayFromImage(result), axis=axis)

        band = [slice(None)] * 3
        band[axis] = slice(start, stop)
        band = tuple(band)
        before = render(self.base[band])
        updated = np.concatenate(
            [plane_field(field, axis, plane, box, patch) for plane in range(start, stop)], axis=axis,
        )
        after = render(updated)

        def project_mask(value):
            if value is None:
                return np.zeros_like(before, dtype=bool)
            slab = sitk.GetImageFromArray(value[band].astype(np.uint8))
            slab.CopyInformation(grid)
            plane = sitk.Resample(slab, target, identity, sitk.sitkNearestNeighbor)
            return np.squeeze(sitk.GetArrayFromImage(plane), axis=axis).astype(bool)

        coords = [i for i in range(3) if i != axis]
        spacing = np.array(fixed.GetSpacing()[::-1])[coords]
        return before, after, project_mask(negative), project_mask(support), spacing, focus[coords], native_index


def encode(image):
    with BytesIO() as stream:
        image.save(stream, format="PNG", compress_level=2)
        return base64.b64encode(stream.getvalue()).decode("ascii")


def render_plane(before, after, fold, affected, spacing, focus, zoom, window, diff_max, native):
    if zoom:
        half = (zoom / (2 * np.array(spacing))).astype(int)
        lo = np.maximum(0, np.array(focus) - half)
        hi = np.minimum(before.shape, np.array(focus) + half + 1)
        crop = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
        before, after, fold, affected = [v[crop] for v in (before, after, fold, affected)]
    hits = int(np.count_nonzero(fold))
    lower, upper = window
    gray = [np.rint(255 * np.clip((v - lower) / (upper - lower), 0, 1)).astype(np.uint8)
            for v in (before, after)]
    contour = affected & ~binary_erosion(affected)
    difference = np.clip(np.abs(after - before) / diff_max, 0, 1)
    heat = np.rint(difference[..., None] * np.array([255, 190, 45])).astype(np.uint8)
    extent = np.array(before.shape) * spacing
    long_side = max(512, *before.shape) if native else 460
    height, width = np.maximum(1, np.rint(long_side * extent / extent.max()).astype(int))
    size = (int(width), int(height))
    samples = Image.Resampling.BILINEAR if native else Image.Resampling.NEAREST
    images = [Image.fromarray(v).resize(size, samples) for v in gray]
    overlay = np.array(images[1].convert("RGB"))
    overlay[np.asarray(Image.fromarray(contour).resize(size, Image.Resampling.NEAREST))] = (255, 195, 55)
    overlay[np.asarray(Image.fromarray(fold).resize(size, Image.Resampling.NEAREST))] = (255, 43, 65)
    images.extend((Image.fromarray(overlay), Image.fromarray(heat).resize(size, samples)))
    return [encode(v) for v in images], hits, float(np.max(np.abs(after - before)))


def setup(base):
    return lru_cache(maxsize=2)(lambda patient: Case(base, patient))


def explore(load_case, request):
    started = perf_counter()
    patient = int(request["patient"])
    if patient not in PRESETS:
        raise ValueError("Choisir le cas 6 ou le cas 9.")
    case = load_case(patient)
    algorithmic = request["mode"] == "bspline"
    native = request.get("native", False)
    strength = float(request["strength"])
    radius = np.array(request["radius"], dtype=float)
    if radius.shape != (3,) or not np.isfinite(radius).all() or np.any((radius < 5) | (radius > 65)):
        raise ValueError("Les rayons doivent être compris entre 5 et 65 mm.")
    if not 0 <= strength <= 4:
        raise ValueError("La force doit être comprise entre 0 et 4.")
    offsets = np.array(request["center_mm"], dtype=float)
    if offsets.shape != (3,) or not np.isfinite(offsets).all() or np.any(np.abs(offsets) > 75):
        raise ValueError("Les déplacements du centre sont limités à 75 mm par axe.")
    raw_center = np.array(PRESETS[patient]) + np.rint(offsets / case.spacing).astype(int)
    center = np.clip(raw_center, 0, np.array(case.base.shape[:3]) - 1)
    if algorithmic:
        center = np.array(PRESETS[patient])
    z, y = [int(np.clip(center[a] + np.rint(d / case.spacing[a]), 0, case.base.shape[a] - 1))
            for a, d in enumerate(request["slice_mm"])]
    diff_max = float(request["diff_max"])
    if not 1 <= diff_max <= 400:
        raise ValueError("L’échelle de différence doit être comprise entre 1 et 400 HU.")
    zoom = int(request["zoom_mm"])
    if zoom and not 30 <= zoom <= 200:
        raise ValueError("Choisir une largeur de zoom entre 30 et 200 mm.")

    peak, box, patch, support_volume = 0., None, None, None
    if algorithmic:
        if patient != 6:
            raise ValueError("Le préréglage B-spline documenté correspond au cas 6.")
        field, negative = case.bspline()
        hit = int(np.count_nonzero(negative & case.proxy))
    else:
        field, negative = case.base, case.negative.copy()
        box, patch, support, peak = local_field(field, center, radius, strength,
                                               AXES[request["axis"]], case.spacing, case.direction)
        support_volume = np.zeros_like(negative)
        support_volume[box] = support
        if strength:
            # Les bords artificiels du bloc servent de garde à la dérivée centrée.
            head = [int(s.start > 0) for s in box]
            tail = [int(s.stop < n) for s, n in zip(box, negative.shape, strict=True)]
            interior = tuple(slice(lo, -hi or None) for lo, hi in zip(head, tail, strict=True))
            target = tuple(slice(s.start + lo, s.stop - hi)
                           for s, lo, hi in zip(box, head, tail, strict=True))
            negative[target] = (jacobian(patch, case.fixed) < 0)[interior]
        hit = int(np.count_nonzero(negative & case.proxy))

    output = []
    views = []
    for axis, index in enumerate((z, y)):
        if native:
            before, after, cross, contour, spacing, focus, index = case.native_view(
                field, axis, index, center, negative, support_volume, box, patch,
            )
        else:
            before = case.reslice(case.base, axis, index)
            after = case.reslice(field, axis, index, box, patch)
            cross = np.take(negative, index, axis=axis)
            contour = np.zeros_like(cross) if algorithmic else np.take(support_volume, index, axis=axis)
            coordinates = [j for j in range(3) if j != axis]
            spacing, focus = case.spacing[coordinates], center[coordinates]
        # DIR-Lab indices increase from the right/anterior/superior corner.
        # In both planes the raw row order already follows the radiological convention.
        files, red, delta = render_plane(
            before, after, cross, contour, spacing, focus, zoom,
            WINDOWS[request["window"]], diff_max, native,
        )
        output.extend(files)
        views.append({"index": index, "red_pixels": red, "delta_hu": delta,
                      "columns": before.shape[1], "rows": before.shape[0]})
    return {"images": output, "views": views, "center_zyx": center.tolist(),
            "proxy_hits": hit, "base_hits": case.base_hits, "proxy_size": case.proxy_size,
            "center_in_proxy": bool(case.proxy[tuple(center)]), "max_added_mm": peak,
            "seconds": perf_counter() - started}


def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    load_case = setup(Path(sys.argv[1]).expanduser())
    for line in sys.stdin:
        try:
            response = explore(load_case, json.loads(line))
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            response = {"error": str(error)}
        print(json.dumps(response, ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
