"""Conventions pTVreg et géométrie des contrôles synthétiques."""

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from final_manifest import DIRLAB_DISPLAY_CODES, GRAY, WINDOWS


@dataclass(frozen=True)
class Panel:
    """Centres de voxels XYZ et centres de pixels XY sur la dalle d'affichage."""

    affine: np.ndarray
    axis: int
    index: int
    origin: tuple
    extent: tuple
    offset: tuple
    size: tuple

    @classmethod
    def create(cls, geom, orientation, index, center=None, fov=128):
        if tuple(geom.get("display_codes", DIRLAB_DISPLAY_CODES)) != DIRLAB_DISPLAY_CODES:
            raise ValueError("Convention d'affichage inconnue")
        affine = np.asarray(geom["affine"], dtype=float)
        axis = geom["axes"][orientation]
        if axis not in (1, 2):
            raise ValueError("La banque attend des axes DIR-Lab natifs XYZ")
        axes = [0, 3 - axis]
        spacing = nib.affines.voxel_sizes(affine)[axes]
        extent = (tuple(geom["shape"][i] for i in axes) if center is None else
                  tuple(max(1, round(fov / s)) for s in spacing))
        origin = (0, 0) if center is None else tuple(int(center[i]) - n // 2 for i, n in zip(axes, extent))
        physical = spacing * extent
        size = tuple(max(1, round(v * 512 / max(physical))) for v in physical)
        offset = tuple((512 - n) // 2 for n in size)
        return cls(affine, axis, index, origin, extent, offset, size)

    @property
    def axes(self):
        return [0, 3 - self.axis]

    @property
    def pitch(self):
        return nib.affines.voxel_sizes(self.affine)[self.axes] * np.asarray(self.extent) / self.size

    def to_pixels(self, points):
        local = np.asarray(points)[..., self.axes] - self.origin
        return (local + .5) * np.asarray(self.size) / self.extent + self.offset - .5

    def to_voxels(self, pixels):
        plane = (np.asarray(pixels) - self.offset + .5) * np.asarray(self.extent) / self.size + self.origin - .5
        result = np.full((*plane.shape[:-1], 3), self.index, dtype=float)
        result[..., self.axes] = plane
        return result

    def native(self, volume, fill=-1024):
        plane = np.take(volume, self.index, axis=self.axis).T
        return self.crop(plane, fill)

    def crop(self, plane, fill):
        canvas = np.full(self.extent[::-1], fill, plane.dtype)
        sources, targets = [], []
        for n, low, count in zip(plane.shape, self.origin[::-1], self.extent[::-1], strict=True):
            a, b = max(0, low), min(n, low + count)
            if a >= b:
                return canvas
            sources.append(slice(a, b))
            targets.append(slice(a - low, b - low))
        canvas[tuple(targets)] = plane[tuple(sources)]
        return canvas

    def render(self, native, *, mask=False):
        if mask:
            im = Image.fromarray(native.astype(np.uint8))
            canvas = Image.new("L", (512, 512))
            canvas.paste(im.resize(self.size, Image.Resampling.NEAREST), self.offset)
            return np.asarray(canvas) > 0
        lo, hi = WINDOWS[GRAY][0]
        im = Image.fromarray(np.rint(np.clip((native - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
        canvas = Image.new("RGB", (512, 512))
        canvas.paste(im.resize(self.size, Image.Resampling.BILINEAR).convert("RGB"), self.offset)
        return canvas

    def metadata(self):
        return dict(axis=self.axis, index=self.index, origin=list(self.origin), extent=list(self.extent),
                    offset=list(self.offset), size=list(self.size), pitch_mm=self.pitch.tolist(),
                    affine=self.affine.tolist(), axes=self.axes)


def sample_vector(field, coordinates):
    p = np.asarray(coordinates, dtype=float)
    return np.column_stack([ndi.map_coordinates(field[..., i], p.T, order=1, mode="nearest")
                            for i in range(3)])


def pull_landmarks(field, fixed_points, moving_points, moving_affine, *, max_steps=18):
    """Évalue le pull XYZ puis inverse localement autour des repères fixes."""
    p, q = map(lambda x: np.asarray(x, dtype=float), (fixed_points, moving_points))
    basis = np.asarray(moving_affine)[:3, :3]
    reference = p + sample_vector(field, p) - q
    pull_error = np.linalg.norm(reference @ basis.T, axis=1)
    estimate = p.copy()
    limits = np.array(field.shape[:3]) - 1
    eye = np.eye(3) * .25

    def jac(x):
        derivatives = [(sample_vector(field, x + v) - sample_vector(field, x - v)) / .5 for v in eye]
        return np.stack(derivatives, axis=2) + np.eye(3)

    for _ in range(max_steps):
        residual = estimate + sample_vector(field, estimate) - q
        if np.max(np.linalg.norm(residual @ basis.T, axis=1)) < .025:
            break
        inverse = np.linalg.pinv(jac(estimate), rcond=1e-4)
        delta = np.einsum("nij,nj->ni", inverse, residual)
        norm = np.linalg.norm(delta, axis=1, keepdims=True)
        estimate = np.clip(estimate - delta * np.minimum(1, 2 / np.maximum(norm, 1e-6)), 0, limits)
    residual_mm = np.linalg.norm((estimate + sample_vector(field, estimate) - q) @ basis.T, axis=1)
    valid = (residual_mm <= .05) & (np.linalg.det(jac(estimate)) > .05)
    return pull_error, estimate, valid, residual_mm


def visible_correspondences(panel, fixed, registered, error, valid, tolerance=.5):
    axis, index = panel.axis, panel.index
    indices = np.flatnonzero(valid & (np.abs(fixed[:, axis] - index) <= tolerance)
                             & (np.abs(registered[:, axis] - index) <= tolerance))
    a, b = panel.to_pixels(fixed[indices]), panel.to_pixels(registered[indices])
    within = ((a >= -.5) & (a < 511.5) & (b >= -.5) & (b < 511.5)).all(axis=1)
    return [dict(id=int(i), fixed_xy=x.tolist(), registered_xy=y.tolist(), tre_mm=float(error[i]))
            for i, x, y in zip(indices[within], a[within], b[within], strict=True)]


def window(t):
    return np.maximum(1 - t*t, 0) ** 2


def window_gradient(t):
    return np.where(np.abs(t) < 1, -4 * t * (1 - t*t), 0)


def factorial_deformation(volume, lung, center, axis, driver, diameter, amplitude, variant, spacing, tol=.02):
    """Déplacement physique compact, J analytique et différences finies sur la grille native.

    Les familles partagent le même module de déplacement à une permutation
    de direction près. Le champ tire la sortie vers le volume témoin.
    """
    center, spacing = np.asarray(center, dtype=int), np.asarray(spacing, dtype=float)
    carrier = next(i for i in range(3) if i not in (axis, driver)) if variant == "shear" else driver
    radius = np.full(3, diameter / 2)
    radius[axis] = max(radius[axis], 1.5 * spacing[axis])
    n = np.ceil(radius / spacing).astype(int) + 2
    cuts = tuple(slice(max(c - r, 0), min(c + r + 1, s))
                 for c, r, s in zip(center, n, volume.shape))
    xyz = np.ogrid[cuts]
    t = [(coords - center[i]) * spacing[i] / radius[i] for i, coords in enumerate(xyz)]
    envelope = [window(x) for x in t]
    peak = float(window(1 / np.sqrt(5)) / np.sqrt(5))
    sign = {"sham": 0, "compress": -1, "expand": 1, "shear": -1}[variant]
    scale = sign * amplitude / peak
    delta = scale * t[driver] * envelope[0] * envelope[1] * envelope[2]
    d1 = window_gradient(t[carrier]) / radius[carrier]
    derivative = d1 * t[driver]
    if carrier == driver:
        derivative += envelope[driver] / radius[driver]
    for j in range(3):
        if j != carrier:
            derivative = derivative * envelope[j]
    analytic = 1 + scale * derivative
    sampled = 1 + np.gradient(delta, spacing[carrier], axis=carrier)
    support = (envelope[0] * envelope[1] * envelope[2] > 0) & lung[cuts]
    if not support.any():
        raise ValueError("Le support du contrôle doit traverser le poumon")
    confirmed = (analytic < -tol) & (sampled < -tol) & support
    disagreement = ((analytic < -tol) != (sampled < -tol)) & support
    singular = ((np.abs(analytic) <= tol) | (np.abs(sampled) <= tol)) & support
    kind = ("positive" if confirmed.any() else "ambiguous" if (disagreement | singular).any()
            else "witness" if variant == "sham" else "hard_negative")
    cut_index = center[axis] - cuts[axis].start
    plane = np.take(volume, center[axis], axis=axis).T.astype(np.float32, copy=True)
    truth = np.zeros(plane.shape, dtype=bool)
    region = np.zeros_like(truth)
    plane_cuts = tuple(c for i, c in enumerate(cuts) if i != axis)[::-1]
    grid = np.broadcast_arrays(*xyz)
    coordinates = [np.take(g, cut_index, axis=axis) for g in grid]
    coordinates[carrier] = coordinates[carrier] + np.take(delta, cut_index, axis=axis) / spacing[carrier]
    plane[plane_cuts] = ndi.map_coordinates(volume, coordinates, order=1, mode="nearest").T
    truth[plane_cuts] = np.take(confirmed, cut_index, axis=axis).T
    region[plane_cuts] = np.take(support, cut_index, axis=axis).T
    j = sampled[support]
    voxvol = float(np.prod(spacing))
    measured = dict(label_3d=kind, j_min=float(j.min()), j_p05=float(np.quantile(j, .05)),
                    j_negative_integral=float(np.maximum(-j, 0).sum() * voxvol),
                    fold_mm3=float(confirmed.sum() * voxvol), roi_mm3=float(support.sum() * voxvol),
                    fold_fraction=float(confirmed.sum() / support.sum()),
                    fold_mm2=float(truth.sum() * np.prod(np.delete(spacing, axis))),
                    max_displacement_mm=float(np.abs(delta[support]).max()),
                    rms_displacement_mm=float(np.sqrt(np.mean(delta[support] ** 2))),
                    ambiguous_voxels=int((disagreement | singular).sum()), driver_axis=int(driver),
                    displacement_axis=int(carrier))
    return plane, truth, region, measured
