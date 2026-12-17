"""Références d'observabilité sur les pixels et coordonnées communes."""

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def resized(values, size, mode=Image.Resampling.BILINEAR):
    """Redimensionne des canaux float32 sans conversion d'intensité implicite."""
    x = np.asarray(values, np.float32)
    if x.ndim == 2:
        return np.asarray(Image.fromarray(x).resize(size, mode))
    return np.stack([resized(x[..., i], size, mode) for i in range(x.shape[-1])], axis=-1)


def channel(image):
    x = np.asarray(image, dtype=np.float32)
    return x.mean(axis=-1, dtype=np.float32) if x.ndim == 3 else x


def intensity_summary(first, second, roi, value_range):
    """L1/L2, SSIM, gradients et corrélation locale dans une même ROI."""
    if second is None or not np.any(roi):
        return dict(mae=None, rms=None, lncc=None, ssim=None, gradient=None, texture=None)
    a, b = [channel(x) / value_range for x in (first, second)]
    mask = roi.astype(np.float32)
    def filt(x):
        return ndi.uniform_filter(x, 7, mode="reflect")
    n = filt(mask)
    m1, m2, v1, v2, cov = [np.divide(filt(x * mask), n, out=np.zeros_like(n), where=n > 0)
                           for x in (a, b, a*a, b*b, a*b)]
    v1, v2, cov = np.maximum(0, v1 - m1*m1), np.maximum(0, v2 - m2*m2), cov - m1*m2
    ssim = ((2*m1*m2 + .01**2) * (2*cov + .03**2)
            / ((m1*m1 + m2*m2 + .01**2) * (v1 + v2 + .03**2)))
    good = roi & (v1 > 1e-8) & (v2 > 1e-8)
    ssim_roi = roi & (n >= .5)
    def grad(x):
        return np.hypot(ndi.sobel(x, axis=0), ndi.sobel(x, axis=1))
    g1, g2 = grad(a), grad(b)
    delta = (a - b)[roi]
    return dict(mae=float(np.mean(np.abs(delta))), rms=float(np.sqrt(np.mean(delta**2))),
                lncc=float(np.mean(np.clip(cov[good] / np.sqrt(v1[good]*v2[good]), -1, 1))) if good.any() else None,
                ssim=float(np.mean(ssim[ssim_roi])) if ssim_roi.any() else None,
                gradient=float(np.mean(np.abs(g1-g2)[roi])),
                texture=float(np.mean(g1[roi])))


def pixel_vector(values, roi, side=16):
    """Échantillonnage commun image-only, avec conservation du masque de couverture."""
    mask = resized(roi, (side, side), Image.Resampling.BOX)
    weights = resized(channel(values)*roi, (side, side), Image.Resampling.BOX)
    content = np.divide(weights, mask, where=mask > .01, out=np.zeros_like(weights))
    return content


def cell_average(mask, grid):
    """Fraction de voxels projetés dans chaque cellule, bords non interpolés."""
    h, w = mask.shape
    rows, cols = grid
    ys = ((2 * np.arange(h) + 1) * rows) // (2*h)
    xs = ((2 * np.arange(w) + 1) * cols) // (2*w)
    indices = (ys[:, None] * cols + xs).ravel()
    area = np.bincount(indices, minlength=rows*cols)
    hits = np.bincount(indices, weights=mask.ravel(), minlength=rows*cols)
    return np.divide(hits, area, out=np.zeros_like(hits), where=area > 0).reshape(grid)
