"""Comparaisons à coordonnées fixes dans la grille des jetons projetés."""

import hashlib
import time
from collections import OrderedDict
from functools import lru_cache
from itertools import islice

import numpy as np


@lru_cache(maxsize=8)
def patch_cells(image_shape, grid_shape):
    """Associer chaque pixel au patch qui contient son centre."""
    rows, cols = grid_shape
    h, w = image_shape
    if not (0 < rows <= h and 0 < cols <= w):
        raise ValueError("Géométrie de patches ou fraction hors domaine")
    yy = ((2 * np.arange(h) + 1) * rows) // (2 * h)
    xx = ((2 * np.arange(w) + 1) * cols) // (2 * w)
    cells = (yy[:, None] * cols + xx).ravel()
    area = np.bincount(cells, minlength=rows * cols).reshape(grid_shape)
    return cells, area


def patch_support(roi, grid_shape, minimum_coverage):
    cells, area = patch_cells(roi.shape, grid_shape)
    inside = cells[roi.ravel()]
    n = np.bincount(inside, minlength=area.size).reshape(area.shape)
    return inside, n, n >= minimum_coverage * area


def patch_scores(first, second, roi, fixed_hu, warped_hu, support):
    inside, n, included = support
    if first.shape != second.shape or first.ndim != 3 or first.shape[:2] != n.shape:
        raise ValueError("Grilles de vecteurs incompatibles")
    if roi.shape != fixed_hu.shape or roi.shape != warped_hu.shape:
        raise ValueError("Grilles CT/masque incompatibles")

    def sums(values=None):
        return np.bincount(inside, weights=values, minlength=n.size).reshape(n.shape)

    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    norms = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
    products = np.einsum("ijk,ijk->ij", a, b)
    valid = included & np.isfinite(norms) & (norms > 0) & np.isfinite(products)
    cosine = np.full(n.shape, np.nan, np.float32)
    np.divide(products, norms, out=cosine, where=valid)
    np.clip(cosine, -1, 1, out=cosine)

    x = np.asarray(fixed_hu[roi], dtype=np.float64)
    y = np.asarray(warped_hu[roi], dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("HU non finis dans la région")
    nx = sums(x)
    ny = sums(y)
    denom = np.maximum(n, 1)
    vx = np.maximum(0, sums(x * x) - nx * nx / denom)
    vy = np.maximum(0, sums(y * y) - ny * ny / denom)
    scale = np.sqrt(vx * vy)
    ncc = np.full(n.shape, np.nan)
    np.divide(sums(x * y) - nx * ny / denom, scale, out=ncc,
              where=included & (n >= 2) & (scale > 0))
    np.clip(ncc, -1, 1, out=ncc)
    mae = np.full(n.shape, np.nan)
    np.divide(sums(np.abs(x - y)), denom, out=mae, where=included)
    return cosine, ncc, mae


class ImageCache:
    """Cache RAM par contenu RGB, partagé entre séries d'une même exécution."""

    def __init__(self, encoder, max_bytes):
        self.encoder = encoder
        self.grid_shape = tuple(encoder.provenance["shape"][:2])
        self.limit = max_bytes
        self.data = OrderedDict()
        self.size = 0

    def fetch(self, images, batch_size, stats):
        keys = []
        needed = {}
        batch = {}
        for im in images:
            if im.mode != "RGB":
                raise ValueError("Le projecteur exige un panneau RGB")
            key = hashlib.sha256(str(im.size).encode() + b"/RGB/" + im.tobytes()).hexdigest()
            keys.append(key)
            if key in self.data:
                self.data.move_to_end(key)
                batch[key] = self.data[key]
            elif key not in needed:
                needed[key] = im
        pending = iter(needed)
        while chunk := list(islice(pending, batch_size)):
            started = time.monotonic()
            grids = self.encoder.encode([needed[key] for key in chunk])
            # Les grilles NumPy sont matérialisées sur CPU avant la fin du chronométrage.
            for key, grid in zip(chunk, grids, strict=True):
                # Une vue NumPy conserverait en mémoire tout son lot après éviction.
                grid = np.array(grid, dtype=np.float32, copy=True)
                if grid.ndim != 3 or grid.dtype.kind != "f" or min(grid.shape) <= 0:
                    raise ValueError("Sortie projetée invalide")
                batch[key] = grid
                if grid.nbytes <= self.limit:
                    self.data[key] = grid
                    self.size += grid.nbytes
                    while self.size > self.limit:
                        _, evicted = self.data.popitem(last=False)
                        self.size -= evicted.nbytes
            stats["encode_seconds"] += time.monotonic() - started
        stats["encoded_sha256"].extend(needed)
        stats["cache_hits"] += len(images) - len(needed)
        return [batch[key] for key in keys]


def score_series(slices, spec, cache, batch_size, minimum_coverage, check=lambda: None):
    """Chaque patch valide a le même poids dans la moyenne sur toute la série."""
    stats = dict(total_slices=0, roi_slices=0, fold_hit_slices=0, usable_slices=0,
                 eligible_patches=0, valid_patches=0, ncc_patches=0, encoded_sha256=[],
                 cache_hits=0, encode_seconds=0.)
    coverage = []
    cos_sum = ncc_sum = mae_sum = 0.
    example = None
    best = None
    slices = iter(slices)
    while True:
        check()
        chunk = list(islice(slices, batch_size))
        if not chunk:
            break
        supports = [patch_support(s["roi"], cache.grid_shape, minimum_coverage) for s in chunk]
        images = [s[key] for s, support in zip(chunk, supports, strict=True) if support[2].any()
                  for key in ("reference", "candidate")]
        grids = iter(cache.fetch(images, batch_size, stats))
        for s, support in zip(chunk, supports, strict=True):
            mask = s["roi"]
            hit = bool(s["fold_hit"])
            stats["total_slices"] += 1
            stats["fold_hit_slices"] += hit
            eligible = int(support[2].sum())
            detail = dict(index=int(s["index"]), position_mm=float(s["position_mm"]),
                          roi_pixels=int(support[1].sum()), fold_hit=hit, eligible_patches=eligible,
                          valid_patches=0)
            coverage.append(detail)
            stats["roi_slices"] += int(detail["roi_pixels"] > 0)
            stats["eligible_patches"] += eligible
            if not eligible:
                continue
            cosine, ncc, mae = patch_scores(next(grids), next(grids), mask, s["reference_hu"],
                                               s["candidate_hu"], support)
            count = int(np.isfinite(cosine).sum())
            detail["valid_patches"] = count
            stats["valid_patches"] += count
            stats["usable_slices"] += int(count > 0)
            stats["ncc_patches"] += int(np.isfinite(ncc).sum())
            cos_sum += float(np.nansum(cosine, dtype=np.float64))
            ncc_sum += float(np.nansum(ncc))
            mae_sum += float(np.nansum(mae))
            priority = (hit, s["native_roi_voxels"])
            if count and (best is None or priority > best):
                best = priority
                jac = s["jac_negative"]
                example = dict(reference=np.asarray(s["reference"].convert("L")),
                               candidate=np.asarray(s["candidate"].convert("L")), roi=mask.copy(),
                               jac_negative=jac.copy() if jac is not None else np.zeros_like(mask),
                               eligible=support[2], distance=1. - cosine, index=detail["index"],
                               position_mm=detail["position_mm"])
    if [p["index"] for p in coverage] != list(spec["indices"]):
        raise ValueError("Ordre/nombre de coupes différent du manifeste")
    count = stats["valid_patches"]
    mean = cos_sum / count if count else None
    return dict(**spec, **stats, encoded_images=len(stats["encoded_sha256"]), coverage=coverage,
                invalid_embedding_patches=stats["eligible_patches"] - count,
                cosine_similarity=mean, cosine_distance=None if mean is None else 1. - mean,
                ncc=ncc_sum / stats["ncc_patches"] if stats["ncc_patches"] else None,
                mae_hu=mae_sum / stats["eligible_patches"] if stats["eligible_patches"] else None,
                status="ok" if count else ("no_valid_patches" if stats["roi_slices"] else "no_roi")), example
