"""Scores appariés, cartes projecteur et descripteurs pour les probes."""

import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import digest, sha256, write_json
from scripts.embedding_scores import patch_scores, patch_support
from scripts.mechanistic.encoder import stable_cosine
from scripts.mechanistic.features import Shards, coordinates
from scripts.mechanistic.pixels import cell_average, intensity_summary, resized
from scripts.mechanistic.storage import atomic_npz, bind, check_space, read_shard


def mean(vectors):
    return np.mean(np.stack(vectors), axis=0, dtype=np.float32) if vectors else None


def points_for_grid(shape):
    h, w = shape
    xs, ys = (np.arange(w) + .5) / w, (np.arange(h) + .5) / h
    return np.stack(np.meshgrid(xs, ys), axis=-1).astype(np.float32)


def project_view(grid, view, xy):
    """Nearest feature center. La grille de restitution ne crée pas de nouveaux détails."""
    w, h = view["processed_size"]
    a, b, c, d = view["content_box"]
    left, top, right, bottom = view["input_bounds"]
    valid = ((xy[..., 0] >= left) & (xy[..., 0] < right)
             & (xy[..., 1] >= top) & (xy[..., 1] < bottom))
    X = a + (xy[..., 0] - left) * (c-a) / (right-left)
    Y = b + (xy[..., 1] - top) * (d-b) / (bottom-top)
    cols = np.clip(np.floor(X * grid.shape[1] / w).astype(int), 0, grid.shape[1]-1)
    rows = np.clip(np.floor(Y * grid.shape[0] / h).astype(int), 0, grid.shape[0]-1)
    _, inside = coordinates(grid.shape[:2], view)
    return grid[rows, cols], valid & inside[rows, cols]


def mapped_views(items, xy):
    """Assemble une vue d'ensemble OU des tuiles, une cellule par emplacement."""
    result, mapped = None, np.zeros(xy.shape[:2], bool)
    for array, geom in items:
        grid, where = project_view(array, geom, xy)
        if result is None:
            result = np.zeros_like(grid)
        use = where & ~mapped
        result[use] = grid[use]
        mapped |= use
    return result, mapped


def roi_features(row, arrays, stage, stream, roi, side=16):
    """Vecteur de dimension native et grille compacte du panneau, hors padding."""
    choices = []
    for r in row["stages"]:
        prefix = r["prefix"]
        if r["stage"] != stage or prefix+"_pooled" not in arrays:
            continue
        index = r["view"]
        view = row["views"][index] if 0 <= index < len(row["views"]) else None
        role = view["role"] if view else "overview"
        if role == stream:
            choices.append((r, view))
    if not choices:
        return None
    xy = points_for_grid((side, side))
    compact = [(arrays[r["prefix"]+"_grid"], v) for r, v in choices if r["mapped"]]
    samples, mask = mapped_views(compact, xy)
    active = mask & (cell_average(roi, mask.shape) >= .5)
    # Identical pooling whether or not this panel was picked for dense audit.
    # Only the spatial branch uses the pulmonary support.
    pooled = mean([arrays[r["prefix"]+"_pooled"] for r, _ in choices])
    if stage == "input_processed" and samples is not None:
        pooled = np.where(active[..., None], samples, 0).ravel()
    return dict(pooled=pooled, grid=samples, active=active,
                choices=choices, meta=row, arrays=arrays)


def exact_distances(a, b, roi, focus):
    if not a or not b:
        return None
    items = a["choices"], b["choices"]
    if len(items[0]) != len(items[1]) or not items[0]:
        return None
    all_basic, all_focus = [], []
    for (r, v), (s, u) in zip(*items, strict=True):
        x = a["arrays"].get(r["prefix"]+"_native")
        y = b["arrays"].get(s["prefix"]+"_native")
        if x is None or y is None or x.ndim != 3 or x.shape != y.shape or v != u:
            return None
        xy, valid = coordinates(x.shape[:2], v)
        width, height = roi.shape[1], roi.shape[0]
        ix = np.clip((xy[..., 0]*width).astype(int), 0, width-1)
        iy = np.clip((xy[..., 1]*height).astype(int), 0, height-1)
        good = valid & roi[iy, ix]
        roi_ = valid & focus[iy, ix]
        distances = distance_grid(x, y)
        all_basic.append((distances, good))
        all_focus.append((distances, roi_))
    return summaries(all_basic), summaries(all_focus)


def distance_grid(first, second):
    l2 = np.linalg.norm(first-second, axis=-1)
    denom = np.linalg.norm(second, axis=-1)
    return np.stack((stable_cosine(first, second), l2, l2 / np.maximum(denom, 1e-8)), axis=-1)


def summaries(values, top=.1):
    result = {}
    for i, key in enumerate(("cosine", "l2", "relative_l2")):
        if not values:
            result.update({key+"_"+k: None for k in ("mean", "median", "max", "top")})
            continue
        v = np.concatenate([arr[..., i][valid] for arr, valid in values])
        v = np.sort(v[np.isfinite(v)])
        if v.size:
            n = max(1, int(np.ceil(top*v.size)))
            result.update({key+"_"+k: float(x) for k, x in
                           zip(("mean", "median", "max", "top"), (v.mean(), np.median(v), v[-1], v[-n:].mean()))})
        else:
            result.update({key+"_"+k: None for k in ("mean", "median", "max", "top")})
    return result


def matching(frame, first, second, roi, *, radius_mm=12):
    """Correspondances sur centres natifs, avec et sans prior de proximité."""
    if not frame["landmarks"] or not first or not second or len(first["choices"]) != 1 or len(second["choices"]) != 1:
        return []
    (a, v), (b, u) = first["choices"][0], second["choices"][0]
    x = first["arrays"].get(a["prefix"]+"_native", first["arrays"].get(a["prefix"]+"_grid"))
    y = second["arrays"].get(b["prefix"]+"_native", second["arrays"].get(b["prefix"]+"_grid"))
    if x is None or y is None or x.ndim != 3 or x.shape != y.shape or v != u:
        return []
    # Pixel tensors are subsampled for matching; learned stage grids keep their native token centers.
    if a["stage"] == "input_processed":
        x, y = first["arrays"][a["prefix"]+"_grid"], second["arrays"][b["prefix"]+"_grid"]
        def patch(image):
            gray = resized(image.mean(axis=-1), (32, 32))
            patches = np.lib.stride_tricks.sliding_window_view(np.pad(gray, 1, mode="reflect"), (3, 3))
            flat = patches.reshape(32, 32, 9)
            return flat - flat.mean(axis=-1, keepdims=True)
        x, y = patch(x), patch(y)
    positions, valid = coordinates(x.shape[:2], v)
    valid &= cell_average(roi, x.shape[:2]) >= .5
    X, Y = x[valid], y[valid]
    if not len(X):
        return []
    n1, n2 = np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=1)
    good = (n1 > 0) & (n2 > 0)
    if good.sum() < 2:
        return []
    X, Y = X[good]/n1[good, None], Y[good]/n2[good, None]
    width, height = roi.shape[1], roi.shape[0]
    pos = positions[valid][good] * [width, height] - .5
    spacing = np.asarray(frame["geometry"][0]["pitch_mm"])
    result = []
    for lm in frame["landmarks"]:
        p, q = np.asarray(lm["fixed_xy"]), np.asarray(lm["registered_xy"])
        prior = np.linalg.norm((pos-p)*spacing, axis=1)
        truth = np.linalg.norm((pos-q)*spacing, axis=1)
        nearest = np.argmin(prior)
        scores = Y @ X[nearest]
        chosen = int(scores.argmax())
        local = np.flatnonzero(prior <= radius_mm)
        guess = local[np.argmax(scores[local])] if local.size else None
        # Two best cosine distances. An exact tie gives ambiguity ratio 1.
        top = np.clip(1-np.sort(scores)[-2:][::-1], 0, 2)
        result.append(dict(id=lm["id"], global_mm=float(truth[chosen]),
                           local_mm=float(truth[guess]) if guess is not None else None,
                           identity_mm=float(np.linalg.norm((p-q)*spacing)), oracle_grid_mm=float(truth.min()),
                           cosine_ratio=float(top[0]/top[1]) if top[1] > 1e-8 else 1.,
                           mutual=bool(np.argmax(X @ Y[chosen]) == nearest)))
    return result


def components_for_frame(frame, label_arrays, shard_a, shard_b, row, config):
    roi, focus, fold = (label_arrays[k] for k in ("roi", "focus", "fold"))
    row_a, array_a = shard_a
    row_b, array_b = shard_b
    stage_streams = dict.fromkeys((r["stage"], row_a["views"][r["view"]]["role"]
                                   if 0 <= r["view"] < len(row_a["views"]) else "overview")
                                  for r in row_a["stages"])
    result = {}
    for stage, stream in stage_streams:
        # Primary global probes use only the lung ROI or pooled unordered
        # tokens. The focus is reserved for explicitly oracle metrics.
        a = roi_features(row_a, array_a, stage, stream, roi)
        b = roi_features(row_b, array_b, stage, stream, roi) if row_b else None
        if a is None:
            continue
        eligible = a["active"]
        item = dict(candidate=a["pooled"], reference=b["pooled"] if b else None,
                    grid=a["grid"], active=eligible, localized=cell_average(fold, eligible.shape),
                    scores=None, focus_scores=None, rendered=None, matching=None)
        if b and a["pooled"].shape == b["pooled"].shape:
            global_distance = distance_grid(a["pooled"][None,:], b["pooled"][None,:])
            item["global_scores"] = summaries([(global_distance,np.ones(1,dtype=bool))])
        if b and a["grid"] is not None and b["grid"] is not None and a["grid"].shape == b["grid"].shape:
            both = a["active"] & b["active"]
            arr = distance_grid(a["grid"], b["grid"])
            item["compact_scores"] = summaries([(arr, both)], config["top_fraction"])
            item["compact_focus_scores"] = summaries([(arr, both & (cell_average(focus, both.shape) > 0))],
                                                     config["top_fraction"])
            item["grid_delta"] = a["grid"] - b["grid"]
            item["distance_map"] = arr[..., 0]
        if pair := exact_distances(a, b, roi, focus):
            item["scores"], item["focus_scores"] = pair
        if stage == "input_processed" and stream == "overview" and b:
            (ra, va), (rb, vb) = a["choices"][0], b["choices"][0]
            x, y = (f["arrays"].get(r["prefix"]+"_native", f["arrays"].get(r["prefix"]+"_grid"))
                    for f, r in ((a, ra), (b, rb)))
            if x is not None and y is not None and x.shape == y.shape and va == vb:
                # Project the actual padding and ROI back onto the processed tensor.
                coords, valid = coordinates(x.shape[:2], va)
                base = (coords * [roi.shape[1], roi.shape[0]]).astype(int)
                target = valid & roi[np.clip(base[..., 1], 0, roi.shape[0]-1), np.clip(base[..., 0], 0, roi.shape[1]-1)]
                item["rendered"] = intensity_summary(x, y, target, 2.)
                item["rendered_scope"] = "native_processed" if ra["full_cache"] else "cached_processed_128"
        if row["task"] == "alignment" and row["regime"] == "controlled" and stream == "overview":
            item["matching"] = matching(frame, b, a, roi)
            if stage == "llm_visual_input" and b and len(a["choices"]) == len(b["choices"]) == 1:
                (ra, va), (rb, vb) = a["choices"][0], b["choices"][0]
                projected_a = array_a.get(ra["prefix"]+"_native")
                projected_b = array_b.get(rb["prefix"]+"_native")
                if (projected_a is not None and projected_b is not None and projected_a.shape == projected_b.shape
                        and va["input_bounds"] == vb["input_bounds"] == [0., 0., 1., 1.]
                        and va["content_box"] == [0, 0, *va["processed_size"]]):
                    # Preserve the previous score on the same ROI and grid.
                    support = patch_support(roi, projected_a.shape[:2], config["minimum_patch_coverage"])
                    # The prior cosine does not depend on the HU arrays.
                    blank = np.zeros(roi.shape, dtype=np.float32)
                    cosine, _, _ = patch_scores(projected_b, projected_a, roi, blank, blank, support)
                    item["legacy_cosine"] = float(np.nanmean(cosine)) if np.isfinite(cosine).any() else None
        result[stage if stream == "overview" else stage+"@tiles"] = item
    return result


def combine_streams(frames, data):
    """Écrit une représentation par exemple, avec une carte par coupe conservée."""
    grouped = defaultdict(list)
    for frame in frames:
        for stage, item in frame.items():
            grouped[stage].append(item)
    stages = []
    for i, (stage, group) in enumerate(grouped.items()):
        key = f"s{i}"
        data[key+"_candidate"] = mean([g["candidate"] for g in group])
        refs = [g["reference"] for g in group if g["reference"] is not None]
        if len(refs) == len(group):
            data[key+"_reference"] = mean(refs)
        matrices = [g for g in group if g["grid"] is not None]
        if matrices:
            for name in ("grid", "active", "localized"):
                data[key+"_"+name] = np.stack([g[name] for g in matrices])
            if all("grid_delta" in g for g in matrices):
                data[key+"_grid_delta"] = np.stack([g["grid_delta"] for g in matrices])
                data[key+"_distance_map"] = np.stack([g["distance_map"] for g in matrices])
        def present(name):
            return [g[name] for g in group if g.get(name) is not None]
        metrics = {}
        for name in ("global_scores", "scores", "focus_scores", "compact_scores", "compact_focus_scores", "rendered"):
            vals = present(name)
            metrics[name] = {k: float(np.mean([v[k] for v in vals if v[k] is not None]))
                             if any(v[k] is not None for v in vals) else None for k in vals[0]} if vals else {}
        stages.append(dict(stage=stage, prefix=key, frames=len(group), mapped=len(matrices),
                           legacy_cosine=float(np.mean(present("legacy_cosine"))) if present("legacy_cosine") else None,
                           matching=[p for val in present("matching") for p in val],
                           rendered_scope=sorted(set(present("rendered_scope"))), **metrics))
    return stages


def score_model(examples, dataset, cache, model, output, config, fingerprint, allow_partial=False):
    root = output / model
    root.mkdir(parents=True, exist_ok=True)
    shards = Shards(cache, model)
    settings = dict(fingerprint=fingerprint, extraction=shards.spec, code=sha256(Path(__file__)))
    bind(root / "config.json", settings)
    code = digest(settings)
    total, missing = 0, []
    started = time.monotonic()
    for row in examples:
        key = row["key"]
        dest = root / "rows" / key[:2]
        if read_shard(dest, key, code):
            total += 1
            continue
        pairs = [(shards.load(fr["candidate"]), shards.load(fr["reference"]) if fr["reference"] else (None, {}))
                 for fr in row["frames"]]
        if any(a[0] is None or (fr["reference"] and b[0] is None)
               for (a, b), fr in zip(pairs, row["frames"], strict=True)):
            missing.append(key)
            continue
        label_file = dataset / row["target"]
        if sha256(label_file) != row["target_sha256"]:
            raise ValueError(f"Annotation du panneau modifiée {key}")
        with np.load(label_file, allow_pickle=False) as label:
            arrays = {f"pixel_{role}": mean([label[f"{i}_pixel_{role}"].ravel()
                                           for i in range(len(pairs))])
                      for role in ("candidate", "reference")}
            frames = [
                components_for_frame(fr, {k: label[f"{i}_{k}"] for k in ("roi", "focus", "fold")},
                                     a, b, row, config)
                for i, ((a, b), fr) in enumerate(zip(pairs, row["frames"], strict=True))
            ]
        stages = combine_streams(frames, arrays)
        path = dest / f"{key}.npz"
        check_space(root, sum(x.nbytes for x in arrays.values()), config["disk_free_floor_gib"])
        signature = atomic_npz(path, arrays, compress=True)
        write_json(path.with_suffix(".json"), dict(key=key, fingerprint=code, sha256=signature, stages=stages,
                                                  candidate_frames=len(frames)))
        total += 1
        if total % 100 == 0:
            print(f"{model} · scores {total}/{len(examples)}", flush=True)
    status = dict(model=model, scored=total, missing=missing, expected=len(examples), wall_seconds=time.monotonic()-started)
    write_json(root / "scoring.json", status)
    if missing and not allow_partial:
        raise RuntimeError(f"{model} manque {len(missing)} exemples à l'extraction")
    return status
