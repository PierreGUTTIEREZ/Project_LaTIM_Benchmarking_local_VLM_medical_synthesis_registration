"""Extraction d'un modèle à la fois et cache par panneau."""

import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from common import digest, read_json, sha256, write_json
from scripts.mechanistic.encoder import TraceEncoder
from scripts.mechanistic.pixels import resized
from scripts.mechanistic.storage import atomic_npz, bind, check_space, read_panel, read_shard


def panel_schedule(examples, config):
    seen, audit, exact = {}, set(), set()
    strata = {}
    for row in examples:
        subset = row["case"] in config["pilot_cases"]
        for frame in row["frames"]:
            keys = [k for k in (frame["candidate"], frame["reference"]) if k]
            for k in keys:
                seen[k] = True
            if row["regime"] == "controlled" and row["family"] in ("ptvreg", "ptvreg_compression"):
                exact.update(keys)
            level = row.get("target_mm3") if row["task"] == "folds" else row["variant"]
            if subset:
                arm = (row["task"], row["regime"], row["family"])
                grade = row["label"] or ("small" if level == "20_10_5" else "other")
                grade_order = {"positive": 0, "hard_negative": 1, "other": 1, "small": 2, "witness": 3}
                if keys and grade in grade_order:
                    stratum = (grade_order[grade], row["case"], grade)
                    dose = row.get("nominal_amplitude_mm") or row.get("target_mm3") or 0
                    candidate = (dose, keys[0])
                    grades = strata.setdefault(arm, {})
                    current = grades.get(stratum)
                    if current is None or candidate < current:
                        grades[stratum] = candidate
    representatives = [[items[k][1] for k in sorted(items)] for _,items in sorted(strata.items())]
    ordered_pilot = dict.fromkeys(group[i] for i in range(max(map(len,representatives), default=0))
                                  for group in representatives if i < len(group))
    pilot = set(ordered_pilot)
    for case in sorted({r["case"] for r in examples}):
        examples_here = [r for r in examples if r["case"] == case]
        groups = (
            [r for r in examples_here if r["task"] == "alignment" and r["regime"] == "controlled"],
            [r for r in examples_here if r["task"] == "alignment" and r["regime"] == "vlm_native"],
            [r for r in examples_here if r["label"] == "hard_negative" and r["family"] == "factorial"],
            [r for r in examples_here if r["label"] == "positive" and r["family"] == "factorial"],
        )
        for group in groups[:config["dense_audit_panels_per_case"]]:
            if group:
                frame = min(group, key=lambda x: digest([config["seed"], x["key"]]))["frames"][0]
                audit.update(k for k in (frame["candidate"], frame["reference"]) if k)
    ordered = [*ordered_pilot, *(k for k in seen if k not in pilot)]
    return ordered, pilot, audit, exact


@lru_cache(maxsize=48)
def sketch_indices(dims, size, seed):
    """Projection fixe signée, indépendante des patients et de leurs labels."""
    rng = np.random.default_rng(np.random.SeedSequence((seed, dims, size)))
    bucket = np.arange(dims) % size
    rng.shuffle(bucket)
    perm = np.argsort(bucket, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(bucket[perm]) != 0])
    signs = rng.choice(np.array([-1., 1.], np.float32), dims)
    return perm, starts, signs


def sketch(array, size, seed):
    dims = array.shape[-1]
    if dims <= size:
        return array.copy()
    perm, starts, signs = sketch_indices(dims, size, seed)
    data = np.ascontiguousarray(array[..., perm]) * signs
    return np.add.reduceat(data, starts, axis=-1, dtype=np.float32)


def coordinates(grid, view):
    """Centres 2D rapportés au PNG original et masque du padding du processeur."""
    rows, cols = grid
    w, h = view["processed_size"]
    a, b, c, d = view["content_box"]
    X0, Y0, X1, Y1 = view["input_bounds"]
    x = (np.arange(cols) + .5) * w / cols
    y = (np.arange(rows) + .5) * h / rows
    ok = (y[:, None] >= b) & (y[:, None] < d) & (x[None, :] >= a) & (x[None, :] < c)
    px = X0 + (x-a) * (X1-X0) / (c-a)
    py = Y0 + (y-b) * (Y1-Y0) / (d-b)
    xx, yy = np.meshgrid(px, py)
    return np.stack((xx, yy), axis=-1).astype(np.float32), ok


def pack_trace(views, trace, config, dense, exact, stages):
    data, meta = {}, []
    for n, row in enumerate(trace):
        stage, idx = row["stage"], row["view"]
        if stages and stage not in stages:
            continue
        prefix = f"v{n}"
        geom = views[idx] if 0 <= idx < len(views) else None
        grid = row["grid"]
        original = row["array"]
        represented = original.reshape(-1, original.shape[-1])
        algo = "projected_channels"
        keep_full = dense or (exact and stage == "llm_visual_input")
        # The pixel baseline always runs on actual processed pixels.
        if stage == "input_processed" and grid is not None:
            geom_shape = tuple(min(v, 128) for v in grid.shape[:2])
            grid = resized(grid, geom_shape[::-1])
            algo = "processed_rgb_128"
            data[prefix+"_native"] = original
            keep_full = False
        if keep_full:
            data[prefix+"_native"] = grid if grid is not None else original
        if grid is not None:
            xy, valid = coordinates(grid.shape[:2], geom)
            data[prefix+"_grid"] = sketch(grid, config["spatial_features"], config["seed"])
            data[prefix+"_xy"] = xy
            data[prefix+"_valid"] = valid
            use = original
            if stage != "input_processed":
                use = grid
            if use.shape[:2] != valid.shape:
                _, full_valid = coordinates(use.shape[:2], geom)
            else:
                full_valid = valid
            represented = use[full_valid]
        if represented.size:
            data[prefix+"_pooled"] = represented.mean(axis=0, dtype=np.float32)
        meta.append(dict(stage=stage, node=row["node"], view=idx, prefix=prefix,
                         native_shape=list(original.shape), mapped=grid is not None,
                         grid_shape=list(grid.shape[:2]) if grid is not None else None,
                         representation=algo if grid is not None else "pooled_unordered",
                         full_cache=(prefix+"_native") in data))
    return data, meta


def cache_path(root, model, key):
    return root / model / "shards" / key[:2]


def extract_model(dataset_root, output, examples, config, model_dir, instrument, model,
                  device, fingerprint, limit, stages, check, vram_sampler, pilot_only=False):
    output.mkdir(parents=True, exist_ok=True)
    ordered, pilot, audit, exact = panel_schedule(examples, config)
    if pilot_only:
        ordered = [k for k in ordered if k in pilot][:limit]
        limit = None
    started = time.monotonic()
    profile, written, cached = [], 0, 0
    root = output / model
    run = dict(model=model, fingerprint=fingerprint, stages=list(stages), dtype=config["cache_dtype"],
               projection=dict(features=config["spatial_features"], seed=config["seed"]),
               instrument_sha256=sha256(instrument), device=device)
    bind(root / "extraction.json", run)
    active = digest(run)
    pending = []
    total_bytes = 0
    cost_fields = ("bytes", "preprocess_seconds", "graph_seconds", "callback_copy_seconds", "wall_seconds")
    for key in ordered:
        present = read_shard(cache_path(output, model, key), key, active)
        if present:
            cached += 1
            total_bytes += present["bytes"]
            if pilot_only:
                profile.append({k: present[k] for k in cost_fields})
        else:
            pending.append(key)
    run_start = time.monotonic()
    if pending and limit != 0:
        with vram_sampler() as samples, TraceEncoder(model_dir, instrument, model, device) as encoder:
            bind(root / "encoder.json", encoder.provenance)
            current = sum(p.stat().st_size for p in output.rglob("*.npz"))
            for key in pending[:limit]:
                check()
                begin = time.monotonic()
                image = read_panel(dataset_root, key)
                views, trace, timing = encoder.trace(image, layers=not stages or
                                                   bool(set(stages) - {"input_processed", "llm_visual_input"}))
                native, meta = pack_trace(views, trace, config, key in audit, key in exact, stages)
                if not native:
                    raise ValueError(f"Aucune activation sélectionnée pour {model} {key}")
                planned = sum(a.nbytes for a in native.values())
                if current + planned > config["disk_budget_gib"] * 2**30:
                    raise OSError("Budget du cache atteint. Les shards validés permettent la reprise.")
                check_space(root, planned, config["disk_free_floor_gib"])
                folder = cache_path(output, model, key)
                file = folder / f"{key}.npz"
                signature = atomic_npz(file, native, compress=True)
                bytes_ = file.stat().st_size
                current += bytes_
                meta = dict(key=key, fingerprint=active, sha256=signature, bytes=bytes_,
                            views=views, stages=meta, image_size=list(image.size), **timing,
                            wall_seconds=time.monotonic()-begin)
                write_json(file.with_suffix(".json"), meta)
                written += 1
                total_bytes += bytes_
                profile.append({k: meta[k] for k in cost_fields})
                if written % 25 == 0:
                    print(f"{model} · {cached + written}/{len(ordered)} panneaux", flush=True)
            peak = max(samples, default=None)
    else:
        peak = None
    stats = dict(model=model, requested=len(ordered), written=written, reused=cached,
                 complete=not (len(pending) > written), device=device, wall_seconds=time.monotonic()-started,
                 extraction_seconds=time.monotonic()-run_start, peak_device_mib=peak, bytes=total_bytes,
                 panel_cost=profile, pilot_only=pilot_only)
    path = root / "profiles" / f"{time.time_ns()}.json"
    write_json(path, stats)
    return stats


class Shards:
    def __init__(self, path, model):
        self.root, self.model = Path(path), model
        self.spec = read_json(self.root / model / "extraction.json")
        self.fingerprint = digest(self.spec)
        self.load = lru_cache(maxsize=6)(self._load)

    def _load(self, key):
        folder = cache_path(self.root, self.model, key)
        row = read_shard(folder, key, self.fingerprint)
        if row is None:
            return None, {}
        with np.load(folder / f"{key}.npz", allow_pickle=False) as arrays:
            decoded = {k: arrays[k] for k in arrays.files}
        return row, decoded
