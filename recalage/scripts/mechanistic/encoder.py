"""Cartes et activations observées dans le graphe visuel instrumenté."""

import ctypes as ct
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import read_json, sha256
from scripts.embedding_encoder import VisualEncoder

GEOMETRY_SIZE = 13
DECLARED_STAGES = ("input_processed", "stem", "depth_25", "depth_50", "depth_75",
                   "encoder_final", "internal_merge", "post_merge", "projector_main", "llm_visual_input")


def round_positive(x):
    return int(np.floor(x + 0.5))


def view_geometry(raw, index, input_size):
    w, h, stride, merge, pad, gx, gy, n, suffix, cols, rows, none, nearest = raw
    bounds = [0., 0., 1., 1.]
    if index and gx and gy:
        ix, iy = (index - 1) % gx, (index - 1) // gx
        bounds = [ix / gx, iy / gy, (ix + 1) / gx, (iy + 1) / gy]
    original = [input_size[0] * (bounds[2] - bounds[0]),
                input_size[1] * (bounds[3] - bounds[1])]
    box = [0, 0, w, h]
    if pad != none:
        scale = np.float32(min(w / original[0], h / original[1]))
        rounding = round_positive if pad == nearest else lambda v: int(np.ceil(v))
        sw, sh = [min(n, rounding(np.float32(x) * scale)) for n, x in zip((w, h), original)]
        if pad == nearest:
            dx, dy = round_positive((w - sw) / 2), round_positive((h - sh) / 2)
        else:
            dx, dy = (w - sw) // 2, (h - sh) // 2
        box = [dx, dy, dx + sw, dy + sh]
    return dict(view=index, role="tile" if gx and gy and index else "overview",
                input_size=list(input_size), processed_size=[w, h], input_bounds=bounds,
                content_box=box, merged_grid=[rows, cols], patch_stride=stride, merge=merge,
                n_spatial=n - suffix, n_special=suffix)


def spatial_grid(model, stage, vector_rows, geom):
    if stage == "input_processed":
        return vector_rows
    rows, cols = geom["merged_grid"]
    if stage in ("llm_visual_input", "post_merge", "projector_main") or stage.startswith("deepstack-"):
        if rows > 0 and cols > 0 and len(vector_rows) == rows * cols:
            return vector_rows.reshape(rows, cols, -1)
        return None
    if stage == "llm_visual_raw_unmapped" or model == "muse":
        # Muse's transformer blocks are in sparse-window order. Their
        # unsorted rows remain available to pooled analyses and the audit.
        return None
    w, h = geom["processed_size"]
    stride = geom["patch_stride"]
    pw, ph = w // stride, h // stride
    size = pw * ph
    if model == "nemotron" and len(vector_rows) >= size:
        # The graph prepends the register tokens and removes them before merging.
        if len(vector_rows) - size > 64:
            return None
        vector_rows = vector_rows[-size:]
    if len(vector_rows) == size:
        if model in ("qwen", "qwen4", "tencent") and ph % 2 == 0 and pw % 2 == 0:
            # Qwen packs every 2x2 neighborhood before the visual blocks.
            return vector_rows.reshape(ph // 2, pw // 2, 2, 2, -1).transpose(0, 2, 1, 3, 4).reshape(ph, pw, -1)
        return vector_rows.reshape(ph, pw, -1)
    if model == "minicpm" and pw % 2 == 0 and ph % 2 == 0 and len(vector_rows) == size // 4:
        return vector_rows.reshape(ph // 2, pw // 2, -1)
    return None


class TraceEncoder(VisualEncoder):
    def __init__(self, model_dir, instrument, model, device, threads=4):
        manifest_path = Path(instrument).resolve(strict=True)
        configuration = read_json(manifest_path)
        library, mtmd = (manifest_path.parent / f for f in ("liblatim_vision.so", "libmtmd-latim.so.1"))
        for path in (library, mtmd):
            if sha256(path) != configuration["sha256"][path.name]:
                raise ValueError(f"Bibliothèque instrumentée modifiée {path.name}")
        # Preload the instrumented SONAME, even if the build tree has been removed.
        self.mtmd = ct.CDLL(str(mtmd))
        super().__init__(model_dir, device, threads, model, instrumented_library=library)
        self.model = model
        self.provenance["instrumentation"] = configuration
        bindings = {
            "latim_extract": (ct.c_void_p, [ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint32,
                                           ct.c_bool, ct.c_char_p, ct.c_size_t]),
            "latim_count": (ct.c_size_t, [ct.c_void_p]),
            "latim_n_views": (ct.c_size_t, [ct.c_void_p]),
            "latim_info": (ct.POINTER(ct.c_int), [ct.c_void_p, ct.c_size_t]),
            "latim_values": (ct.POINTER(ct.c_float), [ct.c_void_p, ct.c_size_t,
                ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_int), ct.POINTER(ct.c_int64)]),
            "latim_times": (None, [ct.c_void_p, ct.POINTER(ct.c_double)]),
            "latim_release": (None, [ct.c_void_p]),
        }
        for name, (restype, argtypes) in bindings.items():
            method = getattr(self.api, name)
            method.restype, method.argtypes = restype, argtypes

    def trace(self, image, layers=True):
        if self.handle is None or image.mode != "RGB":
            raise ValueError("Encodeur ouvert et panneau RGB requis")
        pixels = np.ascontiguousarray(image)
        error = ct.create_string_buffer(1024)
        result = self.api.latim_extract(self.handle, pixels.ctypes.data, *image.size, layers, error, len(error))
        if not result:
            raise RuntimeError(error.value.decode(errors="replace"))
        views, rows = [], []
        try:
            for idx in range(self.api.latim_n_views(result)):
                raw = self.api.latim_info(result, idx)[:GEOMETRY_SIZE]
                views.append(view_geometry(raw, idx, image.size))
            seen = set()
            for idx in range(self.api.latim_count(result)):
                label, view = ct.c_char_p(), ct.c_int()
                shape = (ct.c_int64 * 4)()
                ptr = self.api.latim_values(result, idx, ct.byref(label), ct.byref(view), shape)
                name = label.value.decode()
                stage = re.sub(r"-\d+$", "", name) if name.startswith(("depth_", "deepstack-")) else name
                if name.startswith("deepstack-"):
                    stage = name
                shape = list(shape)
                arr = np.ctypeslib.as_array(ptr, (int(np.prod(shape)),)).copy()
                if not np.isfinite(arr).all() or (name, view.value) in seen:
                    raise ValueError(f"Trace non finie ou ambiguë {name} vue {view.value}")
                seen.add((name, view.value))
                if name == "input_processed":
                    arr = arr.reshape(shape[2], shape[1], shape[0])
                else:
                    arr = arr.reshape(-1, shape[0])
                geom = views[view.value] if 0 <= view.value < len(views) else None
                grid = spatial_grid(self.model, stage, arr, geom) if geom else None
                rows.append(dict(stage=stage, node=name, view=view.value, array=arr, grid=grid))
            times = (ct.c_double * 3)()
            self.api.latim_times(result, times)
        finally:
            self.api.latim_release(result)
        profile = dict(zip(("preprocess_seconds", "graph_seconds", "callback_copy_seconds"), times, strict=True))
        return views, rows, profile


def stable_cosine(first, second, axis=-1):
    """Distance via les vecteurs normalisés, stable près de l'identité."""
    first, second = np.asarray(first, np.float32), np.asarray(second, np.float32)
    n1, n2 = np.linalg.norm(first, axis=axis, keepdims=True), np.linalg.norm(second, axis=axis, keepdims=True)
    valid = np.squeeze((n1 > 0) & (n2 > 0), axis=axis)
    left = np.divide(first, n1, out=np.zeros_like(first), where=n1 > 0)
    right = np.divide(second, n2, out=np.zeros_like(second), where=n2 > 0)
    dist = np.sum((left - right) ** 2, axis=axis, dtype=np.float32) * np.float32(.5)
    return np.where(valid, dist, np.nan)


def smoke_encoder(model_dir, instrument, model, device):
    panel = Image.new("RGB", (512, 512), (50, 50, 50))
    ImageDraw.Draw(panel).rectangle((130, 85, 232, 300), fill=(207, 207, 207))
    moved = panel.copy()
    ImageDraw.Draw(moved).rectangle((135, 85, 138, 104), fill=(208, 208, 208))
    wide = Image.new("RGB", (1536, 512), (0, 0, 0))
    wide.paste(panel, (512, 0))
    with VisualEncoder(model_dir, device, model=model) as existing:
        original = existing.encode([panel])[0]
    with TraceEncoder(model_dir, instrument, model, device) as encoder:
        warm = time.monotonic()
        views, a, timing = encoder.trace(panel)
        elapsed = time.monotonic() - warm
        _, b, _ = encoder.trace(moved)
        _, repeated, _ = encoder.trace(panel, layers=False)
        wide_views, wide_rows, _ = encoder.trace(wide)
        def overview(rows):
            return next(r["grid"] for r in rows if r["stage"] == "llm_visual_input" and r["view"] == 0)
        extracted, repeat, variant = [overview(r) for r in (a, repeated, b)]
        parity = float(np.nanmax(stable_cosine(original, extracted)))
        identity = float(np.nanmax(stable_cosine(extracted, repeat)))
        d32 = stable_cosine(extracted, variant)
        d16 = stable_cosine(extracted.astype(np.float16), variant.astype(np.float16))
        if parity > 1e-5 or identity > 1e-5 or not np.isfinite(d32).all():
            raise ValueError(f"Contrôle de parité ou d'identité échoué pour {model}")
        return dict(model=model, device=device, parity=parity, identity=identity,
                    fp16_max_distance_error=float(np.max(np.abs(d32 - d16))),
                    fp16_lost_tokens=int(((d32 > 0) & (d16 == 0)).sum()),
                    square_views=views, wide_views=wide_views, wall_seconds=elapsed, timing=timing,
                    square_stages=stage_status(a), wide_stages=stage_status(wide_rows),
                    encoder=encoder.provenance)


def stage_status(rows):
    return {stage: [dict(node=r["node"], view=r["view"], shape=list(r["array"].shape),
                         grid=list(r["grid"].shape[:2]) if r["grid"] is not None else None)
                    for r in rows if r["stage"] == stage]
            for stage in dict.fromkeys((*DECLARED_STAGES, *(r["stage"] for r in rows)))}
