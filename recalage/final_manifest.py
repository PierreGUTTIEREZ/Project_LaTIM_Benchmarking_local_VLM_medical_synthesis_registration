"""Ordered VLM requests and exact PNG inputs, with independent reference measurements."""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from common import digest, write_json
from final_inputs import SETTINGS, geometry

WINDOWS = dict(
    gris_historique=((-1000, 200),) * 3,
    gris_large_google=((-1024, 1024),) * 3,
    tissus_mous=((-135, 215),) * 3,
    rgb_google=((-1024, 1024), (-135, 215), (0, 80)),
    rgb_google_rb=((0, 80), (-135, 215), (-1024, 1024)),
)
GRAY = "gris_historique"
GOOGLE = "gris_large_google"
PROMPT_VERSION = "ptvreg-20261126-v1"
RENDER_VERSION = "dirlab-radiological-v2"
# DIR-Lab voxel (1,1,1) is right/anterior/superior. Increasing native
# indices go left/posterior/inferior. The converted NIfTI affine uses a
# nominal positive Z spacing and is retained for the registration geometry.
DIRLAB_DISPLAY_CODES = ("L", "P", "I")


def select_positions(n, count):
    indices = np.rint(np.linspace(0, n - 1, count)).astype(int).tolist()
    if len(set(indices)) != count:
        raise ValueError(f"{count} distinct positions requested on axis of size {n}")
    return indices


def native_panel(volume, geometry, orientation, index, window, center=None):
    codes = geometry.get("display_codes", geometry["codes"])
    affine = np.asarray(geometry["affine"])
    axis = geometry["axes"][orientation]
    horizontal = next(i for i, code in enumerate(codes) if code in "RL")
    top = "A" if orientation == "axial" else "S"
    vertical = next(i for i, code in enumerate(codes) if code in ("AP" if top == "A" else "SI"))
    spacing = nib.affines.voxel_sizes(affine)
    # NIfTI data are often Fortran-contiguous. Basic indexing reads only this slice.
    selection = [slice(None)] * 3
    selection[axis] = index
    plane = volume[tuple(selection)]
    if horizontal < vertical:
        plane = plane.T
    if center is not None:
        # Fixed 128 mm field of view, padded if it reaches a native image edge.
        extent = [int(round(128 / spacing[i])) for i in (vertical, horizontal)]
        patch = np.full(extent, -1024.0, dtype=np.float32)
        source, dest = [], []
        for n, side, i in zip(plane.shape, extent, (vertical, horizontal), strict=True):
            lo = int(center[i]) - side // 2
            start, stop = max(lo, 0), min(lo + side, n)
            source.append(slice(start, stop))
            dest.append(slice(start - lo, stop - lo))
        patch[tuple(dest)] = plane[tuple(source)]
        plane = patch
    if codes[vertical] == top:
        plane = plane[::-1]
    if codes[horizontal] == "R":
        plane = plane[:, ::-1]
    channels = [
        np.round(np.clip((plane - lo) / (hi - lo), 0, 1) * 255).astype("uint8")
        for lo, hi in WINDOWS[window]
    ]
    encoded = Image.fromarray(np.stack(channels, axis=-1))
    h, w = np.asarray(plane.shape) * spacing[[vertical, horizontal]]
    factor = 512 / max(w, h)
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    image = Image.new("RGB", (512, 512))
    image.paste(
        encoded.resize(size, Image.Resampling.BILINEAR),
        ((512 - size[0]) // 2, (512 - size[1]) // 2),
    )
    return image, list(plane.shape)


def join(images):
    canvas = Image.new("RGB", (sum(im.width for im in images), max(im.height for im in images)))
    left = 0
    for im in images:
        canvas.paste(im, (left, 0))
        left += im.width
    return canvas


def fusion(fixed, candidate):
    return Image.merge(
        "RGB", (fixed.getchannel("R"), candidate.getchannel("G"), candidate.getchannel("B"))
    )


def prompt_for(layout, task, rubric=False):
    result = "Return one JSON object with an integer score from 0 to 100 and a short reason citing a visible feature."
    if task == "plausibility":
        return (
            "Judge the visible anatomical plausibility of these CT slices of one candidate, in particular localized "
            "folding or distortion of pulmonary structures. Higher means more plausible. A low score reflects a visible "
            "defect. Avoid guessing hidden defects. "
            + result
            + " Add defect with one value: yes, no, or uncertain."
        )
    if task == "pairwise":
        return (
            "Which candidate aligns better with the fixed CT? In each image the left fusion is A and the right fusion "
            "is B. Red is fixed CT and cyan is candidate CT. Focus on agreement of lung landmarks. Return one JSON "
            "object with choice A, B or tie, and a short reason citing a visible feature."
        )
    legend = {
        "fusion": "Red is fixed CT and cyan is candidate CT.",
        "side": "The fixed CT is left and the registered candidate is right in each panel.",
        "separate": "At each position the first file is fixed and the second is the registered candidate.",
    }
    text = "Judge how closely the candidate aligns with the fixed CT, focusing on visible pulmonary landmarks. Lower means worse alignment. "
    if rubric:
        text += "Use 90–100 for close agreement, 70–89 for small residual offsets, 40–69 for clear local offsets and 0–39 for large or widespread offsets. "
    return text + legend[layout] + " " + result


class CaseManifest:
    def __init__(self, data, out, common, blocks=None):
        self.data, self.out, self.common = data, out, common
        self.display_geometry = {**data["geometry"], "display_codes": DIRLAB_DISPLAY_CODES}
        if any(
            axis != {"axial": 2, "coronal": 1}[plane]
            for plane, axis in self.display_geometry["axes"].items()
        ):
            raise ValueError("DIR-Lab rendering requires native XYZ voxel order")
        self.case = data["case"]
        self.rows = {}
        self.panel = lru_cache(maxsize=128)(self.panel)
        self.load = lru_cache(maxsize=3)(self.load)
        self.saved = {}
        self.blocks = set(blocks or ())

    def path(self, variant):
        return self.data["fixed"] if variant == "fixed" else self.data["variants"][variant]["path"]

    def load(self, variant):
        return nib.load(self.path(variant)).get_fdata(dtype=np.float32, caching="unchanged")

    def panel(self, variant, orientation, index, window, center):
        return native_panel(
            self.load(variant), self.display_geometry, orientation, index, window, center
        )

    def draw(self, layout, variant, orientation, idx, window, center):
        def panel(v):
            return self.panel(v, orientation, idx, window, center)[0]

        if layout == "single":
            return [panel(variant)]
        fixed = panel("fixed")
        if layout == "ab":
            return [join([fusion(fixed, panel(v)) for v in variant])]
        candidate = panel(variant)
        if layout == "fusion":
            return [fusion(fixed, candidate)]
        if layout == "side":
            return [join([fixed, candidate])]
        return [fixed, candidate]

    def store(self, key, image):
        if key in self.saved:
            return self.saved[key]
        buffer = BytesIO()
        image.save(buffer, "PNG", compress_level=1)
        payload = buffer.getvalue()
        sha = hashlib.sha256(payload).hexdigest()
        path = Path("png") / sha[:2] / f"{sha}.png"
        destination = self.out / path
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(payload)
            tmp.replace(destination)
        self.saved[key] = dict(file=path.as_posix(), sha256=sha, size=list(image.size))
        return self.saved[key]

    def add(
        self,
        block,
        variant,
        orientation,
        layout="single",
        window=GRAY,
        count=16,
        mosaic=False,
        tagged=False,
        shuffle=False,
        rubric=False,
        explicit=None,
        center=None,
        site=None,
    ):
        if self.blocks and block not in self.blocks:
            return
        task = {"single": "plausibility", "ab": "pairwise"}.get(layout, "alignment")
        geom = self.data["geometry"]
        axis = geom["axes"][orientation]
        indices = (
            list(explicit) if explicit is not None else select_positions(geom["shape"][axis], count)
        )
        if shuffle:
            rng = np.random.default_rng(32026 + 10 * self.case + axis)
            indices = rng.permutation(indices).tolist()
            if indices == sorted(indices):
                indices = indices[::-1]
        # Content identities also deduplicate controls shared by several blocks.
        key = dict(
            case=self.case,
            variant=variant,
            orientation=orientation,
            layout=layout,
            window=window,
            indices=indices,
            mosaic=mosaic,
            tagged=tagged,
            rubric=rubric,
            center=center,
            site=site,
            prompt_version=PROMPT_VERSION,
            render_version=RENDER_VERSION,
        )
        identifier = digest(key)
        if identifier in self.rows:
            if block not in self.rows[identifier]["blocks"]:
                self.rows[identifier]["blocks"].append(block)
            return
        files = []
        if mosaic:
            if layout == "separate":
                raise ValueError("Mosaics of separate fixed/candidate files are undefined")
            mosaic_key = ("mosaic", layout, variant, tuple(indices), orientation, window, center)
            if mosaic_key not in self.saved:
                images = [
                    self.draw(layout, variant, orientation, idx, window, center)[0]
                    for idx in indices
                ]
                self.store(mosaic_key, join(images))
            files = [self.saved[mosaic_key]]
        else:
            for idx in indices:
                layout_keys = (
                    [("fixed",), ("single", variant, 0)]
                    if layout == "separate"
                    else [(layout, variant, 0)]
                )
                keys = [(k, idx, orientation, window, center) for k in layout_keys]
                if any(k not in self.saved for k in keys):
                    images = self.draw(layout, variant, orientation, idx, window, center)
                    for k, image in zip(keys, images, strict=True):
                        self.store(k, image)
                files.extend(self.saved[k] for k in keys)
        labels = (
            [
                f"SLICE {n} {role}"
                for n in range(1, len(indices) + 1)
                for role in ("FIXED", "REGISTERED")
            ]
            if layout == "separate"
            else [f"SLICE {n}" for n in range(1, len(files) + 1)]
            if tagged
            else []
        )
        spacing = nib.affines.voxel_sizes(np.asarray(geom["affine"]))[axis]
        candidates = variant if layout == "ab" else [variant]
        _, source_shape = self.panel(candidates[0], orientation, indices[0], window, center)
        measurements = []
        for v in candidates:
            values = {
                k: value
                for k, value in self.data["variants"][v].items()
                if k not in ("path", "hit", "largest_hit")
            }
            values["hit_indices"] = (
                sorted(set(indices).intersection(self.data["variants"][v]["hit"][axis]))
                if "hit" in self.data["variants"][v]
                else []
            )
            values["largest_hit_indices"] = (
                sorted(set(indices).intersection(self.data["variants"][v]["largest_hit"][axis]))
                if "largest_hit" in self.data["variants"][v]
                else []
            )
            measurements.append(values)
        self.rows[identifier] = dict(
            id=identifier,
            **key,
            task=task,
            blocks=[block],
            files=files,
            labels=labels,
            prompt=prompt_for(layout, task, rubric),
            windows_hu=WINDOWS[window],
            partition="pilot" if self.case <= 2 else "exploratory",
            slice_axis=axis,
            direction=DIRLAB_DISPLAY_CODES[axis],
            display_codes=DIRLAB_DISPLAY_CODES,
            nifti_axis_codes=geom["codes"],
            positions_mm=(np.asarray(indices) * spacing).tolist(),
            position_reference="distance_from_native_index_0_along_direction",
            source_shapes=[source_shape] * len(indices),
            reference=measurements,
            mask_sha256=self.data["mask_sha256"],
        )

    def prepare(self):
        common = dict(count=3, mosaic=True) if self.common == "mosaic3" else {}
        for orientation in ("axial", "coronal"):

            def add(block, v, **kwargs):
                self.add(block, v, orientation, **kwargs)

            for v in SETTINGS:
                add("core", v, **common)
                add("core", v, layout="fusion", **common)
                for window in WINDOWS:
                    if window != "tissus_mous":
                        add("color", v, window=window)
                for layout in ("side", "separate"):
                    for window in (GRAY, GOOGLE, "rgb_google", "rgb_google_rb"):
                        add(
                            "color" if window != GRAY else "layout",
                            v,
                            layout=layout,
                            window=window,
                            tagged=(layout == "separate"),
                        )
                        if window == GOOGLE:
                            add(
                                "layout",
                                v,
                                layout=layout,
                                window=window,
                                tagged=(layout == "separate"),
                            )
                for window in (GRAY, GOOGLE, "tissus_mous"):
                    add("layout", v, layout="fusion", window=window)
                for layout in ("single", "fusion"):
                    for count in (8, 16, 32):
                        add("density", v, layout=layout, count=count)
                    for mosaic in (False, True):
                        add("grouping", v, layout=layout, count=3, mosaic=mosaic)
                    for shuffled in (False, True):
                        add("order", v, layout=layout, shuffle=shuffled)
                    for tagged in (False, True):
                        add("labels", v, layout=layout, tagged=tagged)
                for rubric in (False, True):
                    add("prompt", v, layout="fusion", rubric=rubric)
            ranked = sorted(SETTINGS, key=lambda v: self.data["variants"][v]["tre"])
            close = min(
                zip(ranked[:-1], ranked[1:]),
                key=lambda pair: abs(
                    self.data["variants"][pair[0]]["tre"] - self.data["variants"][pair[1]]["tre"]
                ),
            )
            for pair in (
                (ranked[0], ranked[-1]),
                (ranked[-1], ranked[0]),
                close,
                close[::-1],
                (SETTINGS[1], SETTINGS[1]),
            ):
                add("pairwise", tuple(pair), layout="ab")
            for v, values in self.data["variants"].items():
                if values["source"] != "compression":
                    continue
                add("curve", v, **common)
                if v == "control":
                    continue
                info = self.data["calibration"][values["site"]]["geometry"]
                center = tuple(info["center"])
                axis = self.data["geometry"]["axes"][orientation]
                step = nib.affines.voxel_sizes(np.asarray(self.data["geometry"]["affine"]))[axis]
                stride = max(1, round(5 / step))
                positions = [center[axis] + i * stride for i in (-1, 0, 1)]
                for candidate in (v, "control"):
                    for focus in (None, center):
                        add(
                            "zoom", candidate, center=focus, explicit=positions, site=values["site"]
                        )
        return list(self.rows.values())


def materialize(case, inputs, out, common, blocks, historical):
    data = json.loads((inputs / f"Case{case}" / "case.json").read_text(encoding="utf-8"))
    rows = CaseManifest(data, out, common, blocks).prepare()
    if historical and (not blocks or "extreme" in blocks):
        path = historical / f"case{case:02d}" / "fold/registered.nii.gz"
        extreme = dict(source="historical_extreme", path=str(path))
        legacy = CaseManifest(
            {
                **data,
                "geometry": geometry(nib.load(path)),
                "mask_sha256": None,
                "variants": {"extreme": extreme},
            },
            out,
            common,
        )
        for orientation in ("axial", "coronal"):
            legacy.add("extreme", "extreme", orientation, count=3, mosaic=True)
        rows.extend(legacy.rows.values())
    print(f"Case{case}: {len(rows)} requests before model expansion", flush=True)
    return rows


def make_manifest(inputs, out, cases, common, blocks=None, historical=None, workers=1):
    generate = partial(
        materialize, inputs=inputs, out=out, common=common, blocks=blocks, historical=historical
    )
    if workers == 1:
        all_rows = [r for rows in map(generate, cases) for r in rows]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            all_rows = [r for rows in pool.map(generate, cases) for r in rows]
    write_json(
        out / "manifest.json",
        dict(
            common=common,
            patients=cases,
            prompt_version=PROMPT_VERSION,
            render_version=RENDER_VERSION,
            rows=all_rows,
        ),
    )
    return all_rows
