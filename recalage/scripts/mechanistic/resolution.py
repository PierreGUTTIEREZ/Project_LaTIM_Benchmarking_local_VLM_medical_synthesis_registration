"""Ablation de résolution au même champ, avec géométrie et labels inchangés."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from common import digest, read_json, sha256, write_json
from scripts.mechanistic.pixels import intensity_summary
from scripts.mechanistic.storage import read_panel, save_panel

RESOLUTIONS = (256,128)


def build_resolution(root, examples, stamps, config):
    dest = root/"resolution.json"
    setup = dict(dataset=stamps, source=sha256(Path(__file__)), sides=list(RESOLUTIONS))
    if dest.exists():
        return read_resolution(root,examples,stamps)

    @lru_cache(maxsize=192)
    def filter_panel(key, side):
        image = read_panel(root, key)
        if image.size != (512,512):
            raise ValueError(f"Dalle 512 × 512 attendue pour l’ablation {key}")
        return image.resize((side,side), Image.Resampling.BOX).resize(image.size, Image.Resampling.BILINEAR)

    derived = []
    cells = {tuple(c) for c in config["factorial_crop_cells"]}
    for r in examples:
        if r["regime"] != "controlled" or len(r["frames"]) != 1:
            continue
        eligible = (r["tre_visible_mm"] is not None if r["task"] == "alignment" else
                    r["family"] == "factorial" and r["format"] == "plein_champ"
                    and (r["nominal_diameter_mm"],r["nominal_amplitude_mm"]) in cells)
        if not eligible:
            continue
        frame = r["frames"][0]
        with np.load(root/r["target"],allow_pickle=False) as masks:
            roi = masks["0_roi"]
        for side in RESOLUTIONS:
            candidate, reference = (filter_panel(frame[k], side) for k in ("candidate","reference"))
            adjusted = {**frame, "candidate":save_panel(root,candidate), "reference":save_panel(root,reference),
                        "panel_scores":intensity_summary(candidate,reference,roi,255)}
            derived.append({**r,"frames":[adjusted], "key":digest([r["key"],"same_fov_pixels",side]),
                            "base_key":r["key"],"resolution_px":side,"format":r["format"]+f"_res{side}"})
    write_json(dest,dict(setup=setup,examples=derived,keys_sha=digest([r["key"] for r in derived])))
    return read_resolution(root,examples,stamps)


def read_resolution(root, examples, stamps):
    dest = root/"resolution.json"
    if not dest.exists():
        return examples, stamps
    data = read_json(dest)
    setup = dict(dataset=stamps, source=sha256(Path(__file__)), sides=list(RESOLUTIONS))
    if data["setup"] != setup or data["keys_sha"] != digest([r["key"] for r in data["examples"]]):
        raise ValueError("Ablation de résolution incompatible avec le manifeste")
    return [*examples,*data["examples"]], {**stamps,"resolution_sha":sha256(dest)}
