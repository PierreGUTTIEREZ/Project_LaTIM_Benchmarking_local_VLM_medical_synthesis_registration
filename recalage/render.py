"""Une seule mosaïque PNG, mêmes coupes et fenêtre pour toutes les variantes.

Les axes sont ceux du volume brut. Aucun repère, score ou nom de dégradation
n'est dessiné. En fusion : rouge=cible, vert+bleu=recalé, gris=superposition.
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

from common import bind_run, config, read_json, sha256, write_json


def panel(array, axis, fraction, spacing_xyz, cfg):
    index = round((array.shape[axis] - 1) * fraction)
    view = np.take(array, index, axis=axis)
    lo, hi = cfg["window_hu"]
    grey = np.uint8(255 * np.clip((view - lo) / (hi - lo), 0, 1))
    remaining_spacing = np.delete(np.array(spacing_xyz)[::-1], axis)
    physical_shape = np.array(grey.shape) * remaining_spacing
    n = cfg["panel_px"]
    height, width = np.maximum(1, np.rint(n * physical_shape / physical_shape.max()).astype(int))
    tile = Image.fromarray(grey).resize((int(width), int(height)), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (n, n), color=0)
    canvas.paste(tile, ((n - int(width)) // 2, (n - int(height)) // 2))
    return np.array(canvas)


def mosaic(fixed, registered, spacing, condition, layout, cfg):
    views = [(0, fraction) for fraction in cfg["fractions"]]
    if layout == "multiplanar":
        views += [(1, 0.5), (2, 0.4), (2, 0.6)]
    if layout not in ["axial", "multiplanar"] or condition not in ["plausibility", "alignment"]:
        raise ValueError("Condition ou disposition inconnue")
    n = cfg["panel_px"]
    canvas = Image.new("RGB", (3 * n, (len(views) // 3) * n))
    for i, (axis, fraction) in enumerate(views):
        r = panel(registered, axis, fraction, spacing, cfg)
        f = panel(fixed, axis, fraction, spacing, cfg) if condition == "alignment" else r
        canvas.paste(Image.fromarray(np.stack([f, r, r], axis=-1)), ((i % 3) * n, (i // 3) * n))
    return canvas


def render_bank(bank, out):
    cfg = config()["render"]
    bind_run(out, {"stage": "render", "bank": read_json(Path(bank) / "run.json"), "render": cfg})
    manifest = []
    for path in sorted(Path(bank).glob("case*/*/result.json")):
        record = read_json(path)
        folder = path.parent
        f = sitk.ReadImage(str(folder.parent / "fixed.nii.gz"))
        r = sitk.ReadImage(str(folder / "registered.nii.gz"))
        for layout in ["axial", "multiplanar"]:
            for condition in ["plausibility", "alignment"]:
                name = f"case{record['patient']:02}_{record['variant']}_{condition}_{layout}.png"
                target = Path(out) / name
                mosaic(
                    sitk.GetArrayViewFromImage(f),
                    sitk.GetArrayViewFromImage(r),
                    f.GetSpacing(),
                    condition,
                    layout,
                    cfg,
                ).save(target)
                manifest.append(
                    {
                        "id": name.removesuffix(".png"),
                        "image": name,
                        "sha256": sha256(target),
                        "patient": record["patient"],
                        "split": record["split"],
                        "variant": record["variant"],
                        "condition": condition,
                        "layout": layout,
                        "pixels": [960, 320 if layout == "axial" else 640],
                        "images_per_request": 1,
                    }
                )
    write_json(Path(out) / "manifest.json", manifest)
    print(f"{len(manifest)} rendus enregistrés")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render_bank(args.bank, args.out)
