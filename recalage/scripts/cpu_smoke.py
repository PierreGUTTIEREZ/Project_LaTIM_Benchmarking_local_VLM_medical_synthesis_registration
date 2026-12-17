"""Essai d'intégration CPU : fantôme, elastix, champs, métriques et rendus."""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import SimpleITK as sitk

from common import config, write_json
from geometry import inverse_error, jacobian, tre, warp
from registration import optimize
from render import mosaic

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
z, y, x = np.indices((40, 40, 40))
values = (
    -1000
    + 800 * np.exp(-((x - 18) ** 2 + (y - 20) ** 2 + (z - 18) ** 2) / 80)
    + 400 * np.exp(-((x - 28) ** 2 + (y - 15) ** 2 + (z - 24) ** 2) / 15)
).astype(np.float32)
f = sitk.GetImageFromArray(values)
f.SetSpacing((1.5, 1.5, 2.0))
shift = sitk.TranslationTransform(3, (-3, 0, 0))
m = sitk.Resample(f, f, shift, sitk.sitkLinear, -1000)
u = optimize(f, m, "rigid", 32, 20, 2, out / "forward")
v = optimize(m, f, "rigid", 32, 20, 2, out / "reverse")
points = np.array([[18, 20, 18], [28, 15, 24], [20, 19, 20]]) * f.GetSpacing()
errors = tre(u, f, points, points + [3, 0, 0])
ice, coverage = inverse_error(u, v, f, m)
registered = sitk.GetArrayFromImage(warp(m, u, f))
for condition in ["alignment", "plausibility"]:
    mosaic(values, registered, f.GetSpacing(), condition, "multiplanar", config()["render"]).save(
        out / f"synthetic_{condition}.png"
    )
result = {
    "fixture": "synthetic Gaussian phantom only",
    "gpu_used": False,
    "tre_before_mm": 3,
    "tre_after_mm": float(errors.mean()),
    "jacobian_min": float(jacobian(u, f).min()),
    "inverse_mean_mm": float(ice.mean()),
    "inverse_domain_fraction": coverage,
}
write_json(out / "result.json", result)
assert errors.mean() < 1, result
print(result)
