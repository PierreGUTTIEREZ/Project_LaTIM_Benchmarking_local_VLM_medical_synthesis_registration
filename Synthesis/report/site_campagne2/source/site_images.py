"""Planches d'images du site : pour chaque patient et chaque affichage, une image WebP de 3 colonnes
(coupes basse, milieu, haute) sur 7 lignes (IRM, vrai CT, puis U-Net 50, U-Net 100, Li, Fu, Spadea),
512 px par case, avec exactement le rendu montré aux VLM. À lancer sur la station, depuis
Synthesis/sct_generation :

    uv run python ../report/site_campagne2/source/site_images.py

Résultat dans work/site_images/ ; le copier ensuite dans report/site_campagne2/site_images/.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sct_generation"))
import csv
import numpy as np, SimpleITK as sitk
from PIL import Image
import config, render
from make_testbench import read_image, read_on_grid

OUT = config.WORK_DIR / "site_images"
OUT.mkdir(parents=True, exist_ok=True)
VIEWS = {v["name"]: v for views in config.DISPLAYS.values() for v in views}
GENS = ["unet_cv-epoch_050", "unet_cv-epoch_100", "fedsynth-li", "fedsynth-fu", "fedsynth-spadea"]
SIZE = 512
patients = {}
for split in ("val", "test"):
    with open(config.TESTBENCH_DIR / split / "large" / "testbench.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            patients[row["patient_id"]] = (row["phase1"] == "1", [int(z) for z in row["slice_indices"].split("+")])
problems = []
for i, (p, (phase1, slices)) in enumerate(sorted(patients.items()), 1):
    views = ["large", "cerveau", "3canaux", "os"] if phase1 else ["large"]
    todo = [v for v in views if not (OUT / f"{p}__{v}.webp").exists()]
    if not todo:
        continue
    renders = config.TESTBENCH_DIR / "renders" / p
    ct = None
    try:
        ct_image = read_image(config.SYNTHRAD_DIR / p / config.CT_FILE)
        ct = sitk.GetArrayFromImage(ct_image).astype(np.float32)
        mask = read_on_grid(config.SYNTHRAD_DIR / p / config.MASK_FILE, ct_image) > 0.5
        ct = np.where(mask, ct, config.CT_MIN_HU)
        boxes = [render.body_box(mask[z], config.CROP_MARGIN) for z in slices]
    except Exception as error:
        problems.append(f"{p} : vrai CT illisible ({error})")
    for v in todo:
        sheet = Image.new("RGB", (3 * SIZE, 7 * SIZE))
        for c, z in enumerate(slices):
            tiles = [renders / f"mri_z{z:03d}.png", None] + [renders / f"{g}__{v}_z{z:03d}.png" for g in GENS]
            for r, path in enumerate(tiles):
                if path is None:
                    if ct is None:
                        continue
                    img = render.render_slice(render.crop(ct[z], boxes[c], fill=config.CT_MIN_HU),
                                              {"windows": VIEWS[v]["windows"], "size": SIZE})
                elif path.exists():
                    img = Image.open(path)
                else:
                    problems.append(f"{p} : image manquante {path.name}")
                    continue
                sheet.paste(img.convert("RGB").resize((SIZE, SIZE)), (c * SIZE, r * SIZE))
        sheet.save(OUT / f"{p}__{v}.webp", "WEBP", quality=85, method=6)
    print(f"[{i}/{len(patients)}] {p} : {', '.join(todo)}", flush=True)
print(f"Terminé : {len(list(OUT.glob('*.webp')))} planches dans {OUT}")
print("\n".join(problems) if problems else "Aucun problème.")
