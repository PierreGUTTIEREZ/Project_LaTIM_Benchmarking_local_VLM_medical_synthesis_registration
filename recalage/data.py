"""DIR-Lab : bruts little-endian, repères xyz à partir de 1, coordonnées en mm.

Les fichiers bruts ne fournissent pas d'affine DICOM : on garde les axes natifs,
une origine (0,0,0) et une direction identité, sans inventer une orientation LPS.
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from common import config, sha256, write_json

# Métadonnées DIR-Lab 4DCT, à contrôler contre les notes livrées avec les cas.
# Ordre : taille xyz puis espacement xyz (mm).
CASES = {
    1: ((256, 256, 94), (0.97, 0.97, 2.5)),
    2: ((256, 256, 112), (1.16, 1.16, 2.5)),
    3: ((256, 256, 104), (1.15, 1.15, 2.5)),
    4: ((256, 256, 99), (1.13, 1.13, 2.5)),
    5: ((256, 256, 106), (1.10, 1.10, 2.5)),
    6: ((512, 512, 128), (0.97, 0.97, 2.5)),
    7: ((512, 512, 136), (0.97, 0.97, 2.5)),
    8: ((512, 512, 128), (0.97, 0.97, 2.5)),
    9: ((512, 512, 128), (0.97, 0.97, 2.5)),
    10: ((512, 512, 120), (0.97, 0.97, 2.5)),
}


def landmarks(path, size, spacing):
    voxels = np.loadtxt(path)
    if voxels.shape != (300, 3) or not np.isfinite(voxels).all():
        raise ValueError(f"300 repères xyz finis attendus : {path}")
    indices = voxels - 1  # Les annotations DIR-Lab sont indexées à partir de 1.
    if (indices < 0).any() or (indices > np.array(size) - 1).any():
        raise ValueError(f"Repères hors volume : {path}")
    return indices * np.array(spacing)


def find_one(root, name):
    paths = [p for p in Path(root).rglob("*") if p.is_file() and p.name.lower() == name.lower()]
    if len(paths) != 1:
        raise ValueError(f"Un seul fichier {name} attendu dans {root}, trouvé : {len(paths)}")
    return paths[0]


def prepare(raw, out):
    cfg = config()
    split = {n: s for s, patients in cfg["splits"].items() for n in patients}
    manifest = []
    for number, (size, spacing) in CASES.items():
        case_dir = Path(out) / f"case{number:02}"
        case_dir.mkdir(parents=True, exist_ok=True)
        sources = {}
        for phase, role in [("T00", "fixed"), ("T50", "moving")]:
            # Les packs officiels utilisent trois variantes de noms selon le cas.
            names = [f"case{number}_{phase}{suffix}.img" for suffix in ["_s", "-ssm", ""]]
            images = [
                p
                for p in Path(raw).rglob("*.img")
                if p.name.lower() in [name.lower() for name in names]
            ]
            if len(images) != 1:
                raise ValueError(f"Un volume {names} attendu, trouvé : {len(images)}")
            image_path = images[0]
            point_name = f"case{number}_{'dirLab300' if number >= 6 else '300'}_{phase}_xyz.txt"
            point_path = find_one(raw, point_name)
            if image_path.stat().st_size != int(np.prod(size)) * 2:
                raise ValueError(f"Taille de volume incorrecte : {image_path}")
            values = np.fromfile(image_path, dtype="<i2").reshape(size[::-1])
            image = sitk.GetImageFromArray(values.astype(np.float32) - 1024)
            image.SetSpacing(spacing)
            points = landmarks(point_path, size, spacing)
            sitk.WriteImage(image, str(case_dir / f"{role}.nii.gz"))
            np.save(case_dir / f"{role}_points.npy", points)
            sources[role] = {
                "image_sha256": sha256(image_path),
                "points_sha256": sha256(point_path),
                "raw_hu_range": [int(values.min()) - 1024, int(values.max()) - 1024],
            }
        record = {
            "patient": number,
            "split": split[number],
            "size_xyz": size,
            "spacing_xyz_mm": spacing,
            "origin": [0, 0, 0],
            "direction": "native axes, identity; anatomical orientation not supplied",
            "landmarks": 300,
            "index_base": 1,
            "sources": sources,
        }
        write_json(case_dir / "metadata.json", record)
        manifest.append(record)
        print(f"case{number:02} : volumes et 300 correspondances contrôlés", flush=True)
    write_json(Path(out) / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.out)
