"""Artefacts privés, vérifiés et publiés atomiquement sur la station."""

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from common import read_json, sha256, write_json


def atomic_npz(path, arrays, compress=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        (np.savez_compressed if compress else np.savez)(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return sha256(path)


def image_key(image):
    key = hashlib.sha256(f"{image.mode}:{image.width}:{image.height}:".encode())
    key.update(image.tobytes())
    return key.hexdigest()


def save_panel(root, image):
    if image.mode != "RGB":
        raise ValueError("Seuls des panneaux RGB sont attendus")
    key = image_key(image)
    path = root / "panels" / key[:2] / f"{key}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            image.save(stream, format="PNG", compress_level=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    return key


def read_panel(root, key):
    with Image.open(root / "panels" / key[:2] / f"{key}.png") as file:
        panel = file.convert("RGB")
    if image_key(panel) != key:
        raise ValueError(f"Pixels du panneau modifiés {key}")
    return panel


def check_space(folder, pending_bytes, floor_gib):
    floor = int(floor_gib * 2**30)
    free = shutil.disk_usage(folder).free
    if free - pending_bytes < floor:
        raise OSError(f"Espace disque insuffisant dans {folder} ({free / 2**30:.1f} Gio libres)")


def bind(path, meta):
    """Reprise stricte sans écraser un manifeste existant."""
    if Path(path).exists():
        if read_json(path) != meta:
            raise ValueError(f"Manifeste différent, choisir un dossier neuf pour {path.name}")
    else:
        write_json(path, meta)


def read_shard(folder, key, fingerprint):
    path = folder / f"{key}.json"
    if not path.exists():
        return None
    row = read_json(path)
    if row["key"] != key or row["fingerprint"] != fingerprint:
        raise ValueError(f"Shard d'une autre configuration {path}")
    data = path.with_suffix(".npz")
    if sha256(data) != row["sha256"]:
        raise ValueError(f"Empreinte invalide {data}")
    return row
