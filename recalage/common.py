"""Petits utilitaires : empreintes, écritures atomiques et reprise stricte."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Un fichier incomplet ne remplace jamais un résultat terminé."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def code_hash(stage=None):
    sources = {
        "registration": ["common.py", "data.py", "geometry.py", "registration.py"],
        "render": ["common.py", "render.py"],
        "learning": ["common.py", "geometry.py", "gpu.py", "learning.py"],
    }
    files = (
        [ROOT / name for name in sources[stage]] if stage in sources else sorted(ROOT.glob("*.py"))
    )
    files += [p for p in [ROOT / "pyproject.toml", ROOT / "uv.lock"] if p.exists()]
    return digest({p.relative_to(ROOT).as_posix(): sha256(p) for p in files})


def bind_run(folder, specification):
    """Refuse de reprendre avec un autre code, protocole ou jeu d'entrées."""
    path = Path(folder) / "run.json"
    specification = json.loads(
        json.dumps({**specification, "code_sha256": code_hash(specification.get("stage"))})
    )
    if path.exists() and read_json(path) != specification:
        raise ValueError(f"Configuration différente : utiliser un autre dossier que {folder}")
    write_json(path, specification)
    return digest(specification)


def config():
    cfg = read_json(ROOT / "config.json")
    patients = [n for ids in cfg["splits"].values() for n in ids]
    if sorted(patients) != list(range(1, 11)):
        raise ValueError("Les partitions doivent couvrir les 10 patients une seule fois")
    return cfg
