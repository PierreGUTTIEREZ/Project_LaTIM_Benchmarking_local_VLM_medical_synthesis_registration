"""Archive explicite du code, sans données patients, poids ou environnement."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Liste positive des sources. Les fichiers issus des campagnes restent sur la station.
patterns = (
    "*.py", "*.md", "scripts/*.py", "scripts/*.sh", "scripts/*.ps1", "scripts/*.cpp",
    "scripts/*.txt", "scripts/mechanistic/*.py", "scripts/mechanistic/*.cpp",
    "scripts/mechanistic/*.txt", "scripts/ptvreg/*.py", "explorateur_plis/*.py",
    "explorateur_plis/*.md", "transmission_benchmark/*.md", "tests/test_*.py",
)
files = {p for pattern in patterns for p in ROOT.glob(pattern)}
files.update(ROOT / name for name in (
    "config.json", "mechanistic_config.json", "reservation.example.json", "pyproject.toml",
    "uv.lock", ".gitignore", ".gitattributes",
))
files = sorted(p for p in files if p.is_file() and not p.is_symlink())
hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
code = {
    name: value
    for name, value in hashes.items()
    if not name.endswith((".md", ".png")) and not name.startswith("results/")
}
identifier = (
    "recalage-" + hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()[:12]
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="dossier où créer l’archive")
output = parser.parse_args().output
output.mkdir(parents=True, exist_ok=True)
archive = output / f"{identifier}.tar.gz"
with tarfile.open(archive, "w:gz") as tar:
    for path in files:
        tar.add(path, arcname="recalage/" + path.relative_to(ROOT).as_posix())
record = {
    "release": identifier,
    "files_sha256": hashes,
    "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
}
(output / f"{identifier}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(
    json.dumps(
        {"release": identifier, "archive_sha256": record["archive_sha256"], "files": len(files)}
    )
)
