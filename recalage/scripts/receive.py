"""Réception directe sur le serveur d'une archive autorisée (JSON sur stdin).

L'URL temporaire reste en mémoire ; seuls ID Drive et SHA256 sont enregistrés.
"""

import hashlib
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(os.getenv("LATIM_PROJECT_DIR", Path.home() / "projets/groupe32")) / "data/dirlab"
request = json.load(sys.stdin)
case = int(request["case"])
assert 2 <= case <= 10
BASE.mkdir(parents=True, exist_ok=True)
archive = BASE / f"Case{case}Pack.zip"
if not archive.exists():
    temporary = archive.with_suffix(".part")
    with urllib.request.urlopen(request["url"], timeout=180) as source, temporary.open("wb") as out:
        while block := source.read(1024 * 1024):
            out.write(block)
    if temporary.stat().st_size != int(request["size"]):
        raise ValueError("Taille téléchargée incorrecte")
    temporary.replace(archive)
with zipfile.ZipFile(archive) as z:
    bad = z.testzip()
    if bad:
        raise ValueError(f"CRC incorrect : {bad}")
    for member in z.infolist():
        destination = (BASE / member.filename.replace("\\", "/")).resolve()
        if not destination.is_relative_to(BASE.resolve()):
            raise ValueError("Chemin d'archive non sûr")
        z.extract(member, BASE)
    names = z.namelist()
h = hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()
manifest = {
    "case": case,
    "drive_id": request["drive_id"],
    "size": archive.stat().st_size,
    "sha256": h,
    "crc_verified": True,
    "files": names,
}
(BASE / f"Case{case}_archive.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps({"case": case, "size": archive.stat().st_size, "sha256": h, "files": len(names)}))
